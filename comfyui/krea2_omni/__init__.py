"""Krea 2 Omni v1 — standalone ComfyUI custom node.

Implements the unified in-context reference conditioning used by Krea 2 Omni v1:

  1. Qwen3-VL text+image encoding with the Krea 2 system template and
     "Picture 1: <|vision_start|><|image_pad|><|vision_end|>..." prefixes,
     resizing each VLM preview to <= 384x384 px area (never upscaled).
  2. Clean reference latents with t = 0 modulation ("index_timestep_zero"):
       - In-place edit (GRID): Picture 1 encoded at output resolution and placed
         on RoPE frame 1 at the output's own (row, col) grid (proportionally
         scaled if aspect differs); extra pictures (2..5) on frames 2..5 to the
         right of the output with 768x768 area and 2 * 768^2 shared budget.
       - Non-aligned edit (SHIFTED — zoom-out / reframe / extend / camera angle):
         Picture 1 on frame 1 to the right of the output; extras on frames 2..5.
         Automatic detection uses clause-bounded routing.
       - New picture from references (COMPOSE, 1..4 images): no picture on
         frame 1 or the output grid; all references encoded under the shared
         extra-picture budget and placed on frames 2..5 right of the output.
  3. Zero-regression text-to-image: when no images are connected, emits standard
     Krea 2 text-to-image conditioning (disable the Krea 2 Omni LoRA for exact
     bit-identical base T2I).
  4. Exact bf16 timestep rounding wrapper matching training and evaluation.

No external node packs are required. Standard ComfyUI LoadImage, LoraLoaderModelOnly,
KSampler, and VAEDecode nodes wire directly into this node.
"""
from __future__ import annotations

import json
import logging
import math
import os
import re
import struct

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import comfy.patcher_extension
import folder_paths
import node_helpers
import nodes

log = logging.getLogger("krea2_omni")

KREA2_TEMPLATE = (
    "<|im_start|>system\n"
    "Describe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n"
)

# Default Krea 2 Omni v1 metadata values
DEFAULT_AREA_EXTRA = 768 * 768        # 589,824 px
DEFAULT_EXTRA_BUDGET = 2 * 768 * 768  # 1,179,648 px shared across all extra refs
DEFAULT_NOSRC_FRAME = 2
DEFAULT_VL_PIXELS = 384 * 384
MAX_EDIT_PICTURES = 5
MAX_NEW_PICTURES = 4

LORA_LOADER_TYPES = ("LoraLoader", "LoraLoaderModelOnly")
POWER_LORA_LOADER = "Power Lora Loader (rgthree)"

MODES = [
    "auto (edit: clause-bounded routing)",
    "in-place edit (grid, frame 1)",
    "shifted edit (zoom / reframe / angle, frame 1)",
    "new picture from references (frames 2-5, no canvas)",
]

ASPECTS = ["1:1", "3:4", "4:5", "2:3", "9:16", "5:4", "4:3", "3:2", "16:9"]

EDITLIKE_WARN = re.compile(
    r"\b(replac\w*|keep\w*|exactly as|unchanged|as (they|it|he|she) appears?)\b",
    re.I,
)

# ---------------------------------------------------------------------------
# Clause-bounded routing (GRID vs SHIFTED for picture edits)
# ---------------------------------------------------------------------------
_NONALIGNED_HARD = re.compile(
    r"""\b(
        zoom(ed|ing)?\s*(out|in|back)|zoom\b|outpaint\w*|un-?crop\w*|
        reframe\w*|re-?frame\w*|re-?cent(er|re)\w*|
        crop\s+(in|out|to|tight\w*|closer|wider|the\s+(photo|picture|image|frame|shot))\b|
        (extend|expand|widen|enlarge)\w*\s+((this|the|my|that)\s+)?(photo|picture|image|frame|canvas|scene|shot|view|left|right|top|bottom|sides?|edges?|to\b)|
        aspect(\s+ratio)?|\d{1,2}\s*:\s*\d{1,2}\b|
        wider\s+(shot|view|frame|angle)|pull\s+back|step\s+back|show\s+more\s+of|
        camera\s+angle|
        (low|high|eye[- ]level|overhead|side|different|dutch)[- ]angle(?!d?[\s-]*(sun\w*|light\w*|backlight\w*|glow|warm|golden|rays?|beams?|lamp))|
        angle\s+(shot|view)|
        (shot|seen|viewed|photographed|taken|camera|view)\s+from\s+(above|below|behind|the\s+side)|
        bird'?s[- ]eye|worm'?s[- ]eye|
        turn\s+(me|him|her|them|the\s+(man|woman|person))\s+around|
        (rotate|move|turn|tilt|pan)\s+(the\s+)?camera|
        change\s+(the\s+)?(angle|viewpoint|perspective|framing|crop)|
        new\s+(angle|viewpoint|framing)
    )""",
    re.I | re.X,
)

_POSE_VIEW_NOUNS = re.compile(
    r"""\b(
        (three|3)[- ]quarter\w*|
        (full|side|left|right|in)\s+profile|
        profile\s+(view|shot|angle|pose)|
        side\s+view|front(al)?\s+view|back\s+view
    )\b""",
    re.I | re.X,
)

_KEEP_RULE = re.compile(
    r"\b("
    r"keep\w*|exact(?:ly)?\s+(?:the\s+)?same|(?:in|at|with|from)\s+the\s+same|"
    r"matching(?:\s+\w+){0,3}\s+to\s+(?:the\s+)?same|unchanged|maintain\w*|"
    r"preserv\w*|don'?t\s+change|do\s+not\s+change|without\s+changing|"
    r"retain\w*|as\s+is|matches?\s+picture\s+1"
    r")\b",
    re.I,
)

_CONTRAST_RULE = re.compile(
    r"\b("
    r"but|however|except|while|change\s+to|switch\s+to|turn\s+to|"
    r"and\s+(?:zoom|reframe|extend|expand|pull|step|change|rotate|tilt|pan|turn)"
    r")\b",
    re.I,
)

_IMPERATIVE_PREFIX_RULE = re.compile(
    r"^(zoom|outpaint|un-?crop|reframe|re-?frame|re-?cent|crop|extend|expand|"
    r"widen|enlarge|pull|step|show|turn|rotate|move|tilt|pan|change|new|"
    r"\d{1,2}\s*:\s*\d{1,2})\b",
    re.I,
)

_IMPERATIVE_NEG_OR_KEEP_RULE = re.compile(
    r"\b(don'?t|do\s+not|without|never|no|keep\w*|maintain\w*|preserv\w*|"
    r"retain\w*|same|unchanged)\s+(?:the\s+)?(?:original\s+|same\s+|current\s+|existing\s+|exact\s+)?$",
    re.I,
)

_POST_KEEP_RULE = re.compile(
    r"^\s*(?:of\s+picture\s+1|angle|view|pose|framing)?\s*(?:unchanged|as\s+is|the\s+same)\b",
    re.I,
)


def _clause_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    base_lo = max([text.rfind(sep, 0, start) for sep in (".", "!", "?", ";", "\n")] + [-1]) + 1
    hi_candidates = [pos for sep in (".", "!", "?", ";", "\n") if (pos := text.find(sep, end)) != -1]
    hi = min(hi_candidates) if hi_candidates else len(text)
    sent = text[base_lo:hi]
    rel_s = start - base_lo
    lo = base_lo
    for cm in _CONTRAST_RULE.finditer(sent):
        if cm.end() <= rel_s:
            lo = base_lo + cm.start()
    return lo, hi


def aligned_request(text: str) -> bool:
    """Return True for pixel-aligned in-place edits (GRID), False for SHIFTED."""
    t = text or ""
    for m in _NONALIGNED_HARD.finditer(t):
        lo, hi = _clause_bounds(t, m.start(), m.end())
        matched = m.group(0)
        if _IMPERATIVE_PREFIX_RULE.match(matched):
            if _IMPERATIVE_NEG_OR_KEEP_RULE.search(t[max(0, m.start() - 40) : m.start()]):
                continue
            return False
        prefix = t[lo : m.start()]
        suffix = t[m.end() : min(hi, m.end() + 40)]
        if not (_KEEP_RULE.search(prefix) or _POST_KEEP_RULE.search(suffix)):
            return False
    for m in _POSE_VIEW_NOUNS.finditer(t):
        lo, hi = _clause_bounds(t, m.start(), m.end())
        prefix = t[lo : m.start()]
        suffix = t[m.end() : min(hi, m.end() + 40)]
        if _KEEP_RULE.search(prefix) or _POST_KEEP_RULE.search(suffix):
            continue
        return False
    return True


# ---------------------------------------------------------------------------
# Image & geometry helpers (matching training/eval rules)
# ---------------------------------------------------------------------------
def _r16(x: float) -> int:
    return max(16, int(round(x / 16.0)) * 16)


def fit_area(w0: int, h0: int, area: float) -> tuple[int, int]:
    """Aspect-preserving (W, H) at ~`area` pixels, snapped to multiples of 16."""
    s = (area / float(w0 * h0)) ** 0.5
    return _r16(w0 * s), _r16(h0 * s)


def dims_from_aspect(ar: float, area: float) -> tuple[int, int]:
    return _r16(math.sqrt(area * ar)), _r16(math.sqrt(area / ar))


def _pil_from_tensor(img: torch.Tensor) -> Image.Image:
    arr = np.clip(img[0, :, :, :3].detach().cpu().numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _tensor_from_pil(pil: Image.Image) -> torch.Tensor:
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0)[None]


def _vl_image(img: torch.Tensor, vl_pixels: int = DEFAULT_VL_PIXELS) -> torch.Tensor:
    """Downscale (never upscale) to <= vl_pixels area, min side 28, bicubic+antialias."""
    s = img[:1, :, :, :3].movedim(-1, 1).float()
    h, w = s.shape[2], s.shape[3]
    if vl_pixels > 0:
        scale = min(1.0, math.sqrt(vl_pixels / float(h * w)))
        nh, nw = max(round(h * scale), 28), max(round(w * scale), 28)
        if (nh, nw) != (h, w):
            s = F.interpolate(s, size=(nh, nw), mode="bicubic", antialias=True).clamp(0.0, 1.0)
    return s.movedim(1, -1)


def _encode_text(clip, text: str, images: list[torch.Tensor]):
    tokens = clip.tokenize(text, images=images, llama_template=KREA2_TEMPLATE)
    return clip.encode_from_tokens_scheduled(tokens)


def _core(name: str, **kw):
    cls = nodes.NODE_CLASS_MAPPINGS.get(name)
    if cls is None:
        raise RuntimeError(f"krea2_omni: required ComfyUI core node '{name}' not found.")
    if hasattr(cls, "define_schema") and hasattr(cls, "execute"):
        out = cls.execute(**kw)
        return getattr(out, "result", None) or getattr(out, "args", None) or out
    return getattr(cls(), cls.FUNCTION)(**kw)


# ---------------------------------------------------------------------------
# Safetensors header metadata discovery (filename-agnostic)
# ---------------------------------------------------------------------------
def _walk_lora_loaders(graph: dict | None, unique_id) -> list[tuple[str, float]]:
    rows: list[tuple[str, float]] = []
    if not graph:
        return rows
    node = graph.get(str(unique_id), {})
    for _ in range(16):
        src = (node.get("inputs") or {}).get("model")
        if not isinstance(src, list) or str(src[0]) not in graph:
            break
        node = graph[str(src[0])]
        ctype = node.get("class_type", "")
        if ctype == POWER_LORA_LOADER:
            for k, v in sorted(node.get("inputs", {}).items()):
                if k.lower().startswith("lora_") and isinstance(v, dict) and v.get("on"):
                    strength = float(v.get("strength", 0.0))
                    if strength:
                        rows.append((str(v.get("lora", "")), strength))
        elif ctype in LORA_LOADER_TYPES:
            strength = float(node.get("inputs", {}).get("strength_model", 0.0))
            if strength:
                rows.append((str(node["inputs"].get("lora_name", "")), strength))
    return rows


def _read_safetensors_metadata(path: str) -> dict:
    try:
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            return json.loads(f.read(hdr_len)).get("__metadata__") or {}
    except Exception:
        return {}


def _resolve_omni_settings(graph: dict | None, unique_id) -> tuple[int, int | None, int, str]:
    """Read (area_extra, extra_budget, nosrc_frame, source_note) from the active Omni LoRA header."""
    for lora_name, _ in _walk_lora_loaders(graph, unique_id):
        full = folder_paths.get_full_path("loras", lora_name)
        if not full or not os.path.isfile(full):
            continue
        meta = _read_safetensors_metadata(full)
        if meta.get("format") == "krea2_edit_v1" or "area_extra" in meta:
            ae = int(meta.get("area_extra", DEFAULT_AREA_EXTRA))
            eb = int(meta.get("extra_budget", 0) or 0) or None
            f0 = int(meta.get("nosrc_frame", DEFAULT_NOSRC_FRAME))
            ver = meta.get("version", "v1")
            return ae, eb, f0, f"{os.path.basename(lora_name)} ({ver})"
    return DEFAULT_AREA_EXTRA, DEFAULT_EXTRA_BUDGET, DEFAULT_NOSRC_FRAME, "defaults (Krea 2 Omni v1)"


# ---------------------------------------------------------------------------
# Krea 2 DiT RoPE post-input patch & bf16 timestep parity wrapper
# ---------------------------------------------------------------------------
def grid_post_input(aligned: bool, first_frame: int = 1):
    """Map ComfyUI reference_latents RoPE positions to the Krea 2 Omni v1 layout.

    - Output canvas tokens stay on frame 0, rows 0..th-1, cols 0..tw-1.
    - In-place edit (aligned=True): ref 0 sits on frame 1 at output's (row, col)
      grid (scaled proportionally if aspect differs); refs 1.. sit on frames 2..
      at own rows, cols starting at tw (right of the output canvas).
    - Shifted edit (aligned=False, first_frame=1): ref 0 on frame 1 right of
      output; refs 1.. on frames 2.. right of ref 0.
    - New picture (aligned=False, first_frame=2): all refs on frames 2.. right
      of output; frame 1 is unused.
    """
    def patch(args):
        nref = args.get("transformer_options", {}).get("reference_image_num_tokens")
        if not nref:
            return args
        ids = args["img_ids"]
        nt = ids.shape[1] - sum(nref)
        if nt <= 0:
            return args
        th = int(ids[0, :nt, 1].max().item()) + 1
        tw = int(ids[0, :nt, 2].max().item()) + 1
        new = ids.clone()
        x0, off = tw, nt
        for i, n in enumerate(nref):
            seg = ids[0, off : off + n]
            h = int(seg[:, 1].max().item()) + 1
            w = int(seg[:, 2].max().item()) + 1
            p = torch.zeros(h, w, 3, device=ids.device, dtype=torch.float32)
            p[..., 0] = i + (1 if aligned else first_frame)
            if i == 0 and aligned:
                p[..., 1] = torch.arange(h, device=ids.device, dtype=torch.float32)[:, None] * (th / h)
                p[..., 2] = torch.arange(w, device=ids.device, dtype=torch.float32)[None, :] * (tw / w)
            else:
                p[..., 1] = torch.arange(h, device=ids.device, dtype=torch.float32)[:, None]
                p[..., 2] = x0 + torch.arange(w, device=ids.device, dtype=torch.float32)[None, :]
                x0 += w
            new[:, off : off + n] = p.reshape(1, -1, 3).to(new.dtype)
            off += n
        out = dict(args)
        out["img_ids"] = new
        return out

    return patch


def _bf16_timestep(executor, x, timesteps, *args, **kwargs):
    return executor(x, timesteps.to(torch.bfloat16).to(timesteps.dtype), *args, **kwargs)


# ---------------------------------------------------------------------------
# ComfyUI Node
# ---------------------------------------------------------------------------
class Krea2OmniConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "Krea 2 Turbo (or Raw) model with Krea 2 Omni v1 LoRA loaded."}),
                "clip": ("CLIP", {"tooltip": "Qwen3-VL-4B text encoder."}),
                "vae": ("VAE", {"tooltip": "Standard Krea 2 VAE."}),
                "prompt": ("STRING", {
                    "multiline": True,
                    "dynamicPrompts": False,
                    "tooltip": (
                        "Edit mode: Picture 1 is the photo to edit; Pictures 2-5 are optional references. "
                        "New-picture mode: start with 'New picture. Person: Pictures 1-N. Make one photo of ...'"
                    ),
                }),
                "mode": (MODES, {"default": MODES[0]}),
                "megapixels": ("FLOAT", {"default": 1.0, "min": 0.25, "max": 4.0, "step": 0.05, "round": 0.01}),
                "aspect_ratio": (ASPECTS, {
                    "default": "1:1",
                    "tooltip": "Used for text-to-image and new-picture mode. Edits keep Picture 1's aspect ratio.",
                }),
            },
            "optional": {
                "image_1": ("IMAGE", {"tooltip": "Picture 1 (canvas photo for edits, or reference 1 for new pictures)."}),
                "image_2": ("IMAGE", {"tooltip": "Picture 2 (optional reference)."}),
                "image_3": ("IMAGE", {"tooltip": "Picture 3 (optional reference)."}),
                "image_4": ("IMAGE", {"tooltip": "Picture 4 (optional reference)."}),
                "image_5": ("IMAGE", {"tooltip": "Picture 5 (optional reference; edit mode supports up to 5 images)."}),
            },
            "hidden": {"graph": "PROMPT", "unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = ("MODEL", "CONDITIONING", "CONDITIONING", "LATENT", "STRING")
    RETURN_NAMES = ("model", "positive", "negative", "latent", "info")
    FUNCTION = "build"
    CATEGORY = "Krea 2 Omni"
    DESCRIPTION = (
        "Unified conditioning for Krea 2 Omni v1: pixel-aligned in-place editing (frame 1 grid), "
        "shifted reframing/zoom/angle edits (clause-bounded routing), and multi-reference "
        "new-picture composition (frames 2-5)."
    )

    def build(
        self,
        model,
        clip,
        vae,
        prompt: str,
        mode: str,
        megapixels: float,
        aspect_ratio: str,
        image_1=None,
        image_2=None,
        image_3=None,
        image_4=None,
        image_5=None,
        graph=None,
        unique_id=None,
    ):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("Krea2OmniConditioning: prompt cannot be empty.")

        raw_imgs = [im[:1] for im in (image_1, image_2, image_3, image_4, image_5) if im is not None]
        is_new = mode == MODES[3]
        if len(raw_imgs) > MAX_EDIT_PICTURES:
            raise ValueError(f"Krea2OmniConditioning: max {MAX_EDIT_PICTURES} images in edit mode.")
        if is_new and len(raw_imgs) > MAX_NEW_PICTURES:
            raise ValueError(f"Krea2OmniConditioning: max {MAX_NEW_PICTURES} images in new-picture mode.")

        area = float(megapixels) * 1024.0 * 1024.0
        ae, eb, f0, cfg_src = _resolve_omni_settings(graph, unique_id)
        warnings: list[str] = []

        if not raw_imgs:
            ar_w, ar_h = (float(x) for x in aspect_ratio.split(":"))
            W, H = dims_from_aspect(ar_w / ar_h, area)
            positive = _encode_text(clip, prompt, [])
            m = model.clone()
            route_desc = "text-to-image (0 images; disable Omni LoRA for bit-exact base T2I)"
        elif is_new:
            ar_w, ar_h = (float(x) for x in aspect_ratio.split(":"))
            W, H = dims_from_aspect(ar_w / ar_h, area)
            pics = [_pil_from_tensor(im) for im in raw_imgs]
            vl = [_vl_image(im, DEFAULT_VL_PIXELS) for im in raw_imgs]
            lead = "".join(f"Picture {i + 1}: <|vision_start|><|image_pad|><|vision_end|>" for i in range(len(raw_imgs)))
            positive = _encode_text(clip, lead + prompt, vl)

            ea = min(ae, W * H)
            if eb:
                ea = min(ea, eb / len(pics))
            sized = [p.resize(fit_area(*p.size, ea), Image.LANCZOS) for p in pics]
            lat = [vae.encode(_tensor_from_pil(p)) for p in sized]
            positive = node_helpers.conditioning_set_values(
                positive, {"reference_latents": lat, "reference_latents_method": "index_timestep_zero"}
            )
            m = model.clone()
            m.set_model_post_input_patch(grid_post_input(aligned=False, first_frame=f0))
            if EDITLIKE_WARN.search(prompt):
                warnings.append(
                    f"NOTE: new-picture mode received edit-like wording ('{EDITLIKE_WARN.search(prompt).group(0)}'). "
                    "Prefer 'New picture. Person: Pictures 1-N. Make one photo of ...'."
                )
            sz_str = ", ".join(f"{p.size[0]}x{p.size[1]}" for p in sized)
            route_desc = f"new-picture ({len(pics)} refs on frames {f0}-{f0 + len(pics) - 1} at {sz_str}; {cfg_src})"
        else:
            pics = [_pil_from_tensor(im) for im in raw_imgs]
            src, extras = pics[0], pics[1:]
            W, H = dims_from_aspect(src.size[0] / src.size[1], area)
            if mode == MODES[0]:
                aligned = aligned_request(prompt)
                why = "auto routing"
            else:
                aligned = mode == MODES[1]
                why = "manual"

            vl = [_vl_image(im, DEFAULT_VL_PIXELS) for im in raw_imgs]
            lead = "".join(f"Picture {i + 1}: <|vision_start|><|image_pad|><|vision_end|>" for i in range(len(raw_imgs)))
            positive = _encode_text(clip, lead + prompt, vl)

            sw, sh = (W, H) if abs(src.size[0] / src.size[1] - W / H) < 0.01 else fit_area(*src.size, W * H)
            sized = [src.resize((sw, sh), Image.LANCZOS)]
            if extras:
                ea = min(ae, W * H)
                if eb:
                    ea = min(ea, eb / len(extras))
                sized += [e.resize(fit_area(*e.size, ea), Image.LANCZOS) for e in extras]

            lat = [vae.encode(_tensor_from_pil(p)) for p in sized]
            positive = node_helpers.conditioning_set_values(
                positive, {"reference_latents": lat, "reference_latents_method": "index_timestep_zero"}
            )
            m = model.clone()
            m.set_model_post_input_patch(grid_post_input(aligned=aligned, first_frame=1))
            extra_str = ""
            if extras:
                sz_str = ", ".join(f"{p.size[0]}x{p.size[1]}" for p in sized[1:])
                extra_str = f" + {len(extras)} extra(s) on frames 2-{len(extras) + 1} ({sz_str}; {cfg_src})"
            route_desc = (
                f"edit Picture 1 ({sw}x{sh}, {'GRID frame 1' if aligned else 'SHIFTED frame 1'}, {why}){extra_str}"
            )

        m.add_wrapper_with_key(
            comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
            "krea2_omni_bf16_timestep",
            _bf16_timestep,
        )
        negative = _core("ConditioningZeroOut", conditioning=positive)[0]
        latent = _core("EmptyLatentImage", width=W, height=H, batch_size=1)[0]
        info = "\n".join(warnings + [f"ROUTE: {route_desc}", f"OUTPUT: {W}x{H} ({W * H / 1e6:.2f} MP)", f"PROMPT: {prompt}"])
        log.info("krea2_omni: %s", info.replace("\n", " | "))
        return (m, positive, negative, latent, info)


NODE_CLASS_MAPPINGS = {
    "Krea2OmniConditioning": Krea2OmniConditioning,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Krea2OmniConditioning": "Krea 2 Omni v1 Conditioning",
}
