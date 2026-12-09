"""Reference implementation of Krea 2 Omni v1's unified RoPE conditioning geometry.

This module extracts the core positional, resizing, and clause-bounded routing logic
used by both the training loop and the ComfyUI inference node so researchers can
inspect or reproduce the exact unified in-context edit/composition pathway
without ComfyUI installed.

Key design points:
  1. Single-stream DiT sequence: [text + VLM previews | noisy output | clean refs (t=0)].
  2. 3-axis RoPE (frame, row, col): Krea 2 base uses frame=0 everywhere, leaving the
     frame axis completely free.
       - Output tokens: frame 0, rows 0..th-1, cols 0..tw-1.
       - In-place edit (GRID): Picture 1 on frame 1, exact output (row, col) grid
         (proportionally scaled if Picture 1's aspect differs slightly).
       - Non-aligned edit (SHIFTED: zoom-out / reframe / extend / camera angle):
         Picture 1 on frame 1, own rows, cols starting at tw (right of output).
       - Extra pictures (Pictures 2..5): frames 2..5, own rows, cols packed right
         of output under a shared 2 * 768^2 pixel budget (768^2 per ref max).
       - New picture from references (no canvas): frames 2..5 only (frame 1 never
         used), so frame 1 unambiguously means "source photo to edit".
  3. Zero-regression T2I: LoRA strength is set to 1.0 iff reference images exist,
     and 0.0 when no images are provided (bit-identical base Krea 2 T2I).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

# Exact DiT target modules for the 224-layer rank-128 LoRA (all 8 linears x 28 blocks)
LORA_TARGET_SUFFIXES = (
    "attn.wq",
    "attn.wk",
    "attn.wv",
    "attn.gate",
    "attn.wo",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
)

# Clause-bounded routing (GRID vs SHIFTED)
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
    """Return True if edit prompt keeps canvas pixel-aligned (GRID), False for SHIFTED."""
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


def fit_area(w0: int, h0: int, area: float, multiple: int = 16) -> tuple[int, int]:
    """Aspect-preserving (W, H) near `area` pixels, sides multiples of `multiple`."""
    s = math.sqrt(area / float(w0 * h0))
    w = max(multiple, int(round(w0 * s / multiple)) * multiple)
    h = max(multiple, int(round(h0 * s / multiple)) * multiple)
    return w, h


@dataclass(frozen=True)
class RefLayoutConfig:
    area_extra: int = 768 * 768
    extra_budget: int = 2 * 768 * 768
    nosrc_frame: int = 2


def compute_ref_positions(
    target_hw: tuple[int, int],
    ref_hws: list[tuple[int, int]],
    *,
    has_aligned_source: bool,
    first_frame: int = 1,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build 3-axis RoPE `(frame, row, col)` coordinates for all reference tokens.

    Args:
        target_hw: `(th, tw)` token grid height & width of the noisy output canvas
            (`H // 16, W // 16`).
        ref_hws: List of `(rh, rw)` token grid shapes for each clean reference image.
        has_aligned_source: If True, `ref_hws[0]` is placed on frame 1 directly on the
            output's `(0..th-1, 0..tw-1)` grid (with proportional scaling when aspects
            differ). If False, every reference is placed right of the output canvas.
        first_frame: Starting frame index when `has_aligned_source=False`. Use `1` for
            SHIFTED edits (source on frame 1, extras on 2..) and `2` for new-picture
            composition (no source on frame 1; all refs on 2..5).

    Returns:
        Tensor of shape `(sum(rh * rw), 3)` with columns `[frame, row, col]`.
    """
    th, tw = target_hw
    parts: list[torch.Tensor] = []
    x0 = float(tw)
    for i, (h, w) in enumerate(ref_hws):
        pos = torch.zeros((h, w, 3), device=device, dtype=torch.float32)
        pos[..., 0] = float(i + (1 if has_aligned_source else first_frame))
        if i == 0 and has_aligned_source:
            pos[..., 1] = torch.arange(h, device=device, dtype=torch.float32)[:, None] * (th / float(h))
            pos[..., 2] = torch.arange(w, device=device, dtype=torch.float32)[None, :] * (tw / float(w))
        else:
            pos[..., 1] = torch.arange(h, device=device, dtype=torch.float32)[:, None]
            pos[..., 2] = x0 + torch.arange(w, device=device, dtype=torch.float32)[None, :]
            x0 += float(w)
        parts.append(pos.reshape(-1, 3))
    if not parts:
        return torch.zeros((0, 3), device=device, dtype=dtype)
    return torch.cat(parts, dim=0).to(dtype)
