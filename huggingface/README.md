---
base_model:
  - krea/Krea-2-Raw
  - krea/Krea-2-Turbo
tags:
  - image-editing
  - image-to-image
  - subject-driven-generation
  - multi-reference
  - face-swap
  - lora
  - krea-2
  - comfyui
  - diffusion-transformer
pipeline_tag: image-to-image
library_name: comfyui
---

# Krea 2 Omni v1

**Krea 2 Omni v1** is an open-weights, rank-128 BF16 LoRA adapter (`858.8 MB`, `429.4M` parameters across all 224 block linear layers) that turns the **Krea 2** 12.8B text-to-image diffusion transformer into a unified **multi-image editor, multi-reference face/subject composer, and high-preservation photo editor** — running in **8 steps on Krea 2 Turbo** while keeping plain text-to-image bit-for-bit untouched when disabled.

- **Code, ComfyUI node, and full R&D Technical Report:** [github.com/cebeuq/krea-2-omni](https://github.com/cebeuq/krea-2-omni)
- **Full Technical Report:** [`TECHNICAL_REPORT.md`](https://github.com/cebeuq/krea-2-omni/blob/main/TECHNICAL_REPORT.md)
- **Author:** [cebeuq](https://github.com/cebeuq)

![Krea 2 Omni v1 + LARP Realism Add-On Showcase](assets/hero_showcase.jpg)

*All showcase examples were generated and edited in 8 Euler steps with **Krea 2 Turbo + LARP Realism Add-On + Krea 2 Omni v1** using 100% synthetic scenes prompted from [promptlibrary.space](https://promptlibrary.space).*

---

## Model Specs

| Property | Value |
|---|---|
| **Release file** | `krea2_omni_v1.safetensors` |
| **File size** | `858,839,088` bytes (`~819 MiB`) |
| **SHA-256** | `38c5f6cec18314a96876ae557f0c3883a461191da79b1fb38e25652c46b3e7dd` |
| **Adapter architecture** | Rank-128 BF16 LoRA on all 8 linear layers (`wq, wk, wv, gate, wo, mlp.gate, mlp.up, mlp.down`) × 28 DiT blocks (`448` tensors, `429,391,872` parameters) |
| **Trained on** | `krea/Krea-2-Raw` + frozen `Qwen/Qwen3-VL-4B-Instruct` |
| **Recommended serving base** | `krea/Krea-2-Turbo` (8 steps, Euler `simple`, shift `1.15`, CFG `1.0`) — also compatible with `krea/Krea-2-Raw` (28 steps, CFG `4.0`) and realism LoRAs |
| **Supported inputs** | **Edit mode:** 1 canvas photo (`Picture 1`) + 0–4 extra references (`Pictures 2–5`) · **New-picture mode:** 1–4 references (`Pictures 1–4`) |
| **Zero-ref T2I invariance** | `0.0` max absolute delta when switched off for text-only jobs |

---

## Optional LARP Realism Add-On (Included)

For unretouched, straight-off-the-phone photographic realism (used across all showcase examples below), stack the companion **LARP Realism Add-On** LoRAs **before** `krea2_omni_v1.safetensors`:

| File | Role | Rank | Size | SHA-256 | Strength |
|---|---|---:|---:|---|---:|
| `realism_addon/larp_realism.safetensors` | Photo-trained realism base LoRA (7,483 real photos, trigger-free) | 384 | `2.55 GiB` | `f61aed9439b4de0304097682bf469fe11df8c5f9d725c7d5de42cbf526f470fd` | `1.0` |
| `realism_addon/larp_deslop.safetensors` | Optional lightweight anti-slop refinement add-on stacked on `larp_realism` | 32 | `204.8 MiB` | `8761d3208e9975ce672f9fd8713bb25168a0e1d85b2d4642440ff0de5b63cb20` | `1.0` |

**Stacking order:** `Krea 2 Turbo` → `larp_realism (1.0)` → `larp_deslop (1.0)` → `krea2_omni_v1 (1.0)` → `Krea2OmniConditioning`. Pair with detailed camera-grounded photography prompts (such as [promptlibrary.space](https://promptlibrary.space)) for best results.

---

## How It Works (Unified In-Context Truthful Grid)

Untouched Krea 2 is a text-to-image model whose 3-axis RoPE `(frame, row, col)` leaves `frame = 0` everywhere. Krea 2 Omni v1 uses the unused frame axis plus clean `t = 0` reference tokens inside a single unified attention sequence:

| Mode | Picture 1 Placement | Extra Pictures (`2..5`) | Purpose |
|---|---|---|---|
| **In-place edit (`GRID`)** | **Frame 1**, exact output `(row, col)` grid | **Frames 2–5**, right of output (`768²` max, `2 × 768²` shared budget) | Removals, additions, replacements, outfit/hair/expression edits, color/lighting changes, multi-ref face swaps |
| **Reframe / Zoom / Angle (`SHIFTED`)** | **Frame 1**, right of output (`col >= tw`) | **Frames 2–5**, right of output | Zoom-out, outpaint, extend, reframing, camera angle / profile changes (routed automatically by clause-bounded routing) |
| **New picture (`COMPOSE`)** | **Frame 2** (no canvas on frame 1) | **Frames 3–5**, right of output (max 4 total) | Generate a brand-new scene from 1–4 person/object/outfit reference photos |

---

## Quick Start (ComfyUI)

Krea 2 Omni v1 **requires** the accompanying standalone ComfyUI custom node (`comfyui/krea2_omni` in the [GitHub repo](https://github.com/cebeuq/krea-2-omni)) to assign exact `GRID` / `SHIFTED` / `COMPOSE` RoPE frame positions and Qwen3-VL `384×384` preview formatting. Standard ComfyUI reference-latent nodes put all references on `(frame i, 0, 0)` without the trained layout.

```bash
git clone https://github.com/cebeuq/krea-2-omni.git
cp -r krea-2-omni/comfyui/krea2_omni /path/to/ComfyUI/custom_nodes/krea2_omni
```

1. Download `krea2_omni_v1.safetensors` (and optionally the `realism_addon/` files) into `ComfyUI/models/loras/`.
2. Load `krea2_turbo_bf16.safetensors` (or a quantized Krea 2 Turbo build), `qwen3vl_4b`, and the standard Krea 2 VAE (`qwen_image_vae`).
3. Attach `LoraLoaderModelOnly` (`krea2_omni_v1.safetensors`, `strength_model = 1.0`) before **Krea 2 Omni v1 Conditioning** (place LARP add-on LoRAs upstream if used).
4. Sample with **KSampler**: `steps = 8`, `cfg = 1.0`, `sampler_name = euler`, `scheduler = simple`.
5. For **text-only** prompts (0 images), turn `krea2_omni_v1` off (`0.0`).

### Prompt Format Cheat Sheet
- **In-place edit:** `Remove the glass on the counter. Keep everything else exactly the same.`
- **Multi-ref swap (`image_1` = scene, `image_2..5` = person):** `Replace the woman in Picture 1 with the exact same person from Pictures 2-4, matching her face, eyes, nose, lips, and hair. Keep everything else in Picture 1 exactly the same: the pose, outfit, background, lighting, and camera angle.`
- **New picture (`mode = new picture from references`, 1–4 images):** `New picture. Person: Pictures 1-3. Make one photo of her walking down a rainy Tokyo street at night, candid 35mm flash.` *(Using `2.4×` head crops for person refs gives ~`+0.10` higher face likeness.)*

---

## Benchmarks

### Sealed Benchmarks (Strictly Held-Out WebFace42M ViT-L)

Evaluated on sealed unseen test sets under matched `in_place` routing:

| Benchmark | Metric | **Krea 2 Omni v1** | Notes |
|---|---|---:|---|
| **Sealed Multi-Ref Swaps** (120 unseen swaps, M+F, 1–4 refs) | Held-out ViT-L likeness (`toA`) ↑ | **`0.4594`** | Base Krea 2 without Omni: `~0.06` |
| | Held-out ArcFace likeness (`toA`) ↑ | **`0.4699`** | `1.06×` ViT-L/ArcFace parity (no metric hacking) |
| | Scene identity bleed (`toB`, lower better) ↓ | **`0.0960`** | Low unwanted source-face retention |
| | Strict swap pass (`toA >= 0.40` & margin `>= 0.30`) ↑ | **`65.0%`** | Female `73.3%`; 3-ref female `100.0%` (`0%` leak) |
| | Identity leak (`toB > toA`, lower better) ↓ | **`13.3%`** | Multi-face artifacts `15.8%` |
| | Spatial LPIPS: outside-face / clothing / far background ↓ | **`0.0761`** / **`0.0210`** / **`0.0168`** | High scene & wardrobe preservation |
| **Sealed Keep-ID** (90 unseen 2-person edits: keep Pic 1 face, transfer Pic 2 outfit/hair/pose) | Held-out ViT-L (`keep_toA`) ↑ | **`0.4684`** | Concise outfit `0.594`, pose `0.418`, detailed outfit `0.416`, hair `0.372` |
| | Keep-ID pass rate ↑ | **`48.9%`** | Preserves Picture 1 face while applying Picture 2 edit |
| **General Editing & Invariance** | Untouched-area PSNR (Set R edits) ↑ | **`27–29 dB`** | Strong local pixel preservation |
| | Text-to-image invariance (0 images) | **`0.0` exact** | Bit-identical base Krea 2 when Omni LoRA is off |

---

## Visual Examples (43 Examples · 12 Categories)

<details>
<summary><strong>01–04 · Removal, Addition, Replacement, Color &amp; Material</strong></summary>

![Object Removal](assets/examples/01_removal.jpg)
![Object Addition](assets/examples/02_addition.jpg)
![Object Replacement](assets/examples/03_replacement.jpg)
![Color and Material](assets/examples/04_color_material.jpg)
</details>

<details>
<summary><strong>05–09 · Wardrobe, Weather/Background, Text, Portrait &amp; Camera Reframing</strong></summary>

![Wardrobe](assets/examples/05_wardrobe.jpg)
![Weather and Background](assets/examples/06_lighting_bg.jpg)
![Text and Signage](assets/examples/07_text.jpg)
![Portrait Edits](assets/examples/08_portrait.jpg)
![Shifted Camera and Reframing](assets/examples/09_shifted.jpg)
</details>

<details>
<summary><strong>10–12 · Multi-Image Keep-ID, Multi-Ref Identity Swaps &amp; New-Scene Composition</strong></summary>

![Keep-ID Transfer](assets/examples/10_keepid.jpg)
![Multi-Ref Swaps](assets/examples/11_swap.jpg)
![Multi-Ref Scene Composition](assets/examples/12_compose.jpg)
</details>

---

## Known Limitations

- **Unedited-region drift on complex local edits:** Because Krea 2 redraws the whole canvas in 8 steps without an explicit pixel-copy mask, subtle drift outside the requested edit region remains the main failure mode on difficult local edits.
- **Long prompts (> 200 words) and thin edit categories:** Accuracy drops on very dense prompts (frozen 4B Qwen3-VL text encoder) and under-represented categories such as zoom-out, multi-object removal, and extreme camera-angle changes.
- **Native resolution:** v1 was trained at `1.0 MP` (`1024×1024` equivalent area); rendering well past base Krea 2's native resolution degrades composition.
- **Keep-ID hair transfers:** Hair transfers from a second person remain the hardest Keep-ID subtype (`0.3719` sealed `keep_toA` vs `0.5941` for concise outfit transfers).

---

## Citation / Provenance

If you build on Krea 2 Omni v1 or the R&D findings in the technical report, please link to [github.com/cebeuq/krea-2-omni](https://github.com/cebeuq/krea-2-omni).
