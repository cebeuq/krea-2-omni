<h1 align="center">Krea 2 Omni v1</h1>

<p align="center">
  <strong>by <a href="https://github.com/cebeuq">cebeuq</a></strong>
  <br><br>
  <a href="https://huggingface.co/cebeuq/krea-2-omni-v1"><img alt="weights" src="https://img.shields.io/badge/Hugging%20Face-krea--2--omni--v1-ffd21e?style=flat"></a>
  &nbsp;
  <img alt="base" src="https://img.shields.io/badge/base-Krea%202%20(12.8B%20DiT)-2ea44f?style=flat">
  &nbsp;
  <img alt="adapter" src="https://img.shields.io/badge/LoRA-rank%20128%20%C2%B7%20859%20MB%20BF16-4b32c3?style=flat">
  &nbsp;
  <img alt="steps" src="https://img.shields.io/badge/serving-8%20steps%20Turbo-0969da?style=flat">
</p>

**Krea 2 Omni v1 turns Krea 2 — a 12.8B single-stream text-to-image Diffusion Transformer with zero native editing or identity-preservation ability — into a unified multi-image editor, multi-reference face/subject swapper, and reference-driven composer through a single 859 MB rank-128 BF16 LoRA. It runs in 8 Euler steps on Krea 2 Turbo, pairs cleanly with the included LARP realism add-on, and leaves text-to-image bit-for-bit untouched when disabled.**

<p align="center">
  <img src="assets/hero_showcase.jpg" alt="Krea 2 Omni v1 + LARP Realism Add-On Showcase" width="100%">
</p>

*All 43 showcase examples below were generated and edited in 8 Euler steps with **Krea 2 Turbo + LARP Realism Add-On + Krea 2 Omni v1** using 100% synthetic scenes prompted from [promptlibrary.space](https://promptlibrary.space) (no real people or private photos).*

This repository contains:
- **[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md)** — the complete R&D technical report: base-model weight & attention dissection, why parallel adapters and beside-packing failed, how the truthful-grid RoPE pathway unlocked high-preservation editing (`12.6 dB -> 26.2 dB` untouched PSNR in 800 samples), the disjoint-batch gradient-meter proof of data exhaustion vs capacity, the swap/Keep-ID ablation campaign, and evaluation methodology.
- **[`comfyui/krea2_omni/`](comfyui/krea2_omni/)** — standalone, zero-dependency ComfyUI custom node (`Krea2OmniConditioning`) implementing exact `GRID` / `SHIFTED` / `COMPOSE` RoPE frame positions, Qwen3-VL `384×384` image conditioning, clause-bounded routing, and safetensors metadata auto-detection.
- **[`realism_addon/`](realism_addon/)** — optional **LARP Realism Add-On** guide, checksums, and ComfyUI stacking order for raw, unretouched, straight-off-the-phone photographic realism.
- **[`training/`](training/)** — reference implementation of the unified RoPE pathway & routing rules ([`editpath.py`](training/editpath.py)) and full training recipe ([`RECIPE.md`](training/RECIPE.md)).
- **[`prompts/ROUTING_AND_PROMPTS.md`](prompts/ROUTING_AND_PROMPTS.md)** — exact prompt formats for in-place edits, shifted reframing, multi-ref swaps, Keep-ID edits, and `New picture.` composition.
- **[`huggingface/README.md`](huggingface/README.md)** — model card for the `krea2_omni_v1.safetensors` weights on Hugging Face.

---

## Headline Numbers

Measured on strictly held-out sealed test sets (WebFace42M ViT-L never seen in training) under matched `in_place` routing for **Krea 2 Omni v1** (SHA-256 `38c5f6ce...`):

| Evaluation | Metric | **Krea 2 Omni v1** | Notes |
|---|---|---:|---|
| **Sealed Multi-Ref Swaps** *(120 unseen swaps, M+F, 1–4 refs)* | Held-out ViT-L likeness (`toA`) ↑ | **`0.4594`** | Base Krea 2 without Omni: `~0.06` |
| | Held-out ArcFace likeness (`toA`) ↑ | **`0.4699`** | `1.06×` ViT-L/ArcFace parity (no metric hacking) |
| | Unwanted scene-face bleed (`toB`) ↓ | **`0.0960`** | Low source-identity retention |
| | Strict pass (`toA >= 0.40`, margin `>= 0.30`) ↑ | **`65.0%`** | Female `73.3%`; 3-ref female `100.0%` (`0%` leak) |
| | Identity leak (`toB > toA`) ↓ | **`13.3%`** | Multi-face artifacts `15.8%` |
| | Spatial preservation (far background LPIPS) ↓ | **`0.0168`** | Clothing/torso LPIPS `0.0210`; outside-face `0.0761` |
| **Sealed Keep-ID** *(90 unseen 2-person keep-face edits)* | Held-out ViT-L (`keep_toA`) ↑ | **`0.4684`** | Concise outfit `0.594`, pose `0.418`, detailed outfit `0.416`, hair `0.372` |
| | Keep-ID pass rate ↑ | **`48.9%`** | Preserves Picture 1 identity while transferring Picture 2 attributes |
| **General Edits & Safety** | Untouched-area PSNR (Set R edits) ↑ | **`27–29 dB`** | Untouched preservation on local in-place edits |
| | Text-to-image invariance (0 images) | **`0.0` exact** | Bit-identical base Krea 2 when Omni LoRA is off |

---

## Full Example Gallery (43 Examples · 12 Categories)

Every category below shows single-pass 8-step outputs from **Krea 2 Turbo + LARP Realism Add-On + Krea 2 Omni v1** (exact prompts & seeds in [`assets/examples/manifest.json`](assets/examples/manifest.json)):

<details>
<summary><strong>01 · Object Removal</strong> (3 examples — in-place GRID)</summary>
<br>
<img src="assets/examples/01_removal.jpg" alt="Object Removal" width="100%">
</details>

<details>
<summary><strong>02 · Object Addition</strong> (3 examples — in-place GRID)</summary>
<br>
<img src="assets/examples/02_addition.jpg" alt="Object Addition" width="100%">
</details>

<details>
<summary><strong>03 · Object Replacement</strong> (3 examples — in-place GRID)</summary>
<br>
<img src="assets/examples/03_replacement.jpg" alt="Object Replacement" width="100%">
</details>

<details>
<summary><strong>04 · Color &amp; Material Editing</strong> (4 examples — in-place GRID)</summary>
<br>
<img src="assets/examples/04_color_material.jpg" alt="Color and Material Editing" width="100%">
</details>

<details>
<summary><strong>05 · Wardrobe &amp; Styling</strong> (4 examples — in-place GRID)</summary>
<br>
<img src="assets/examples/05_wardrobe.jpg" alt="Wardrobe and Styling" width="100%">
</details>

<details>
<summary><strong>06 · Weather, Lighting &amp; Background Swaps</strong> (4 examples — in-place GRID)</summary>
<br>
<img src="assets/examples/06_lighting_bg.jpg" alt="Weather, Lighting, and Background Swaps" width="100%">
</details>

<details>
<summary><strong>07 · Text &amp; Signage Editing</strong> (3 examples — in-place GRID)</summary>
<br>
<img src="assets/examples/07_text.jpg" alt="Text and Signage Editing" width="100%">
</details>

<details>
<summary><strong>08 · Identity-Preserving Portrait Edits</strong> (4 examples — in-place GRID)</summary>
<br>
<img src="assets/examples/08_portrait.jpg" alt="Identity-Preserving Portrait Edits" width="100%">
</details>

<details>
<summary><strong>09 · Shifted-Camera &amp; Reframing</strong> (3 examples — auto-routed SHIFTED)</summary>
<br>
<img src="assets/examples/09_shifted.jpg" alt="Shifted Camera and Reframing" width="100%">
</details>

<details>
<summary><strong>10 · Multi-Image Keep-ID Garment &amp; Object Transfer</strong> (4 examples — 2 images)</summary>
<br>
<img src="assets/examples/10_keepid.jpg" alt="Multi-Image Keep-ID Transfer" width="100%">
</details>

<details>
<summary><strong>11 · Multi-Reference Identity Swaps</strong> (4 examples — scene + 3 identity refs)</summary>
<br>
<img src="assets/examples/11_swap.jpg" alt="Multi-Reference Identity Swaps" width="100%">
</details>

<details>
<summary><strong>12 · Multi-Reference Scene Composition</strong> (4 examples — 3–4 refs, no canvas)</summary>
<br>
<img src="assets/examples/12_compose.jpg" alt="Multi-Reference Scene Composition" width="100%">
</details>

---

## Quick Start (ComfyUI)

1. **Install the standalone custom node** (no third-party node packs required):

```bash
git clone https://github.com/cebeuq/krea-2-omni.git
cp -r krea-2-omni/comfyui/krea2_omni /path/to/ComfyUI/custom_nodes/krea2_omni
```

2. **Download weights** into ComfyUI's `models/` directories:
   - `krea2_omni_v1.safetensors` from [Hugging Face (`cebeuq/krea-2-omni-v1`)](https://huggingface.co/cebeuq/krea-2-omni-v1) → `models/loras/`
   - *(Optional, recommended for raw realism)* LARP Realism Add-On (`realism_addon/larp_realism.safetensors` + `realism_addon/larp_deslop.safetensors`) from the same Hugging Face repo → `models/loras/` — see [`realism_addon/README.md`](realism_addon/README.md)
   - Base Krea 2 Turbo (`krea/Krea-2-Turbo`) → `models/diffusion_models/`
   - Text encoder (`Qwen/Qwen3-VL-4B-Instruct`) → `models/text_encoders/`
   - Standard Krea 2 VAE (`Qwen/Qwen-Image`) → `models/vae/`

3. **Wire the graph** (full guide in [`comfyui/krea2_omni/README.md`](comfyui/krea2_omni/README.md)):
   - `UNETLoader` → *(optional)* `LoraLoaderModelOnly` (`larp_realism` `1.0` → `larp_deslop` `1.0`) → `LoraLoaderModelOnly` (`krea2_omni_v1.safetensors`, strength `1.0`) → **`Krea 2 Omni v1 Conditioning`** → `KSampler` (`steps = 8`, `cfg = 1.0`, `euler`, `simple`) → `VAEDecode`.
   - Connect `image_1` (canvas photo for edits, or ref 1 for new pictures) and optional `image_2`..`image_5`.
   - Turn the Omni LoRA **off** (`0.0`) for 0-image text-to-image prompts (keeping LARP active if desired).

---

## What Made It Work (Summary of R&D)

Four structural and data discoveries drove the capabilities in Krea 2 Omni v1 — detailed with full tables, negative results, and retractions in [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md):

1. **Unified Truthful-Grid RoPE Pathway.** Base Krea 2 leaves axis 0 (frame) of its 3-axis RoPE at `0` everywhere. Putting Picture 1 directly on the output's `(row, col)` grid at **frame 1** for pixel-aligned edits — while shifting non-aligned edits (zoom/reframe/angle) right of the canvas and reserving **frames 2–5** exclusively for extra refs and new-picture composition — jumped untouched-area PSNR from `12.6–17.2 dB` to **`26.2 dB` in 800 samples** (climbing to `27–29 dB`).
2. **Clause-Bounded Routing (Zero Training Cost).** Long preservation prompts (*"Keep everything else exactly the same: the pose, outfit, and camera angle"*) triggered naive keyword rules into `SHIFTED` mode. Scoping keep-clauses lifted misrouted swaps from **`0% -> 60%` pass** with `0/120` false shifts on the sealed swap benchmark.
3. **The Gradient Meter Exposed Data Exhaustion, Not Capacity.** Rank 512 and full 12.15B-weight fine-tuning moved nothing because the rank-128 LoRA only needed `8.2` effective SVD directions/layer on the spent 36k pool (`disjoint m=64 cosine = 0.007 ± 0.004`, `N/S = 5,000–12,000`). Targeted unseen pools immediately lit up (`multi-removal N/S ~30`, `reverse swaps cos = 0.866, N/S = 9–10`).
4. **Reverse-Pair Supervision + Capped Hair-Excluded Grey-Face Anchoring.** Building swap pairs backwards from real photos (`rswap`) drove our largest identity jump (`+0.146` likeness). Adding a log-capped (`w=2.0, cap=0.001`), hair-excluded face-interior anchor evaluated with the donor's face greyed out resolved the swap-vs-Keep-ID trade-off without the `5.2×` gradient-clip starvation caused by whole-image grey anchors.

---

## Repository Layout

```text
krea-2-omni/
├── README.md                      # Project overview, gallery & quick start
├── TECHNICAL_REPORT.md            # Full R&D report (methods, data, ablations, dead ends)
├── comfyui/krea2_omni/
│   ├── __init__.py                # Standalone Krea2OmniConditioning ComfyUI node
│   └── README.md                  # ComfyUI install & sampler settings
├── realism_addon/
│   └── README.md                  # Optional LARP Realism Add-On guide & checksums
├── training/
│   ├── editpath.py                # Reference RoPE layout & clause-bounded routing
│   └── RECIPE.md                  # Exact Krea 2 Omni v1 training recipe & loss table
├── prompts/
│   └── ROUTING_AND_PROMPTS.md     # Prompt templates & optional VLM enhancer guide
├── assets/
│   ├── hero_showcase.jpg          # Curated 10-capability before/after showcase
│   ├── multiref_strip.jpg         # Keep-ID, Swap, and Compose strip
│   └── examples/                  # 12 categorized showcase sheets (43 examples) + manifest.json
└── huggingface/
    └── README.md                  # Hugging Face model card for krea2_omni_v1.safetensors
```

---

## Acknowledgements

- **[Krea](https://huggingface.co/krea)** for Krea 2 Raw and Krea 2 Turbo.
- **[Qwen](https://huggingface.co/Qwen)** for Qwen3-VL-4B-Instruct and Qwen-Image components.
- **[ComfyUI](https://github.com/comfyanonymous/ComfyUI)** for the node execution framework.
