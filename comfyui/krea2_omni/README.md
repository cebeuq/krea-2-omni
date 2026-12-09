# Krea 2 Omni v1 — ComfyUI Custom Node

Standalone ComfyUI node implementing Krea 2 Omni v1's unified in-context reference pathway (in-place `GRID` edits, `SHIFTED` reframing/zoom/angle edits with clause-bounded routing, and multi-reference `new picture` composition).

## Install

1. Copy or symlink `comfyui/krea2_omni` into your ComfyUI `custom_nodes/` folder:

```bash
cp -r comfyui/krea2_omni /path/to/ComfyUI/custom_nodes/krea2_omni
```

2. Place the model files in your ComfyUI `models/` directories:
   - **Base diffusion model:** `krea2_turbo_bf16.safetensors` (or a quantized `krea2_turbo` build) in `models/diffusion_models/`
   - **Text encoder:** `qwen3vl_4b_bf16.safetensors` (or `qwen3vl_4b_fp8_scaled.safetensors`) in `models/text_encoders/`
   - **Standard Krea 2 VAE:** `qwen_image_vae.safetensors` in `models/vae/`
   - **Krea 2 Omni v1 LoRA:** `krea2_omni_v1.safetensors` in `models/loras/`
   - **Optional LARP Realism Add-On (recommended for unretouched raw photography):** `larp_realism.safetensors` (and optionally `larp_deslop.safetensors`) in `models/loras/` — see [`realism_addon/README.md`](../../realism_addon/README.md)

3. Restart ComfyUI and search for **Krea 2 Omni v1 Conditioning** (`Krea 2 Omni` category).

## Minimal Graph Wiring

```
[UNETLoader: Krea 2 Turbo]
        │
[LoraLoaderModelOnly: larp_realism.safetensors, strength=1.0]        (optional realism add-on)
        │
[LoraLoaderModelOnly: larp_deslop.safetensors, strength=1.0]         (optional anti-slop add-on)
        │
[LoraLoaderModelOnly: krea2_omni_v1.safetensors, strength=1.0]
        │
[Krea2OmniConditioning] ◄── [CLIPLoader: Qwen3-VL-4B]
        │               ◄── [VAELoader: qwen_image_vae]
        │               ◄── [LoadImage] -> image_1 (canvas / ref 1)
        │               ◄── [LoadImage] -> image_2..image_5 (optional refs)
        ▼
[KSampler: steps=8, cfg=1.0, sampler=euler, scheduler=simple]
        │
[VAEDecode] ──► [SaveImage]
```

## Recommended Sampler Settings

| Setting | Krea 2 Turbo (recommended) | Krea 2 Raw |
|---|---|---|
| Steps | `8` | `28` |
| CFG | `1.0` | `4.0` |
| Sampler / Scheduler | `euler` / `simple` (shift `1.15`, ComfyUI default for Krea 2) | `euler` / `simple` |
| LoRA Strength | `1.0` when images are connected; **disable (`0.0`)** for text-only T2I | `1.0` with images |
| Resolution | `1.0 MP` recommended (sides multiples of 16, e.g. `1024×1024`, `896×1152`, `1152×896`) | `1.0 MP` |

## Important Tips

- **Text-only jobs:** Turn the Krea 2 Omni LoRA **off** when no images are attached so base Krea 2 text-to-image stays bit-identical (leave the LARP add-on active if desired).
- **New-picture composition (`mode = new picture from references`):** Connect 1–4 images (`image_1`..`image_4`) and format your prompt as:
  `New picture. Person: Pictures 1-3. Make one photo of him/her ...`
  Using `2.4×` square head crops for person reference photos improves face likeness by ~`+0.10`.
- **In-place edits & swaps (`mode = auto`):** Always wire the scene/canvas photo to `image_1` and donor/object/outfit references to `image_2`..`image_5`. Describe only what changes and end with `Keep everything else exactly the same.`
