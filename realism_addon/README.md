# LARP Realism Add-On for Krea 2 Omni v1

Krea 2 Omni v1 (`krea2_omni_v1.safetensors`) works directly on vanilla Krea 2 Turbo, **and** pairs cleanly with the **LARP Realism Add-On** LoRAs for raw, unretouched, straight-off-the-phone photographic realism.

All showcase examples in this repository were generated and edited with **Krea 2 Turbo + LARP Realism Add-On + Krea 2 Omni v1**.

## Included Realism Add-On Weights (Hugging Face)

Hosted alongside `krea2_omni_v1.safetensors` in `cebeuq/krea-2-omni-v1/realism_addon/`:

| File | Role | Rank | Precision | Size | SHA-256 | Recommended Strength |
| --- | --- | ---: | --- | ---: | --- | ---: |
| `larp_realism.safetensors` | Photo-trained realism base LoRA (7,483 captioned real photos, all 256 DiT linears, trigger-free) | 384 | BF16 | 2.55 GiB (`2,742,353,416` B) | `f61aed9439b4de0304097682bf469fe11df8c5f9d725c7d5de42cbf526f470fd` | `1.0` |
| `larp_deslop.safetensors` | Optional lightweight anti-slop refinement LoRA stacked on `larp_realism` (224 DiT block linears) | 32 | BF16 | 204.8 MiB (`214,750,336` B) | `8761d3208e9975ce672f9fd8713bb25168a0e1d85b2d4642440ff0de5b63cb20` | `1.0` |

### What each layer does

- **`larp_realism.safetensors`:** Removes glossy synthetic skin smoothing and stock-photo bokeh, introducing authentic smartphone/35mm optical characteristics, natural skin pores, unretouched fabric creases, and realistic mixed lighting. Works trigger-free on both text-to-image and editing.
- **`larp_deslop.safetensors`:** A compact 205 MiB refinement add-on stacked on top of `larp_realism` that suppresses residual synthetic polish and accidental overlay/watermark artifacts while improving prompt adherence and preserving crisp micro-texture.

## Stacking Order in ComfyUI

Always place the LARP realism LoRAs **before** `krea2_omni_v1.safetensors` in the model chain:

```text
UNETLoader (krea2_turbo_bf16.safetensors)
  └── LoraLoaderModelOnly (larp_realism.safetensors, strength = 1.0)
        └── LoraLoaderModelOnly (larp_deslop.safetensors, strength = 1.0)   [optional]
              └── LoraLoaderModelOnly (krea2_omni_v1.safetensors, strength = 1.0)
                    └── Krea2OmniConditioning → KSampler (8 steps, euler, simple, cfg 1.0)
```

Because `Krea2OmniConditioning` discovers the edit checkpoint by inspecting safetensors header metadata (`format = krea2_edit_v1`) rather than filenames, stacking `larp_realism` and `larp_deslop` upstream works automatically with zero extra configuration.

> **Text-to-image tip:** To keep exact LARP realism on pure text-to-image prompts (no input images), bypass or set `krea2_omni_v1.safetensors` strength to `0.0` while leaving `larp_realism` (+ `larp_deslop`) at `1.0`.

## Prompting for Zero-Slop Realism

Short generic prompts (e.g., *"candid 35mm photograph, shallow depth of field, warm sunlight"*) push any diffusion model toward sterile stock photography. Pair the LARP add-on with detailed, grounded photography prompts — such as the candid everyday camera prompts from [promptlibrary.space](https://promptlibrary.space) — describing:

- Exact framing and camera height/angle (e.g. chest-level iPhone shot, slightly tilted frame, handheld flash)
- Imperfect natural lighting (harsh midday overhead sun, dim cafe bulbs, direct camera flash, overcast flat daylight)
- Concrete wardrobe, background clutter, skin texture, and natural posing

When editing a realistic photo with Krea 2 Omni v1 + LARP, keep the edit instruction direct and explicit about what changes and what stays untouched; the LARP stack preserves matching grain, lighting falloff, and camera texture across the edited region.
