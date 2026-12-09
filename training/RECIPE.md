# Training Recipe — Krea 2 Omni v1

This document records the exact architecture, data pools, loss terms, and optimization schedule that produced **Krea 2 Omni v1** (`krea2_omni_v1.safetensors`, SHA-256 `7ac245cad1175d2fd894def2d3e59bb774e73d11eddf223228fc6c0fb8532d84`).

---

## 1. Base & Adapter Specification

| Component | Specification |
|---|---|
| **Training base** | `krea/Krea-2-Raw` (12,820,073,036 params; 28 single-stream blocks, width 6,144, 48 Q / 12 KV heads, BF16) |
| **Serving base** | `krea/Krea-2-Turbo` (8-step Euler `simple`, shift `1.15`, CFG `1.0`, BF16; compatible with upstream realism LoRAs) |
| **Text encoder** | `Qwen/Qwen3-VL-4B-Instruct` (4.44B; frozen, language model quantized 4-bit NF4 during training, vision tower BF16) |
| **Adapter** | Rank-128 BF16 LoRA on **all 8 linear layers of all 28 DiT blocks** (`attn.{wq,wk,wv,gate,wo}`, `mlp.{gate,up,down}` = 224 layers, 448 tensors, **429,391,872** trainable parameters, `858,839,136` bytes). `TextFusionTransformer`, `first`/`last`, time MLP, and norms stay frozen. |
| **Zero-ref invariance** | Adapter strength is `1.0` when ≥ 1 reference image is attached and `0.0` with no images (`noref_maxabs = 0.0` verified at every checkpoint). |

---

## 2. Input Geometry & Resolution

- **Output canvas:** `1.0 MP` (`1,048,576` px, sides snapped to multiples of 16), 4,096 latent tokens (`16×16` px per DiT token).
- **In-place edit (`GRID`):** Picture 1 resized to exact output `(W, H)` (or aspect-matched `1.0 MP` if aspect differs by ≥ 1%), encoded as clean `t = 0` tokens on **RoPE frame 1** at the output's exact `(row, col)` coordinates.
- **Non-aligned edit (`SHIFTED`):** Requests matching zoom-out, outpaint, reframe, extend, or camera-angle changes place Picture 1 on **frame 1** right of the output canvas (`col >= tw`).
- **Extra reference pictures (`Pictures 2..5`):** Up to 4 extra pictures (`max_extras = 4`), each capped at `768×768` (`589,824` px) under a shared **`2 × 768² = 1,179,648` px** budget, placed on **frames 2..5** right of the output.
- **New-picture composition (no canvas):** All 1–4 references encoded under the shared extra budget and placed on **frames 2..5** (`nosrc_frame = 2`); **frame 1 is never used**, keeping `frame = 1` unambiguous.
- **VLM previews:** All pictures shown to Qwen3-VL as `Picture N: <|vision_start|><|image_pad|><|vision_end|>` ahead of the prompt, downscaled (never upscaled) to `<= 384×384` px area.

---

## 3. Training Schedule & Data Composition

Krea 2 Omni v1 was trained across three cumulative stages totaling **178,000 samples** on 64 GB GPUs (~780 samples/hr on 2 cards, ~1,460 samples/hr on 4 cards; ~56.8 GiB peak VRAM per card at 1 MP):

1. **Stage 1 — Base Omni Edit + Composition (`0 -> 152,000` samples):**
   - ~36,338 curated rows (~20,807 distinct before/after pairs):
     - ~9,800 single- and multi-image teacher edits (86% survival through aspect/zoom/alignment filters, with local edits pasted back onto source pixels outside the edit mask and collateral drift stripped).
     - ~14,728 forward + reverse edit pairs (real/base targets on reverse rows).
     - ~2,200 programmatic code-made edits (zoom-out, extend, overlay removal).
     - ~3,756 filtered multi-picture person compositions + ~2,338 real-photo person compositions (`compose_person_real`) + 557 garment-transfer rows + 1,095 multi-object compositions + 415 put-person real rows.
   - Started at `0.59 MP` and stepped to `1.0 MP` at `60,000` samples; LR `2e-4 -> 1e-4`, EMA decay `0.998` per optimizer step.
2. **Stage 2 — Reverse-Swap + Identity Supervision (`152,000 -> 176,000` samples):**
   - Added 155 reverse-swap rows (`rswap`: real photo of person A as ground-truth target; teacher paints stranger B into the photo as source; A's other photos as references) plus differentiable face-embedding loss on swaps.
3. **Stage 3 — Final Swap & Keep-ID Precision Stage (`176,000 -> 178,000` samples):**
   - Continued from the Stage-2 EMA weights for **2,000 samples** (250 AdamW steps, 8 samples/step, `lr = 4e-5`, 20-step warmup, weight decay `1e-4`, `grad_clip = 0.019`, LoRA weights in fp32), keeping a frozen Stage-2 copy as the velocity anchor.
   - Added 226 clean multi-ref swap rows (124 backward real-photo targets + 102 forward teacher targets across men and women, both concise and detailed prompt styles) + 250 additional reverse-swap rows + 500 two-person Keep-ID counterexample bundles (`10%` draw share).
   - **Shipped weight:** Raw end-of-stage checkpoint (`krea2_omni_v1.safetensors`), which outperformed its lagging EMA on Keep-ID (`0.3667` vs `0.3072` dev).

---

## 4. Objective Function (Final Stage)

| Loss Term | Exact Formulation | Where / Noise Band | Weight |
|---|---|---|---|
| **Flow Matching (FM)** | $x_t = (1-t)z_0 + t\epsilon$, velocity MSE $\overline{\|v_\theta(x_t, t) - (\epsilon - z_0)\|_2^2}$ | All standard rows; ordinary rows use $\sigma(\mathcal{N}(0,1))$, 50% of swap & anchored rows use the 8 served Turbo levels $\{1.000, 0.957, 0.905, 0.840, 0.760, 0.655, 0.513, 0.311\}$ with `±0.015` jitter | `1.0` |
| **Changed / Unchanged Split** | For edit masks covering `0.2%–70%` of the frame: $0.5 \cdot \mathcal{L}_{\text{changed}} + 0.5 \cdot \mathcal{L}_{\text{unchanged}}$ | Masked edit rows | `0.5 : 0.5` |
| **Differentiable Identity Pull** | One-step clean estimate $\hat{z}_0 = x_t - t v_\theta$, face ROI decoded and embedded by 2 of 3 face models (ArcFace, Buffalo/InsightFace, CurricularFace; ViT-L WebFace42M held strictly out for eval), $\text{ReLU}(1 - \cos_{\text{cal}})$ | Same-photo outfit/hair edits toward source face (`t <= 0.65`; disabled on expression/accessory); composition & swap rows toward target/ref face (`t <= 0.78` on swaps; 50% forward ref blend) | `0.05` |
| **Swap Scene-Face Repulsion** | Repulsion penalty pushing swapped face away from original scene person B (`cap = 0.40`) | Swap rows (`t <= 0.78`) | `0.04` |
| **General Velocity Anchor** | Split `0.5 : 0.5` velocity MSE against frozen Stage-2 anchor on identical inputs | 50% of single-image non-swap rows, 100% of multi-image non-swap rows | `6.0` |
| **Swap Background Anchor** | Velocity MSE against frozen Stage-2 anchor on unchanged region only | 50% of swap rows | `6.0` |
| **Keep-ID Counterexample Anchor** | Velocity MSE against frozen Stage-2 anchor (`0.5` face box + `0.5` outside) on two-person Keep-ID prompts (e.g., outfit/hair transfer while keeping Picture 1's face); no FM term; high-noise biased (`50%` at `1.0/0.957`, `30%` at `0.905–0.76`, `20%` at `0.655/0.513`) | `10%` of all training draws | `24.0` |
| **Capped Grey-Face Anchor** | Additive velocity anchor against frozen Stage-2 anchor evaluated with the donor's face greyed out in reference images, restricted to **hair-excluded face interior**, log-capped via $c \log(1 + e/c)$ (`c = 0.001`), linearly ramped over 75 steps | Keep-ID rows of the 3 hardest overswapping prompt types (`outfit_writer`, `hair`, `pose_outerwear`) | `2.0` |

---

## 5. Key Safetensors Header Metadata

`krea2_omni_v1.safetensors` embeds the exact runtime parameters read automatically by the ComfyUI node:

```json
{
  "format": "krea2_edit_v1",
  "role": "edit",
  "layout": "grid",
  "truthful": "1",
  "rank": "128",
  "area": "1048576",
  "area_extra": "589824",
  "extra_budget": "1179648",
  "nosrc_frame": "2",
  "changed_w": "0.5",
  "te4": "lm"
}
```

> **Note on merging/blending:** If you merge or convert this checkpoint, preserve `__metadata__` verbatim — stripping `area_extra`, `extra_budget`, and `nosrc_frame` causes reference sizing mismatches and slowdowns at inference time.
