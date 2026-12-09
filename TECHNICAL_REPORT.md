# Krea 2 Omni v1: Technical Report

**Turning a 12.8B Text-to-Image Diffusion Transformer into a Unified Multi-Image Editor, Multi-Reference Swapper, and Subject Composer**

*Author: [cebeuq](https://github.com/cebeuq) · Checkpoint: `krea2_omni_v1.safetensors` (SHA-256 `38c5f6ce...`)*

---

## Abstract

We present **Krea 2 Omni v1**, an open-weights, rank-128 BF16 LoRA adapter (`429.4M` parameters, `858.8 MB`) that equips **Krea 2** — a 12.82B single-stream text-to-image Diffusion Transformer with zero native photo-editing or face-identity capability — with unified in-place image editing, non-aligned reframing/zoom/angle editing, multi-reference face swapping, Keep-ID attribute transfer, and reference-driven new-picture composition. Trained on `krea/Krea-2-Raw` and served in **8 Euler steps (CFG 1.0)** on `krea/Krea-2-Turbo`, the adapter leaves text-to-image generation bit-for-bit untouched when switched off (`noref_maxabs = 0.0`) and pairs natively with our optional **LARP Realism Add-On**.

Rather than presenting only the final weights, this report documents the full R&D arc that produced Krea 2 Omni v1 — including weight and attention dissections of Krea 2, why parallel-adapter and beside-packing architectures failed, a disjoint-batch **gradient meter** that proved data exhaustion where capacity scaling appeared flat, controlled ablations solving the swap-versus-Keep-ID trade-off, and measurement pitfalls discovered along the way.

![Krea 2 Omni v1 + LARP Realism Add-On Showcase](assets/hero_showcase.jpg)

---

## 1. Executive Summary & Headline Results

Building Krea 2 Omni v1 from base Krea 2 showed that **every large, reproducible capability jump came from four sources**:

1. **Unified Truthful-Grid RoPE geometry:** Putting Picture 1 directly on the output canvas's `(row, col)` grid on unused RoPE **frame 1** for pixel-aligned edits — and shifting non-aligned edits off-grid while reserving **frames 2–5** for extra references and new-picture composition — lifted untouched-area PSNR from **`12.6–17.2 dB` to `26.2 dB` in just 800 training samples** (climbing to `27–29 dB`).
2. **Small, high-signal, failure-targeted datasets:** When our broad 36k-row training pool reached the gradient-meter noise floor (`cos = 0.007 ± 0.004`, `N/S = 5,000–12,000`), neither rank 512 nor full 12.15B-parameter fine-tuning helped. By contrast, **155 reverse-swap rows** built backwards from real photos (`cos = 0.866`, `N/S = 9–10`) lifted swap likeness by **`+0.146`** (`0.404 -> 0.549`) and jumped sealed swap strict pass from **`33.3% -> 60.0%`**.
3. **Surgical, calibrated constraint losses:** Pairing clean multi-ref swap rows and scene-face repulsion with a **log-capped (`w = 2.0, cap = 0.001`), hair-excluded face-interior grey-donor-face anchor** pushed sealed multi-ref swap likeness up another **`+0.0555`** (`+0.0625` paired) to **`0.4594`** while *simultaneously* lifting sealed Keep-ID to **`0.4684`** and cutting far-background LPIPS to **`0.0168`**.
4. **Zero-training inference fixes:** `2.4×` head crops on new-picture person references added **`+0.095` to `+0.112`** likeness, and **clause-bounded routing** lifted misrouted preservation-clause swaps from **`0% -> 60%` pass** (`0/120` false shifts on the sealed swap set).

### Sealed Benchmark Results (Krea 2 Omni v1)

All identity metrics below were evaluated once on strictly held-out sealed test sets using a **WebFace42M ViT-L** model never used in training, under matched `in_place` routing:

| Sealed Benchmark | Metric | **Krea 2 Omni v1** | Notes |
|---|---|---:|---|
| **Sealed Multi-Ref Swaps** *(120 unseen swaps, M+F, 1–4 refs)* | `vit_toA_held` (target likeness) ↑ | **`0.4594`** | Base Krea 2 without Omni: `~0.06` |
| | `arc_toA_held` (ArcFace cross-check) ↑ | **`0.4699`** | `1.06×` ViT-L/ArcFace parity (zero metric hacking) |
| | `vit_toB_scene` (unwanted scene bleed) ↓ | **`0.0960`** | Low source-identity retention |
| | Strict pass (`toA >= 0.40`, `toA - toB >= 0.30`) ↑ | **`65.0%`** | Female `73.3%`; 3-ref female `100.0%` (`0%` leak) |
| | Identity leak (`toB > toA`) ↓ | **`13.3%`** | Multi-face artifacts `15.8%` |
| | Spatial LPIPS: `out_face` / `clothing_torso` / `FAR_SCENE_BG` ↓ | **`0.0761` / `0.0210` / `0.0168`** | Strong untouched scene & clothing preservation |
| **Sealed Keep-ID 90** *(90 unseen 2-person keep-face edits)* | `keep_toA` (keep Picture 1 face) ↑ | **`0.4684`** | Concise outfit `0.594`, pose `0.418`, detailed outfit `0.416`, hair `0.372` |
| | Keep-ID pass rate ↑ | **`48.9%`** | Preserves Picture 1 face while transferring Picture 2 attributes |
| **General Edits & Invariance** | Untouched-area PSNR (Set R edits) ↑ | **`27–29 dB`** | Up from `12.6–17.2 dB` on parallel/beside baselines |
| | Text-to-image invariance (0 images) | **`0.0` exact** | Bit-identical base Krea 2 when Omni LoRA is off |

---

## 2. Dissecting Base Krea 2 Before Modifying It

Before committing compute to editing architectures, we ran weight-level, forward-pass, attention-map, and step-swap dissections directly on the BF16 `krea/Krea-2-Raw` and `krea/Krea-2-Turbo` checkpoints.

### 2.1 Architecture Breakdown (`12,820,073,036` Parameters)

Krea 2 is a **single-stream** Diffusion Transformer: text tokens, noisy output tokens, and clean reference tokens share **every block weight and one joint attention softmax**:

| Module | Structure | Parameters | Share | Trained in Omni v1? |
|---|---|---:|---:|---|
| `first` / `last` | Patch linear `64 <-> 6,144` (`16×16` px/token) | `0.81 M` | `0.01%` | Frozen |
| `tmlp` + `tproj` | Shared time embedding (`256 -> 6,144 -> 6×6,144`) | `265.9 M` | `2.07%` | Frozen |
| `txtfusion` + `txtmlp` | 2 layer-wise blocks + 12→1 projector + 2 cross-token blocks (width 2,560) + lift to 6,144 | `396.9 M` | `3.10%` | Frozen |
| `blocks[0..27]` | 28 × `SingleStreamBlock` (width 6,144; 48 Q / 12 KV heads × 128; `attn.gate`; SwiGLU 16,384) | `12,156.5 M` | `94.82%` | **Yes (rank-128 LoRA on all 8 linears = 224 layers)** |
| **External:** `Qwen3-VL-4B` | 36-layer LM (width 2,560) + 415M vision tower; stacks 12 layers (`2, 5, ..., 35`) | `4,437.8 M` | — | Frozen (NF4 in train) |

Three structural findings immediately constrained every downstream design choice:

1. **Zero spare capacity & the Block-0 singularity.** No zero tensors, dead rows, or unused input channels exist anywhere in the base weights. **Block 0** behaves as a hard router: a single Q/K head dimension carries a learned gain of **`52.8`** (`2,792` after $q \cdot k$), spreading attention logits across `100–250` units (vs `2–5` in Blocks 1–2) and lifting picture-token RMS from `0.47` to `18.4`. Untouched Turbo is hyper-sensitive to any clean reference tokens in the sequence (moving outputs `55–91%` at $t = 0.905$ and `36–41%` at $t = 0.513$). Soft logit penalties (`-8`) fail because Block 0 ignores them (`24%` residual shift); only structurally omitting reference tokens (and switching the LoRA off on 0-image jobs) guarantees exact `0.000` T2I preservation.
2. **Free RoPE frame axis.** Krea 2's 3-axis RoPE ($\theta = 1000$) allocates `32` dims to **frame**, `48` to **row**, and `48` to **column** per 128-dim head. The base text-to-image model sets `frame = 0` everywhere (and `(0, 0, 0)` for all text tokens), leaving the entire frame axis unused and available to separate output, canvas source, and extra references cleanly.
3. **Orthogonal depth & step specialization (Turbo 8-step Euler `simple`, shift `1.15`).** Prompt-swap and LoRA-ablation sweeps across the 8 Turbo noise levels ($t = [1.000, 0.957, 0.905, 0.840, 0.760, 0.655, 0.513, 0.311]$) revealed a sharp separation of labor:

| What Gets Decided | Active Steps ($t$) | Dominant Blocks | Measured Evidence |
|---|---|---|---|
| **Layout, pose, lighting, named object, color** | **Steps 1–3** (`1.00–0.84`) | Blocks 0–10 (`text` attn peaks `40–56%` in Blocks 5–10) | Swapping prompt after Step 3 leaves layout corr **`0.97`** to Prompt A; **26 of 31** edit background-drift failures are already visible after Step 3 |
| **Photographic look (realism LoRA `LARP`)** | **Steps 1–2** (`1.00, 0.96`) | Blocks 0–13 (`78%` norm in 0–6, `13%` in 7–13, `1%` each in 14–27) | `LARP` accounts for `42%` of Turbo output in Steps 1–2 vs `5–7%` in Steps 6–8; `LARP` in Steps 1–2 alone reproduces the full `LARP` image |
| **Face identity** | **Steps 5–8** (`0.76–0.31`) | Blocks 18–24 (plus layout routing in 8–10) | Cutting target-to-ref attention in last 9 blocks kills `75%` of likeness; cutting first 9 kills `~0%`; ref pathway active only in Steps 5–8 keeps `84–93%` of likeness |
| **Fine pixel detail (`< 8 px`) & Turbo distillation** | **Steps 5–8** (half in 7–8) | Blocks 22–27 (`block 27` shifted `4.5%` Raw→Turbo, `76%` rank-1) | Prompt-swap fine corr `0.68` after Step 4 → `0.94` after Step 6; Raw-trained LoRAs amplify **`1.8×–2.8×`** on Turbo in Steps 6–8 |

### 2.2 The Dual-Channel Reference Discovery

Krea 2 receives uploaded images through **two completely separate channels** with opposite strengths:

- **Channel 1 — Qwen3-VL Vision Tokens (`<= 384×384`, ~144–151 tokens/image inside the text prefix):** Untouched Krea 2 *already reads this channel strongly* (`15.8%` attention with LoRA off), copying clothing, accessories, glasses, pose, and background zero-shot. However, it carries **virtually zero facial identity** (`0.06–0.11` ViT-L cosine vs `0.01` stranger and `0.73` real photo), and because Qwen3-VL is a causal LM where pictures precede the text prompt, **changing the prompt moves VLM picture tokens by exactly `0.000`**.
- **Channel 2 — Clean Reference Latent Tokens (`t = 0` modulation in the DiT sequence):** Untouched Krea 2 ignores these tokens (`2–5%` attention vs `27%` uniform share; `-0.06` to `0.06` face match) and paints collages when they are present. Once trained with our LoRA, target face tokens triple their reference attention (concentrating `53%` of reference attention onto the reference's face box — `3.4×` above chance — driven primarily by ~60 specialized heads out of 1,344). Removing VLM previews drops likeness only from `0.53 -> 0.51`, whereas removing clean reference tokens collapses likeness to `0.06` (and cutting target-to-ref attention drops likeness `0.57 -> 0.09`).

**Design takeaway:** Treat Qwen3-VL image tokens as the cheap semantic/attribute/pointer channel (`"Picture 1"` vs `"Picture 2"`, clothes, objects) and clean DiT reference tokens as the pixel- and identity-carrying channel.

---

## 3. Architecture Design: Failed Alternatives → Unified Truthful Grid

### 3.1 Early Probes & Dead Ends

Before arriving at the unified truthful-grid architecture, we ruled out several tempting alternatives:
- **Training resolution (`640 px` vs `1.0 MP` vs `2.0 MP`):** Stepping training from `640 px` to **`1.0 MP`** delivered **`+0.115`** likeness, and adding a differentiable **3-face-model loss** added another **`+0.077`**. Pushing whole-image training to `2.0 MP` left faces flat (`-0.021`) while collapsing blind photographic look preference from **`40% -> 26% -> 7%`**. Merging the realism LoRA into the base during synthetic training merely taught the edit LoRA to cancel realism.
- **External parallel reference adapters:** Adding a frozen-Krea parallel reference lane with a second cross-attention pathway failed to learn across four learning-rate/face-loss variants and produced only `12.6–14.0 dB` untouched-area PSNR on edits. Dedicated face-ID tokens gave `+0.001`.
- **Beside-only packing:** Packing Picture 1 beside the canvas on `frame = 0` (`col >= tw`) yielded weak spatial correspondence — removing only **1 of 41** requested objects on our Set R removal probe.

### 3.2 The Breakthrough: Unified In-Context Truthful Grid

To make Krea 2's native local self-attention work *for* photo editing instead of against it, we placed the canvas photo **directly on the output's own `(row, col)` spatial grid on RoPE `frame = 1`** (using `t = 0` modulation), while enforcing **truthful geometry**:

```text
Token sequence:  [ Text + VLM Previews (0,0,0)  |  Noisy Output (0, r, c)  |  Clean Refs (t=0) ]

In-place EDIT (GRID):
  Picture 1 (canvas)  -> frame 1, rows 0..th-1, cols 0..tw-1   (exact spatial alignment!)
  Pictures 2..5       -> frames 2..5, own rows, cols >= tw     (shared 2 * 768^2 budget)

Non-aligned EDIT (SHIFTED: zoom-out / reframe / extend / camera angle):
  Picture 1 (canvas)  -> frame 1, own rows, cols >= tw
  Pictures 2..5       -> frames 2..5, own rows, cols right of Picture 1

New Picture from References (COMPOSE, 1..4 images):
  Pictures 1..4       -> frames 2..5, own rows, cols >= tw     (frame 1 NEVER used!)
```

Two details proved decisive in head-to-head layout tests at **800 training samples** (Set R: 41 removals + 20 general edits):

| Edit Pathway Layout (800 samples) | Set R Untouched PSNR | Notes |
|---|---:|---|
| Frozen-Krea parallel lane + 2nd attention | `12.6–14.0 dB` | Redraws entire scene |
| Beside packing (`col >= tw`) | `17.2 dB` | Weak spatial correspondence |
| Grid **without** truthful routing | `16.2–18.5 dB` | ~30% non-aligned/drifting rows poisoned grid alignment |
| **Truthful Grid + Pasted-Back Targets** | **`26.2 dB`** | **2–3× stronger local attention to Picture 1; climbed to `27–29 dB` & `28–33/41` detector removals** |

Why **"truthful"** mattered so much: when non-aligned edits (zoom-out, reframing, unasked camera shifts) were placed on the aligned `(0..th-1, 0..tw-1)` grid, the model learned to ignore pixel correspondence and redraw the whole scene. Separating non-aligned prompts onto `SHIFTED` positions — and auditing subtly reframed person/product rows onto `SHIFTED` — kept the grid contract crisp.

### 3.3 Core Recipe Findings

- **Changed : unchanged split loss (`0.5 : 0.5`, down to `0.2%` mask area):** Averaging flow-matching MSE separately inside vs outside the edit mask prevents small local edits (e.g., a 2% object removal) from being drowned out by the 98% unchanged background (~49× per-cell emphasis on a 2% edit).
- **Same-photo identity loss:** Adding a differentiable ArcFace-family pull (`w = 0.05`, `t <= 0.65`) toward the source face jumped same-photo face preservation from **`0.625 -> 0.789`** (held-out ViT `0.782`, exceeding teacher `0.758`). It initially suppressed facial expression edits (`13/16 -> 3–5/16`); disabling it specifically on `person_expression` and `person_accessory` recovered **`13/16`** (above teacher `12/16`) while keeping outfit/hair identity locked.
- **Real-photo composition + serving head crops:** Adding real-photo composition rows (`compose_person_real`: 1–4 refs of a person predicting a different real photo of that person) plus target-face likeness loss lifted composition likeness from **`0.225 -> 0.326`**. Turning the likeness term off dropped composition `-0.038`; training an edit-only follow-on stage eroded composition (`-0.053`), and a separate rank-64 composition LoRA regressed (`-0.032`). At inference time, cropping person references to `2.4×` square head crops on the new-picture route added **`+0.095` to `+0.112`** likeness at zero training cost.
- **4-bit NF4 text encoder:** Quantizing Qwen3-VL's LM to 4-bit NF4 during training (keeping its vision tower BF16) was quality-neutral (`28.6 vs 28.9 dB`, `28 vs 28` removals) and freed VRAM to train cleanly at `1.0 MP`.
- **Grouped-by-step sampling (negative result):** Grouping identical noise steps per batch collapsed untouched preservation (`25 -> 14 / 41`), confirming mixed-step sampling is essential.

---

## 4. Capacity vs. Data Exhaustion Proof (The Gradient Meter)

When general-edit accuracy on our 384-item 14-group VLM battery plateaued around `~39–42%` (strict 3-way pass: edit done AND untouched region unchanged AND same person), a natural hypothesis was **LoRA capacity**: 429M rank-128 parameters might be too small compared to full fine-tuning of a 12.8B DiT.

We tested capacity directly on the frozen `36,338`-row pool (`~20,807` distinct before/after pairs, seen ~6× each):

- **Rank 512** (initialized from rank-128 directions + 384 new, 4,000 samples): held-out loss flat (`0.01081` vs `0.01073`), people probe `-0.024`.
- **Full 12.15B all-weights fine-tuning** (Adafactor across all 28 blocks, LR ladder `1e-5` to `1e-3`): **no learning rate lowered training-row error** (`-0.0% / +0.5% / +7.6% / +25.9%`; `1e-3` diverged `3.09×`), and at `1e-5` the total weight delta over 4,000 samples was `1.2%` of the LoRA's norm, moving slower than a random walk.
- **SVD rank utilization:** Across all 224 LoRA layers, **`90%` of the adapter's Frobenius norm lived in just `8.2` effective directions per layer** (`99%` in `26` of `128`).

### 4.1 The Disjoint-Batch Gradient Meter

To distinguish *optimizer/capacity failure* from *data exhaustion*, we built a **gradient meter**: at fixed model weights, compute the mean parameter gradient of two disjoint batches of $m = 64$ samples and take their cosine similarity (and derived noise-to-signal ratio $N/S$). Calibration at half LoRA strength (known learnable regime) read **`cos = 0.209`, `N/S = 64–243`**.

| Data Pool Measured at Plateaued Weights | Disjoint Mean-Grad Cosine ($m=64$) | Noise-to-Signal ($N/S$) | Interpretation |
|---|---:|---:|---|
| Existing trained stream (all weights) | **`0.007 ± 0.004`** | `5,000–12,000` | **Exhausted** |
| Trained composition (`G1`) / multi-pic (`G2`) / removal (`G3`) / person (`G4`) | `-0.034 / 0.009 / 0.004 / -0.029` | `3,300–16,000` | **Every trained group exhausted** |
| Between-group mean gradients | `-0.007 .. +0.046` | — | Re-weighting existing groups cannot help |
| Existing edits — **unchanged region only** | **`0.526`** | `35–58` | Strong signal — **but opposes changed region** |
| Unseen fresh single-image person edit rows (`283`) | **`0.182`** | `256–289` | Clean learnable direction |
| Unseen multi-thing removal rows (`220`) | **`~0.65`** | `~30–35` | Strong learnable direction (lifted group `1.3% -> 21–37%`) |
| **Unseen reverse-swap rows (`155` `rswap`)** | **`0.866`** | **`9–10`** | **Massive learnable direction** |

### 4.2 Keep-vs-Edit Opposition & Failure Anatomy

The gradient meter also exposed why naive long training stalls:
- The mean gradient of **changed pixels** vs **unchanged pixels** opposed at **`cos = -0.147` raw** (`≈ -0.8` noise-corrected), peaking at **`-0.44` in Block 27**.
- On the 384-item battery, **`50%` of all failures were "edit done, but the rest of the photo drifted"** and **`87%` involved background drift**, whereas only `13%` were "edit not done" alone.
- Forensics traced a major source of learned drift to teacher contamination: `57–61%` of raw teacher edit rows carried unasked changes outside the requested edit (~9.6% of all training draws), prompting a 4,200-call collateral-mask audit that rebuilt 3,268 rows.

---

## 5. Multi-Reference Face Swaps & The Keep-ID Breakthrough

### 5.1 Reverse Swaps and Clause-Bounded Routing

Forward teacher face swaps suffer from synthetic smoothness and identity dilution. Building **reverse-swap rows (`rswap`)** inverted the problem: start with a real photograph of Person A (the ground-truth **target**), have a teacher model paint a stranger B into Person A's body to create the **source**, and attach Person A's other real photos as **references**.

- Adding just **155 reverse-swap rows** plus differentiable face-embedding loss delivered our second-largest single gain of the project: swap likeness jumped **`0.404 -> 0.549` (`+0.146`, 95% CI `[+0.128, +0.163]`)**, sealed swap strict pass doubled from **`33.3% -> 60.0%`**, and identity leak fell **`38.3% -> 21.7%`**.
- **Serving-side Clause-Bounded Routing (`0` training cost):** Auditing swap requests revealed that long prompts ending in `"Keep everything else exactly the same: the pose, ..., and the camera angle"` triggered a naive 30-character lookbehind regex on `"camera angle"` and misrouted in-place swaps to `SHIFTED` mode. Replacing it with **clause-bounded routing** (splitting on sentence boundaries and contrast words like `but / except / change to` while recognizing preservation clauses anywhere in the same clause) jumped 20 misrouted swaps from **`0% -> 60%` pass** (`leak 75% -> 20%`) with `0/120` false shifts on the sealed swap set.

### 5.2 Solving the Swap-vs-Keep-ID Trade-Off (Controlled Ablations)

With swaps working, a severe failure mode surfaced on two-person **Keep-ID** prompts (*"Put the jacket / hair from Picture 2 onto the person in Picture 1 — keep Picture 1's face"*): the model over-swapped, copying Picture 2's face onto Picture 1 (`~70–80%` over-swap rate on detailed writer-style prompts).

Over ~20 controlled 2,000-sample ablation runs starting from our reverse-swap baseline, we mapped out every failure mechanism:

| Ablation | What Was Tested | Dev Swaps `sr30` (`toA` / leak) | Dev `keep_id_90` (`keep_toA` / pass) | Outcome & Lesson |
|---|---|---:|---:|---|
| Base reverse-swap stage | Before Keep-ID precision stage | `0.613 / ~10%` | `0.258 / 21.1%` | Strong swaps, weak Keep-ID, occasional collages |
| 50/50 SVD-128 weight blend | Blend w/ served-noise continuation | — | `-0.176` delta | **Dropped:** blending erased Keep-ID |
| Clean swaps + repulsion only | 476 clean swap rows + repulsion (`w=4` gen anchor) | High | Collapsed (`0.13–0.14`) | **Dropped:** swaps without Keep-ID anchor break Keep-ID |
| Keep-ID counterexample anchor | + `10%` Keep-ID anchor (`kid_w=8 -> 24`) | Strong @ 2k | Decayed by 4k | `kid_w=24` + served swap noise `0.5` required; stop at 2k |
| + Swap background anchor | `w=6, p=0.5`, 2k raw | `76.7% / 0%` | `0.254 / 23.3%` | Fixed 3-head collages; Keep-ID still near baseline |
| Cooldown SWA | +1k low-LR cooldown + 5-pt fp32 QR+SVD-128 SWA | `0.688 / 3.3%` | `0.287 / 26.7%` | Better Keep-ID, but re-imported collages |
| Synthetic Keep-ID targets | Synthetic real-target Keep-ID rows (5–10%) | — | Collapsed (`0.096`) | **Dropped:** doubled BG drift + collapsed Keep-ID |
| Uncalibrated grey-face anchor | Whole-image / uncapped grey-donor-face teacher (`w=24`) | — | Collapsed | **Dropped:** loss `133×` normal anchor → `5.2×` grad-clip starvation |
| Clothing+BG GT lock | `swap_cloth_fm_w=0.5`, `sbg=0` | `0.650 / 3.3%` | `0.344 / 33.3%` | First run to move `hair` (`0.158`), softer swap `toA` |
| Small-face upweight + crop-zoom | `2.5×` small-face + `1.15–2.0×` crop-zoom (`p=0.5`) | **`0.696 / 0%`** | Collapsed (`0.150 / 10%`) | **Dropped:** crop-zoom resurrected 3-head collages & broke Keep-ID |
| Replace-face grey anchor | Drop base face anchor, replace w/ grey | `0.683 / 0–3%` | `0.142` / decayed `1k->2k` | **Dropped:** removing base `12 * df_t` loses `1k->2k` floor |
| Larger grey cap (`cap=0.004`) | Additive grey with 4× higher cap | `0.692 / 0%` | `0.207 / 14–17%` | **Dropped:** `cap=0.004` spikes `gn_grey` & breaks Keep-ID |
| Higher grey share (`0.14`, 4 kinds) | Same `0.001` cap, tripled grey fires (`81` vs `28`) | `0.638 / 6.7%` | `0.445` @ 1k → `0.277` @ 2k | Drove grad clipping `66% -> 78.4%` |
| Stationary 4-kind grey (`0.10`) | Same `0.001` cap across all 4 kinds | `0.668 / 0%` | `0.306 / 31.1%` | Runner-up; beaten on every metric by targeting 3 hardest kinds |
| **Krea 2 Omni v1 (Final)** | **Intact `kid_w=24` + additive log-capped (`w=2.0, cap=0.001`, 75-step ramp) hair-excluded face-interior grey anchor on 3 hardest kinds** | **`0.685 / 0%`** *(FAR_BG `-28%`, `0` collages)* | **`0.367 / 40.0%`** *(sealed: `0.4684 / 48.9%`)* | **Final champion — cleared all sealed swap, Keep-ID, and general-edit gates** |

**Why the oracle insight worked:** An inference-time oracle probe showed that simply greying out the donor's face in Picture 2 caused the pre-anchor model itself to jump Keep-ID hair accuracy from `1/10 -> 9/10` (`0.248 -> 0.655`) and detailed outfit transfer from `4/6 -> 6/6` (`0.596 -> 0.943`). Naively distilling that velocity field failed because raw MSE against the greyed-face teacher was `133×` larger than normal anchor gradients, starving AdamW behind the `0.019` gradient clip. Restricting the grey-face teacher strictly to the **hair-excluded face interior**, applying a smooth logarithmic cap $c \log(1 + e / c)$ (`c = 0.001`) on top of the intact base Keep-ID anchor, ramping linearly over 75 steps, and firing only on the 3 hardest overswapping prompt types (`outfit_writer`, `hair`, `pose_outerwear`) kept clipping calm (~66%) and unlocked simultaneous gains across **every** sealed benchmark (Section 1).

![Unified Multi-Reference Conditioning: Keep-ID, Swap, and Compose](assets/multiref_strip.jpg)

---

## 6. Evaluation Methodology, Pitfalls & Retractions

Several measurement bugs nearly derailed decisions during R&D. Documenting them explicitly is as important as documenting the wins:

1. **VLM checker drift (`-7.2 pp`):** Re-running the exact same frozen absolute VLM checker on the exact same 126 saved renders days later shifted the headline score from `65.6% -> 58.4%` (`-7.2 pp`, 95% CI `[-11.6, -2.8]`, only `82%` item agreement). Absolute multi-day VLM checker comparisons are invalid below ~7 points; we replaced cross-day absolute reads with **same-run blind randomized pairwise judging** (both images shown together in randomized left/right order).
2. **Seed & judge variance:** Repeat agreement on our 384-item VLM edit battery is `93.4%` on 3-way success (`94.7%` done, `92.2%` rest unchanged, `98.0%` same person); 2-seed halves swing `±5 pp`, 4-seed reads `±3.6 pp`, and 10–25 item subgroups swing `10–20 pp`. Small 30–90 item dev sets also swung sharply across checkpoints (`0.4452` at 1k → `0.2765` at 2k in one ablation), making **one-shot sealed evaluation with identity-clustered bootstrap CIs** essential.
3. **Metadata stripping in blending tools:** An early SVD blend script dropped the safetensors `__metadata__` header (`area_extra`, `extra_budget`, `nosrc_frame`), silently causing inference nodes to fall back to wrong reference sizes and run `4.5×` slower. Every evaluation now logs the exact SHA-256 and parsed metadata of every loaded adapter.
4. **Hardware P2P / IOMMU fault:** Mid-project diagnostics caught silent direct GPU-to-GPU copy corruption on 12 of 13 card pairs on a multi-GPU PCIe-switch host until `iommu=pt` and driver patches were enforced (`NCCL_P2P_DISABLE=1` in multi-card torchrun).

---

## 7. Serving & Optional LARP Realism Add-On

### 7.1 Standard 8-Step Serving

Krea 2 Omni v1 is trained on `krea/Krea-2-Raw` and runs out of the box on **`krea/Krea-2-Turbo`** in **8 Euler steps (`simple` scheduler, shift `1.15`, CFG `1.0`)** at `1.0 MP` (`1024×1024` equivalent area, sides multiples of 16). Turning the Omni LoRA strength to `0.0` on 0-image text-to-image jobs guarantees bit-identical base Krea 2 outputs (`noref_maxabs = 0.0`).

### 7.2 Optional LARP Realism Add-On

As shown in our step and block dissection (Section 2.1), photographic look is largely orthogonal to Krea 2 Omni v1's late-step identity and fine-detail edits: **`LARP`** acts predominantly in **Steps 1–2 (`t = 1.00, 0.96`) and Blocks 0–13**, whereas face identity and fine edit details resolve in **Steps 5–8 and Blocks 18–27**. Consequently, stacking our photo-trained realism add-on LoRAs **upstream** of `krea2_omni_v1.safetensors` works natively without re-training the edit adapter:

- **`larp_realism.safetensors` (rank 384, `2.55 GiB`, trigger-free):** Trained on 7,483 high-detail captioned real photographs across all 256 DiT linear layers to eliminate airbrushed synthetic textures and stock-photo bokeh.
- **`larp_deslop.safetensors` (rank 32, `204.8 MiB`):** Optional lightweight refinement add-on stacked at `1.0` on top of `larp_realism` (`1.0`) to suppress residual synthetic polish and accidental overlay/watermark artifacts while improving prompt match.

Both files are bundled under `realism_addon/` and documented in [`realism_addon/README.md`](realism_addon/README.md). All public showcase examples in this repository were generated and edited with **Krea 2 Turbo + LARP Realism Add-On + Krea 2 Omni v1** using grounded everyday photography prompts from [promptlibrary.space](https://promptlibrary.space).

---

## 8. Honest Limitations & Future Work

Krea 2 Omni v1 is a practical open-weights unified editor, but our forensics clearly show the main bottlenecks for future work:

1. **Unedited-region drift on complex local edits:** Whole-canvas 8-step redrawing without a copy path plus residual drift in teacher targets keeps the keep-vs-edit trade-off tight. Future training needs fresh, mask-verified, low-drift teacher pairs (plus reverse real-photo pairs for removals/recolors) and higher sampling density in the high-noise band (`t >= 0.84`, where `84%` of background drift originates, currently receiving only `4.9%` of plain $\sigma(\mathcal{N})$ draws).
2. **Long prompts & thin edit categories:** Accuracy drops above ~200 words (frozen 4B Qwen3-VL encoder) and on under-represented categories (`zoom-out`, `multi_removal`, `camera angle`, `placement`, `two-step` edits, and multi-person scenes where each person comes from separate references).
3. **One shared LoRA for edits + composition:** Continued edit training measurably erodes new-picture composition (`-0.053` when trained edit-only). Splitting **route-specific adapters** (in-place edit vs new-picture composition) removes cross-task interference cleanly.
4. **Native high-resolution editing:** v1 was trained at `1.0 MP`; extending sharp editing cleanly to higher resolutions without losing candid photographic look remains an open target.
