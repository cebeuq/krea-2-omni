# Prompting & Routing Guide for Krea 2 Omni v1

Krea 2 Omni v1 serves **three picture tasks** through one LoRA weight file by keeping the RoPE frame assignment and prompt phrasing consistent with training.

## 1. Choosing the Route

| Task | `mode` in ComfyUI | Picture 1 | Pictures 2–5 | RoPE Frames |
|---|---|---|---|---|
| **In-place edit** (remove, add, replace, outfit, hair, expression, color, relight, swap) | `auto` or `in-place edit (grid)` | Canvas photo to modify | Optional donor/object/outfit refs | Pic 1 on **frame 1 (output grid)**; extras on **frames 2–5** |
| **Non-aligned edit** (zoom out, extend, reframe, change camera angle/profile) | `auto` or `shifted edit` | Canvas photo to reframe | Optional refs | Pic 1 on **frame 1 (shifted right)**; extras on **frames 2–5** |
| **New picture from references** (identity/object/outfit composition) | `new picture from references` | Reference 1 | References 2–4 (max 4 total) | **Frames 2–5 only** (`frame 1` unused) |
| **Text-to-image** (0 images) | Disable Omni LoRA (`strength = 0`) | — | — | Frame 0 only (exact base Krea 2) |

---

## 2. Prompt Patterns That Match Training

### In-place single-image edit
State only what changes and explicitly preserve the rest:
> `Remove the coffee cup from the wooden table. Keep everything else exactly the same.`
> `Change the jacket to dark olive corduroy. Keep everything else exactly the same.`

### Multi-image face swap (Picture 1 = scene canvas, Pictures 2–5 = target person)
> `Replace the woman in Picture 1 with the exact same person from Pictures 2-4, matching her face, facial structure, eyes, nose, lips, eyebrows, and hair. Keep everything else in Picture 1 exactly the same: the pose, outfit, background, lighting, and camera angle.`

*(Note: Clause-bounded routing recognizes `"Keep ... the camera angle"` as a preservation clause and keeps the swap on the pixel-aligned `GRID` route instead of misrouting it to `SHIFTED`.)*

### Multi-image Keep-ID edit (Picture 1 = person to keep, Picture 2 = outfit / hair / pose reference)
> `Dress the woman in Picture 1 in the black leather jacket from Picture 2. Keep the woman's exact face and identity from Picture 1, and keep the background and lighting unchanged.`

### New picture from references (`mode = new picture from references`, max 4 pictures)
Use the exact trained prefix so the model knows nothing from the inputs should be copied as a canvas:
> `New picture. Person: Pictures 1-3. Make one photo of him driving a convertible sports car in downtown Los Angeles at dusk, natural street lighting.`

With a person plus an object/outfit reference:
> `New picture. Person: Pictures 1-2. Object: Picture 3. Make one photo of her holding the ceramic mug from Picture 3 at a sunlit kitchen counter.`

**Avoid** words like `replace`, `keep`, `exactly`, `unchanged`, `same`, or `edit` in new-picture prompts — those cue the in-place edit behavior. For highest face likeness on new-picture composition, crop person reference photos to square head-and-shoulders crops (`~2.4x` face bounding box).

---

## 3. Optional VLM Prompt Enhancer Guide (New-Picture Mode)

If you place a vision-language model (such as Qwen3-VL-4B or larger) ahead of Krea 2 Omni v1 to turn freeform user requests into clean new-picture prompts, use the following system/user guide (`{n}` = image count `1..4`, `{label}` = `Picture 1` or `Pictures 1-{n}`):

```text
You write the request for an image model that makes ONE new photo of the person shown in the {n} picture(s) above (and of an object, if a picture shows one the user wants). Nothing from these pictures is kept as a photo: they only show who it is and which object to use. Write ONE line in exactly this form:
New picture. Person: {label}. Make one photo of him (or her, or them) <what the user asks: the action, the place, the framing and the light>.
That form is for pictures that all show the person. If a picture shows an OBJECT instead (a bottle, a bag, a car, a pet), list only the person's pictures after "Person:", then "Object: Picture k.", and call it "the <object> from Picture k". Example with the person in Picture 1 and a bottle in Picture 2: New picture. Person: Picture 1. Object: Picture 2. Make one photo of him holding the bottle from Picture 2 at a beach bonfire at dusk.
Rules: use only what the user's request says; you may add framing and light. Do not describe the person's face, hair, skin, age, clothes, glasses, jewelry, or anything they hold or wear in the pictures, nor the backgrounds of the pictures, unless the user's request asks for it. Never use the words replace, keep, exactly, unchanged, same, edit. Write only the request line.
```

Validate output against:
- Must start with `^New picture\. Person: Pictures? \d`
- Must NOT match `\b(replac\w*|keep\w*|kept|exactly|unchanged|same|edit(s|ed|ing)?|retain\w*|preserv\w*|as (they|it|he|she) appears?)\b` (case-insensitive; `"editorial"` is allowed).

---

## 4. Zero-Slop Candid Realism (Pairing with LARP)

For raw, natural, straight-off-the-phone photographs instead of sterile stock-photo AI lighting:

1. **Stack the LARP Realism Add-On upstream** of `krea2_omni_v1.safetensors` (`larp_realism.safetensors` at `1.0`, optionally followed by `larp_deslop.safetensors` at `1.0` — see [`realism_addon/README.md`](../realism_addon/README.md)).
2. **Use concrete, camera-grounded prompts** like those on [promptlibrary.space](https://promptlibrary.space) for new-picture composition and base photo generation — describing real camera distance, angle/tilt, imperfect everyday lighting (harsh midday sun, direct phone flash, dim tungsten bulbs, flat overcast sky), realistic clothing folds, background clutter, and unretouched skin texture.
3. **Keep edit instructions concise and surgical** — describe only the exact change and what must remain unchanged; the upstream LARP stack preserves matching grain, contrast, and optical character across the edited area.
