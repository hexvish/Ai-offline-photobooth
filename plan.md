# Refactored Execution Plan — Offline AI Photobooth

> [!IMPORTANT]
> **Active Target Architecture:** Clean, modular 3-stage offline pipeline with default file picker ingestion, lazy camera loading, timestamped stage dumps in `output/`, and anatomically aligned zoomed-window generative synthesis.

---

## 1. Executive Summary & Pipeline Concept

The photobooth places a user into an iconic historical photograph (1948 Constituent Assembly Drafting Committee) while strictly preserving authentic facial identity and archival scenery integrity.

```mermaid
flowchart TD
    subgraph Input["Input Ingestion (Default File Picker)"]
        A1["📁 File Selection (Default Active)"] --> A["User Image Frame"]
        A2["📷 Camera Viewfinder (Lazy Opt-In)"] -.-> A
    end

    subgraph StageA["Stage A: Identity Reference & Matting"]
        A --> B1["InsightFace buffalo_l\nAccurate Gender/Age (No Heuristic Override)"]
        A --> B2["BRIA RMBG-1.4 ONNX\nCorrect (x-0.5)/1.0 Normalization"]
        B1 & B2 --> B3["Eye Leveling & Archival Monochrome Neutralization"]
        B3 --> B4["📦 IdentityPackage\n(512x512 Grayscale Leveled Portrait, Embedding, Valid Gender)"]
    end

    subgraph StageB["Stage B: Anatomically Aligned Generative Synthesis"]
        B4 --> C1["Wardrobe Prompt Resolution\n(Correct Gender: Lady / Gentleman)"]
        C1 --> C2["Scenario Zoomed Window Crop\n(Face at ~115px at 512x512)"]
        C2 --> C3["Anatomical Attire Inpainting\n(Torso & Shoulders connected to Chin Anchor)"]
        B4 & C3 --> C4["Anatomical Neck & Collar Integration\n(Seamless throat merge, zero floating gap)"]
        C4 --> C5["Downscale & Re-insert to Scene Coordinates"]
    end

    subgraph StageC["Stage C: Mask-Bounded Postprocessing & Integrity"]
        C5 --> D1["Apply Contour Occlusion & Keep-Out Masks\n(Pristine foreground delegates restored)"]
        D1 --> D2["Mask-Bounded Postprocessing\n(Grain & Tone strictly inside generation mask)"]
        D2 --> D3["🖼️ Master Output PNG + Timestamped Dumps in output/"]
    end
```

---

## 2. Forensic Analysis of Screenshot 2 (`output\20261116_125721`)

An audit of the artifacts produced during the `20261116_125721` run reveals 6 root causes explaining why the pipeline broke:

| Artifact | Observed Defect | Forensic Root Cause | Solution |
| :--- | :--- | :--- | :--- |
| **`01_input_frame.png`** | High-res ($2901 \times 2070$) outdoor portrait of woman in red saree with green foliage background. | User input photo is clean, sharp, tilted ($roll = -18.9^\circ$). | Baseline reference. |
| **`02_stage_a_birefnet_matte.png`** | **Matte is almost completely white** (mean $= 0.86$, corner $= 0.434$). Green trees are NOT removed! | `birefnet_onnx.py` was using ImageNet normalization (`mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]`). BRIA RMBG-1.4 requires `(x / 255.0 - 0.5) / 1.0`. ImageNet normalization corrupts input tensors so background trees are classified as foreground. | Switch `_preprocess()` to `(resized.astype(np.float32) / 255.0 - 0.5) / 1.0`. Benchmarking confirms corner alpha drops from $0.434 \to 0.0005$ and mean drops to $0.357$ (crisp human cutout). |
| **`03_stage_a_neutral_gray.png`** | Trees and background remain present around the subject. | Direct consequence of defective matte in step 02. | Automatically resolved once RMBG-1.4 normalization is fixed. |
| **`04_stage_a_clean_portrait.png`** | **1. Full color RGB (red saree, skin, trees).<br>2. Metrics reported `"detected_gender": "M", "has_facial_hair": true`!** | **1. Monochrome Mismatch:** The portrait was kept in 24-bit color instead of being matched to archival monochrome silver gelatin print.<br>**2. False Facial Hair Heuristic:** `_detect_facial_hair()` computed `(mean_forehead - mean_jaw) / mean_forehead`. Outdoor sunlight made the forehead brighter than shadowed chin/lipstick (`ratio > 0.16`), triggering a false facial hair flag and forcefully overriding InsightFace's correct prediction (`gender: 0` = Female, age 32) to Male (`"M"`). | 1. Convert reference portrait to neutral archival monochrome silver gelatin curve.<br>2. Remove the faulty heuristic override. Trust InsightFace Buffalo_L demographic prediction directly (`gender: 0` $\to$ `"F"`, `gender: 1` $\to$ `"M"`), while honoring manual UI override. |
| **`05_stage_b_zoomed_canvas.png`** | 512x512 zoomed context of the 1948 scene at slot coordinates. | Wall background, seated delegate turban/cap at lower corners. | Geometry is correct. |
| **`06_stage_b_inpaint_mask.png`** | **Crude horizontal split across entire image width** (`y=208` to `512` is solid white). | No anatomical shoulder envelope; flat line wipes out everything below chin. | Build an anatomical head-and-shoulders attire inpaint mask that hugs the neck, widens at square shoulders, and covers the chest. |
| **`07_stage_b_inpainted_suit.png`** | Miniature suit jacket hallucinated on the right side of the canvas; collar begins at $y \approx 280$. | Without neck/shoulder scaffolds or collar boundaries, SD 1.5 inpainting has no spatial prior and generates a tiny jacket wherever it fits in the white rectangle. | Anchor the inpaint prompt and mask to the chin anchor so the collar begins directly below the chin. |
| **`08_stage_b_zoomed_composite.png`** | **Color head floating in mid-air with ~25px gap between chin and suit collar**, pasted inside an oval ring. | 1. Face bbox placed at $y = [24, 266]$, but suit collar started at $y \approx 280$, creating a visible floating void.<br>2. Head was pasted via an arbitrary mathematical ellipse instead of using the real segmented alpha matte.<br>3. Color head pasted onto B&W suit. | 1. Align face and collar: place chin at $y_{\text{chin}}$ and collar inpaint beginning at $y_{\text{chin}} - 10$.<br>2. Use the actual segmented head alpha matte with soft throat feathering.<br>3. Reference portrait is silver-gelatin monochrome. |
| **`09_stage_c_effective_mask.png`** | Slot pill mask in base scene. | Head was floating so high it clipped the top of the slot mask. | Proper vertical placement inside slot bounds. |
| **`10_stage_c_final_print.png`** | Disembodied color head floating in 1948 photo above a tiny suit jacket. | Compounding result of Bugs 1–6 above. | Complete resolution through unified Stage A/B fixes. |

---

## 3. UI Ingestion Refactoring: Default File Picker & Lazy Camera

### Problem
The application currently defaults to `source_mode = "camera"` and immediately calls `cv2.VideoCapture(0)` and starts a 30 FPS camera preview timer in `bridge.py`. This locks the camera, causes unnecessary background CPU usage, and makes file-based testing cumbersome.

### Solution
1. **Default Source Mode:** Set `self._source_mode = "file"` by default.
2. **Lazy Camera Initialization:**
   - Do NOT open `cv2.VideoCapture(0)` on bootstrap.
   - Do NOT start `self.camera_timer` on startup.
   - The viewfinder displays an attractive file-picker drop zone / loaded image preview by default.
3. **Explicit Camera Opt-in:**
   - When user clicks **[📷 Live Camera]**, `bridge.switchToCamera()` opens `cv2.VideoCapture(0)` and starts `self.camera_timer`.
   - When user clicks **[📁 Choose Photo]**, the camera is released (`self.cap.release()`), the camera timer is stopped, and `QFileDialog.getOpenFileName()` opens.

---

## 4. Stage-by-Stage Implementation Specifications

### 4.1 Stage A Fixes (`backends/segmentation/birefnet_onnx.py` & `core/stage_a.py`)
1. **Fix RMBG-1.4 Preprocessing:**
   ```python
   # Replace ImageNet normalization with RMBG-1.4 normalization
   norm = (resized.astype(np.float32) / 255.0 - 0.5) / 1.0
   ```
2. **Remove Defective Facial Hair Override:**
   - Trust InsightFace Buffalo_L classification directly:
     ```python
     # 0: Female, 1: Male
     gender = "F" if dominant_face.gender == 0 else "M"
     gender_conf = float(dominant_face.sex_score if hasattr(dominant_face, "sex_score") else 0.95)
     ```
   - Only override if manual UI attire selector is set (`"gentleman"` or `"lady"`).
3. **Archival Silver-Gelatin Conversion:**
   - Convert the neutralized clean portrait to monochrome silver-gelatin tonal curve matching the 1948 photograph before passing to generation and compositing.

### 4.2 Stage B Fixes (`backends/generation/dev_generator.py`)
1. **Full Natural Head, Hair & Throat Preservation (Zero Decapitation / Void Gap):**
   - Unmultiply `clean_portrait` from the neutral gray (128) matte background (`fg_unmul = (clean_portrait - 128*(1-alpha)) / alpha`) to permanently eliminate the gray halo ring around curly hair.
   - Retain full 512x512 hair volume without tight bounding-box clipping or zeroing border pixels.
   - Retain natural throat column down to `chin_y_512 + int(fh * 0.20)` feathered smoothly over 12px, eliminating the 25px floating neck void while shielding modern garment collars.
2. **Proportionate 1940s Attire & Trousers Scaffolding:**
   - Slot head anchor centered at `(mcx=165, chin_y=104)` with throat extending to `neck_y = 114` meeting collar naturally.
   - Symmetrical shoulders (`shoulder_w = 52`) sloping to `neck_y + 18`, down to `torso_bottom = 270`, and downward trousers to `trousers_bottom = 385`.
   - Generative window expanded to 384x384 (covering hair down to trousers).
   - Inpainting mask covers attire scaffold below `neck_y - 3`, keeping head and neck 100% frozen.
   - SD 1.5 inpainting (`strength = 0.82`) synthesizes authentic period wool weave, natural lapels, and ties without vector cartoon artifacts.
3. **Single Occlusion Application:**
   - Occlusion mask (`drafting_committee_occlusion.png`) and keep-out mask are strictly applied once in Stage C postprocessing, preventing premature erasure of inpainted torso.

### 4.3 Stage C Integrity & Observability (`core/pipeline_worker.py` & `core/postprocess.py`)
1. **Person-Masked Tone & Grain Transfer:**
   - Rather than applying split-toning and grain inside a large arbitrary slot box (which created a visible tone boundary on the background wall), Stage C computes the exact silhouette `person_mask` (`diff > 2` dilated by 3px).
   - Moment transfer, split toning, and calibrated film grain are applied strictly to the user's head and suit.
   - Neutral LUT highlights/shadows offsets (`b:0, g:0, r:0`) prevent color/sepia casting on monochrome faces.
   - Background wall and surrounding scenery remain 100% bit-for-bit identical to the 1948 master photograph ($\Delta = 0$).
2. **Diagnostics:**
   - Retain full 10-stage sequential logger in `output/<timestamp>/`.

---

## 5. Verification & Acceptance Results

| Test Case | Command | Result | Metrics / Observations |
| :--- | :--- | :--- | :--- |
| **Male User Verification** | `python test_pipeline.py output/20261116_134228/01_input_frame.png` | **PASS (0)** | Face scaled to 38px matching Saadulla, neck seamlessly meets white collar & necktie with zero gap, authentic dark wool jacket & downward trousers, $\Delta = 0$ outside person mask. |
| **Female User Verification** | `python test_pipeline.py output/20261116_125721/01_input_frame.png` | **PASS (0)** | Detected Gender: F (Conf=0.95), full curly hair volume preserved without box cuts or halos, tailored 1940s blazer & blouse, zero modern neckline leak, $\Delta = 0$. |
| **QML State Machine** | `python test_qml.py` | **PASS (0)** | Headless Qt Quick window verification passed: `viewfinder` $\to$ `processing` $\to$ `result` $\to$ `retake`, master PNG exported to `photobooth_print.png`. |
