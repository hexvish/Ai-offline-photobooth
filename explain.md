# AI Photobooth: Complete Architecture, Pipeline & Technical Reference (A to Z)

## 1. Project Overview & Vision

**AI Photobooth** is an offline, hardware-adaptive artificial intelligence interactive photobooth built with **Python 3.11, PySide6 (Qt Quick / QML), Diffusers, and ONNX Runtime**. 

The photobooth enables users to stand before a live webcam, take a photo, and be seamlessly transported back in time as a standing delegate in the iconic **1948 Indian Constituent Assembly Drafting Committee archival photograph**, positioned directly behind seated historical leaders including **Dr. B.R. Ambedkar, K.M. Munshi, and N. Madhava Rau**.

### Core Engineering Requirements
* **100% Air-Gapped / Offline Execution:** Zero cloud dependencies, zero external API calls (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`). All neural networks and models run strictly locally.
* **Tight Hardware Budget:** Optimized to run within an **NVIDIA GeForce RTX 3050 Laptop GPU** (4 GB VRAM ceiling, strict operating ceiling $\le 3.2$ GB).
* **Photographic Integrity (Way A):** Preserves the user's authentic facial identity, curly hair volume, facial hair, and expression, rejecting artificial "face morphing" in favor of unified generative synthesis.
* **Historical Accuracy:** Synthesizes period-accurate 1940s Indian gentleman/lady attire (tailored charcoal wool jacket, straight silk necktie, pressed collar, downward wool trousers) with 1948 silver-gelatin print film grain.

---

## 2. System Architecture Diagram

```
+-----------------------------------------------------------------------------------+
|                               USER INTERFACE (PySide6 / QML)                      |
|  [ViewFinder.qml] Live 30 FPS Preview | Attire Selector | Countdown Flash Trigger  |
|  [ResultView.qml] Hi-Res Print Display | Download / Print / Reset Controls        |
+-----------------------------------------------------------------------------------+
                                        | (Signals / Slots)
                                        v
+-----------------------------------------------------------------------------------+
|                            CORE BRIDGE & WORKER (QThread)                         |
|  Bridge (core/bridge.py) <---> PipelineWorker (core/pipeline_worker.py)          |
+-----------------------------------------------------------------------------------+
       |                                |                                   |
       v                                v                                   v
+-------------------+       +-----------------------+       +-----------------------+
|   STAGE 2: SEG    |       |   STAGE 3: CLASSIFY   |       |   STAGE 4: SCENARIO   |
|   BiRefNet ONNX   |       | InsightFace buffalo_l |       |     PromptEngine      |
| Human Foreground  |       | 5-Pt Landmarks & Age  |       | Spatial IoU Matching  |
| Alpha Extraction  |       | Facial Hair Heuristic |       | Demographic Payload   |
+-------------------+       +-----------------------+       +-----------------------+
       |                                |                                   |
       +--------------------------------+-----------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
|               STAGE 5 & 6: GEOMETRIC SCAFFOLD & GENERATIVE DIFFUSION              |
|  [DevGenerator (backends/generation/dev_generator.py)]                            |
|                                                                                   |
|  1. Anatomical Head Scaling (38px face width, generous hair padding)              |
|  2. Symmetrical Scaffold: Square shoulders (y=chin+24, x=165±52), straight tie,  |
|     white V-collar, and downward trousers extending between chairs (y=390).       |
|  3. Pass 1: Period Suit & Trousers Inpainting (strength=0.82, SD 1.5 FP16)        |
|  4. Pass 2: Perimeter Ring Latent Harmonization (strength=0.42, 10 steps)          |
|     - Inner face (eyes, nose, mouth) 100% frozen (likeness preserved).           |
|     - Seam ring (jawline, throat, hair edge) diffused into silver-gelatin print.  |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
+-----------------------------------------------------------------------------------+
|                      STAGE 7: POSTPROCESSING & HISTORICAL GRADING                 |
|  [core/postprocess.py]                                                            |
|  - Pristine Delegate Masking: 100% bit-for-bit historical leader preservation.     |
|  - Silver-Gelatin Tone Mapping: Shadow floor ~55, highlight ceiling ~170.         |
|  - Micro Film Grain Synthesis: Silver halide Gaussian noise injection.            |
+-----------------------------------------------------------------------------------+
                                        |
                                        v
                            [photobooth_print.jpg]
```

---

## 3. Directory Structure & Key Files

```
c:\dev\AIphotobooth\
│
├── assets/
│   └── scenarios/
│       └── drafting_committee.jpg     # Pristine 1948 historical base image (800x553)
│
├── backends/
│   ├── classification/
│   │   └── insightface_classifier.py  # Face analysis, age/gender, facial hair detector
│   ├── generation/
│   │   ├── dev_generator.py           # 2-Pass SD 1.5 inpainting & latent harmonization
│   │   └── prod_generator.py          # SDXL fallback/production pipeline
│   └── segmentation/
│       └── birefnet_onnx.py           # BiRefNet ONNX Runtime segmentation wrapper
│
├── config/
│   ├── app_config.yaml                # Global settings, VRAM ceiling, hardware, models
│   └── scenarios/
│       └── drafting_committee.yaml    # Slot geometry, historical prompts, negative bans
│
├── core/
│   ├── bridge.py                      # Thread-safe Qt QObject connecting QML to Python
│   ├── interfaces.py                  # Abstract base classes (BaseSegmentor, BaseGenerator)
│   ├── pipeline_worker.py             # Background QThread executing Stages 2-7
│   ├── postprocess.py                 # Tone matching, film grain, historical protection
│   └── prompt_engine.py               # Slot spatial IoU matching & token-safe prompts
│
├── models/                            # Offline local model weights
│   ├── detection/models/buffalo_l/    # InsightFace ONNX models (det_10g, 2d106, genderage)
│   ├── dev_generators/sd15_inpaint/   # RunwayML SD 1.5 Inpainting (FP16 safetensors)
│   └── segmentation/birefnet.onnx     # BiRefNet high-resolution human matting (ONNX)
│
├── ui/
│   ├── Main.qml                       # Master QML container with state transitions
│   ├── ViewFinder.qml                 # 30 FPS camera preview, countdown, attire toggle
│   └── ResultView.qml                 # High-resolution print view, reset & print controls
│
├── main.py                            # Application entry point, QGuiApplication, camera init
├── requirements.txt                   # Frozen dependency list
└── test_pipeline.py                   # Automated end-to-end regression validation script
```

---

## 4. Deep-Dive: Stage-by-Stage Working Method

### Stage 1: Live Capture & Preprocessing
* **File:** [`core/bridge.py`](file:///c:/dev/AIphotobooth/core/bridge.py), [`ui/ViewFinder.qml`](file:///c:/dev/AIphotobooth/ui/ViewFinder.qml)
* **Mechanics:**
  - OpenCV `VideoCapture(0)` polls frames at 30 FPS via a `QTimer(33ms)`.
  - Frames are horizontally mirrored (`cv2.flip(frame, 1)`) so the webcam behaves like a natural mirror.
  - If no webcam is attached, a procedural test gradient with dynamic timestamps is synthesized.
  - The QML UI exposes an **Attire Selector pill** `[ 👔 Gentleman | ✨ Auto Detect | 👗 Lady ]` allowing manual demographic override or autonomous neural classification.
  - Triggering **Capture** initiates a 3-second animated countdown followed by a visual flash animation and locks the full-resolution frame for processing.

---

### Stage 2: Salient Foreground Segmentation
* **File:** [`backends/segmentation/birefnet_onnx.py`](file:///c:/dev/AIphotobooth/backends/segmentation/birefnet_onnx.py)
* **Model:** **BiRefNet (Bilateral Reference Network)** exported to ONNX (`birefnet.onnx`, 400 MB).
* **Mechanics:**
  - Operates on standard CPU / CUDA providers via ONNX Runtime without loading PyTorch to keep VRAM clean.
  - Input: Normalized image resized to $1024 \times 1024$.
  - Output: A continuous floating-point alpha matte $\alpha \in [0.0, 1.0]$.
  - Generates a 4-channel BGRA cutout (`user_cutout`) and single-channel alpha mask (`alpha_mask`), cleanly isolating the user from room clutter, chairs, and window blinds.

---

### Stage 3: Demographics & Facial Landmarking
* **File:** [`backends/classification/insightface_classifier.py`](file:///c:/dev/AIphotobooth/backends/classification/insightface_classifier.py)
* **Model:** **InsightFace `buffalo_l`** (`det_10g.onnx`, `genderage.onnx`, `2d106det.onnx`).
* **Mechanics:**
  - Offline detector (`ctx_id=0`, `det_size=(640, 640)`).
  - Extracts face bounding box (`[fx, fy, fw, fh]`), 5 key facial landmarks (eyes, nose, mouth corners), and raw demographic vectors.
  - **Facial Hair Heuristic (`_detect_facial_hair`):**
    In dark-room webcam environments, long or voluminous curly hair can cause `genderage.onnx` to mispredict male subjects as female. The system calculates the contrast ratio between the forehead and lower jaw/chin zone. If a dense mustache or beard signature is detected, gender is strictly enforced as `"M"`.

---

### Stage 4: Scenario Matching & Token-Safe Prompting
* **File:** [`core/prompt_engine.py`](file:///c:/dev/AIphotobooth/core/prompt_engine.py), [`config/scenarios/drafting_committee.yaml`](file:///c:/dev/AIphotobooth/config/scenarios/drafting_committee.yaml)
* **Mechanics:**
  - Evaluates all available slots in the historical photo. The primary user slot is `slot_1` (`adult_male`, $x=120, y=45, w=95, h=345$) standing in the open space behind seated delegates.
  - **Single Primary Face Guard:** When multiple background faces or reflections are present, faces are sorted by area descending, and only the dominant user face is mapped.
  - **CLIP 77-Token Budgeting:** CLIP's text encoder truncates any tokens beyond sequence length 77. The prompt is architected to place critical posture and attire tokens at index 0:
    ```yaml
    prompt_positive: >
      front-facing portrait, upright posture, symmetrical square shoulders, straight centered silk necktie,
      tailored 1940s dark charcoal wool suit jacket, dark wool trousers, archival silver gelatin photograph
    prompt_negative: >
      turned sideways, side view, profile, 3/4 view, three-quarter view, angled torso, 
      tilted shoulders, twisted body, turned away, asymmetric shoulders,
      feminine blouse, dress, cardigan, circle, emblem, medal, badge, logo, crest, text, watermark,
      tuxedo, bowtie, extra people, modern clothes, t-shirt, casual, colorful, digital, cartoon, blurry
    ```

---

### Stage 5: Anatomical Head Extraction & Scaffolding
* **File:** [`backends/generation/dev_generator.py`](file:///c:/dev/AIphotobooth/backends/generation/dev_generator.py)
* **Target Historical Scale:**
  - Standing delegates in the 1948 photo have a face width of **$36 - 39$ px**.
  - Target face width: $target\_face\_w = 38$ px.
  - Chin alignment: $chin\_y = 96$ px.
  - Slot center: $target\_fcx = 165$ px.
* **Preserving 100% Curly Hair Volume:**
  - Rather than a tight crop, padding is generously expanded:
    $$\text{pad\_top} = 0.75 \times fh, \quad \text{pad\_sides} = 0.60 \times fw, \quad \text{pad\_bottom} = 0.15 \times fh$$
  - A safety boundary ellipse ($0.95$ radius expansion) ensures natural curls and afro volume are never clipped.
* **Symmetrical 1940s Anatomical Scaffold:**
  - The historical base image has a bright pillar on the left and a dark recessed door on the right, which causes standard diffusion to tilt the body. To prevent this, a symmetrical anatomical scaffold is drawn onto the diffusion guidance canvas:
    1. **Jacket Polygon:** Square horizontal shoulders dropping only 18 px from neck to shoulder tip:
       $$[mcx - 15, chin\_y + 6] \to [mcx + 15, chin\_y + 6] \to [mcx + 52, chin\_y + 24] \to [mcx + 34, 275] \to \dots$$
    2. **White Shirt Collar:** Pressed V-neck at $(mcx \pm 11, chin\_y + 6) \to (mcx, chin\_y + 48)$.
    3. **Centered Silk Tie:** Symmetrical polygon down $x = mcx$ from $chin\_y + 14$ to $chin\_y + 90$.
    4. **Downward Wool Trousers:** Symmetrical legs continuing from torso bottom ($y=275$) down to $y = 390$, filling the gap between the chairs of Dr. Ambedkar and K.M. Munshi.

---

### Stage 6: Two-Pass Generative Synthesis (Strategy 1)
* **File:** [`backends/generation/dev_generator.py`](file:///c:/dev/AIphotobooth/backends/generation/dev_generator.py)
* **Model:** **Stable Diffusion 1.5 Inpainting** (`runwayml/stable-diffusion-inpainting`).
* **VRAM Management:**
  - Loaded in `torch.float16` with `variant="fp16"`.
  - `pipe.enable_model_cpu_offload()` swaps UNet, VAE, and text encoder between GPU and RAM dynamically.
  - `pipe.enable_attention_slicing()` processes cross-attention in slices, keeping peak VRAM below **2.4 GB**.
* **Context Crop:**
  - A square $384 \times 384$ crop centered at $(x=165, y=218)$ is extracted, containing the user from hair ($y \approx 35$) down to trousers ($y \approx 390$).
  - Resized to $512 \times 512$ for SD 1.5 inference.

#### Pass 1: Period Attire & Trousers Inpainting
- **Mask:** Covers the suit, tie, lapels, and trousers down to $y=390$. Feathers across the throat; freezes the face.
- **Inference:** `strength = 0.82`, 20 inference steps, guidance scale $7.5$.
- **Result:** Synthesizes period-accurate wool fabric weave, lapel folds, centered tie knots, and downward trousers matching historical lighting.

#### Pass 2: Perimeter Ring Latent Harmonization
- **The Problem with 2D Pasting:** Slapping a sharp webcam cutout on top of a diffusion output leaves hard scissors/sticker seams around the jaw, beard, and collar.
- **The Solution:** A soft **Perimeter Ring Mask** is generated:
  - **Outer Ellipse:** $75\%$ head width / height.
  - **Inner Ellipse:** $40\%$ head width / $45\%$ head height.
  - $\text{Ring Mask} = \text{cv2.subtract}(\text{Outer}, \text{Inner}) \ast \text{GaussianBlur}(15, 15)$.
- **Inference:** `strength = 0.42`, 12 steps.
- **Outcome:**
  - **Inner Face (Eyes, nose, mouth, center beard):** Remains **100% frozen**, guaranteeing authentic user identity.
  - **Boundary Ring (Jawline, throat, collar junction, hair edge):** Diffused and re-exposed directly into the 1948 photographic silver-gelatin emulsion. All sticker edges dissolve completely.

---

### Stage 7: Archival Postprocessing & Film Emulsion Grading
* **File:** [`core/postprocess.py`](file:///c:/dev/AIphotobooth/core/postprocess.py)
* **Historical Delegate Protection:**
  - All original delegates (Dr. Ambedkar, Munshi, Saadulla, Alladi Krishnaswamy Iyer) are protected by a smooth soft-feathered mask. Not a single pixel outside the standing slot ($x=105..225$) is modified.
* **Tonal Distribution Calibration:**
  - Measured against standing delegate Muhammad Saadulla in the archival print:
    - Shadow floor: $\approx 55$
    - Midtones: $\approx 125$
    - Highlight ceiling: $\le 170$ (prevents digital blown-out whites).
* **Silver Halide Film Grain Injection:**
  - Synthesizes Gaussian micro-grain ($\sigma \approx 2.5$) across the generated figure, matching the chemical grain texture of 1940s film development.
* **Vignetting & Contrast:**
  - Applies subtle vintage lens falloff and contrast curve matching historical silver-gelatin contact prints.

---

### Stage 8: Result Presentation & Print Export
* **File:** [`ui/ResultView.qml`](file:///c:/dev/AIphotobooth/ui/ResultView.qml), [`core/bridge.py`](file:///c:/dev/AIphotobooth/core/bridge.py)
* **Mechanics:**
  - Emits `finished(final_composite)` signal across Qt event loop.
  - Saves high-resolution print file as `photobooth_print.jpg`.
  - Transitions UI from ViewFinder to ResultView with a smooth animated opacity fade.
  - Provides instant **[ Retake ]** and **[ Print / Save ]** actions.

---

## 5. Model Inventory & Offline Storage

All models are stored locally inside the project directory:

| Component | Architecture | Weights Format | Local File Path | Size |
| :--- | :--- | :--- | :--- | :--- |
| **Foreground Segmentation** | BiRefNet (General Salient Matting) | ONNX Runtime | `models/segmentation/birefnet.onnx` | $\approx 400$ MB |
| **Face Detection** | InsightFace SCRFD (`det_10g`) | ONNX Runtime | `models/detection/models/buffalo_l/det_10g.onnx` | $\approx 16$ MB |
| **Landmarks & Alignment** | InsightFace 2D-106 | ONNX Runtime | `models/detection/models/buffalo_l/2d106det.onnx` | $\approx 4$ MB |
| **Gender & Age** | InsightFace GenderAge | ONNX Runtime | `models/detection/models/buffalo_l/genderage.onnx` | $\approx 3$ MB |
| **Attire & Scene Inpainting** | Stable Diffusion 1.5 Inpainting | FP16 Safetensors | `models/dev_generators/sd15_inpaint/` | $\approx 2.1$ GB |

---

## 6. Hardware Budget & VRAM Profile

The application is engineered to guarantee stability on 4 GB laptop GPUs (NVIDIA RTX 3050):

```
+--------------------------------------------------------------+
| VRAM Allocation Breakdown (RTX 3050 Laptop - 4096 MB Total)  |
+--------------------------------------------------------------+
|  [0.0 GB - 0.4 GB]  Windows OS & Desktop Window Manager      |
|  [0.4 GB - 0.6 GB]  PySide6 / QML GUI Runtime                |
|  [0.6 GB - 0.9 GB]  InsightFace & BiRefNet ONNX (CPU / CUDA) |
|  [0.9 GB - 2.8 GB]  SD 1.5 Inpainting (FP16 + CPU Offload)   |
|  [2.8 GB - 3.2 GB]  Attention Slicing Activation Buffers     |
+--------------------------------------------------------------+
|  PEAK OPERATING VRAM: ~2.8 GB  |  HEADROOM REMAINING: ~1.2 GB |
+--------------------------------------------------------------+
```

---

## 7. How to Run & Verify

### 1. Launch the Live Application
```powershell
.venv\Scripts\python.exe main.py
```
* **Step 1:** Position yourself in front of the webcam.
* **Step 2:** Select your preferred attire (`[ 👔 Gentleman ]` or `[ 👗 Lady ]` or leave on `[ ✨ Auto Detect ]`).
* **Step 3:** Click **Capture**. Watch the progress bar advance through segmentation, landmarking, inpainting, and perimeter harmonization.
* **Step 4:** View the finished archival portrait in the Result view and inspect `photobooth_print.jpg`.

### 2. Run Automated Regression Test Suite
To verify the entire pipeline (segmentation, classification, prompt engine, 2-pass diffusion, and postprocessing) end-to-end without launching the UI:
```powershell
.venv\Scripts\python.exe test_pipeline.py
```
Expected output:
```
Testing interfaces and backends...
[BiRefNetSegmentor] Initializing ONNX session with providers: ['CPUExecutionProvider']
  -> Segmentor OK (RGBA shape: (480, 640, 4) Alpha shape: (480, 640) )
[InsightFaceClassifier] Loading FaceAnalysis(name='buffalo_l', root='models/detection')
  -> Classifier OK (Faces detected: 1 )
[DevGenerator] Loading local SD 1.5 inpainting pipeline from models/dev_generators/sd15_inpaint...
[DevGenerator] SD 1.5 pipeline loaded and VRAM offload configured successfully.
  -> DevGenerator OK (Output shape: (553, 800, 3) )
  -> Postprocess OK (Final shape: (553, 800, 3) )
✅ All pipeline components integrated and verified successfully!
```

