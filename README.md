# Offline AI Photobooth

An offline, hardware-adaptive desktop AI photobooth built with **Python 3.11, PySide6 (Qt Quick / QML), Diffusers, and ONNX Runtime**. It seamlessly integrates a user portrait into the iconic **1948 Indian Constituent Assembly Drafting Committee** archival photograph while preserving authentic facial identity, full hair volume, and bit-for-bit historical delegate integrity.

---

## Key Features

- **100% Air-Gapped / Offline Execution:** Enforces `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` with all model weights stored locally under `./models/`.
- **4 GB VRAM Budget (`dev` profile):** Runs Stable Diffusion 1.5 Inpainting (`fp16`) with `enable_model_cpu_offload()` and `enable_attention_slicing()`, keeping peak VRAM under **3.2 GB** on an NVIDIA RTX 3050 Laptop GPU.
- **Default File Picker & Lazy Camera Loading:** Launches in file-picker mode by default without locking the webcam; the live camera (`cv2.VideoCapture(0)`) initializes only when explicitly toggled.
- **3-Stage Modular Pipeline:**
  - **Stage A — Identity Reference & Matting (`core/stage_a.py`):** InsightFace `buffalo_l` face detection, 5-point landmark eye leveling, demographic classification, and BRIA **RMBG-1.4** (`birefnet_onnx.py`) foreground matting onto neutral gray.
  - **Stage B — Anatomically Aligned Synthesis (`backends/generation/dev_generator.py`):** Unmultiplies foreground alpha to eliminate edge halos, preserves natural throat-to-collar continuity, and inpaints period-accurate 1940s attire & trousers via SD 1.5 inpainting.
  - **Stage C — Mask-Bounded Postprocessing (`core/postprocess.py`):** Applies occlusion/keep-out masks so seated historical delegates remain in front, transfers archival silver-gelatin tone and micro film grain strictly inside the generated person mask ($\Delta = 0$ outside mask), and logs all 10 stage artifacts under `output/<timestamp>/`.

---

## Project Structure

```text
AIphotobooth/
├── assets/
│   └── scenarios/
│       ├── drafting_committee.jpg            # 1948 archival base photograph
│       ├── drafting_committee_occlusion.png  # Foreground delegate occlusion mask
│       └── drafting_committee_keepout.png    # Keep-out protection mask
├── backends/
│   ├── classification/insightface_classifier.py
│   ├── generation/
│   │   ├── dev_generator.py                  # SD 1.5 FP16 + CPU offload (<4 GB VRAM)
│   │   └── prod_generator.py                 # SDXL / high-VRAM backend stub
│   └── segmentation/birefnet_onnx.py         # BRIA RMBG-1.4 ONNX wrapper
├── config/
│   ├── app_config.yaml                       # Active profile, hardware & model paths
│   └── scenarios/drafting_committee.yaml     # Slot geometry & wardrobe prompts
├── core/
│   ├── bridge.py                             # PySide6 QObject bridge & image provider
│   ├── interfaces.py                         # Abstract base classes
│   ├── packages.py                           # IdentityPackage & exception types
│   ├── pipeline_worker.py                    # QThread running Stages A -> B -> C
│   ├── postprocess.py                        # Mask-bounded grading & film grain
│   ├── prompt_engine.py                      # Scenario slot & prompt resolution
│   ├── scenario.py                           # YAML & mask loader
│   ├── stage_a.py                            # Stage A reference extraction
│   └── stage_logger.py                       # Timestamped 10-stage artifact logger
├── ui/
│   ├── Main.qml
│   ├── ViewFinder.qml
│   └── ResultView.qml
├── main.py                                   # Application entry point
├── setup_models.py                           # One-time offline weight downloader
├── requirements.txt
├── test_pipeline.py                          # End-to-end pipeline verification
├── test_qml.py                               # Headless QML + Bridge state machine test
└── test_demographics.py
```

---

## Setup & Installation

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download Offline Model Weights (One-Time Network Step)
```powershell
.venv\Scripts\python.exe setup_models.py
```
This populates `./models/` with:
- `models/segmentation/birefnet.onnx` (BRIA RMBG-1.4 ONNX)
- `models/detection/models/buffalo_l/` (InsightFace `buffalo_l`)
- `models/dev_generators/sd15_inpaint/` (`runwayml/stable-diffusion-inpainting`, FP16)

After this step, no internet connection is required.

---

## Running the Application

```powershell
.venv\Scripts\python.exe main.py
```

- **Choose Photo (Default):** Select any portrait image file from disk.
- **Live Camera (Opt-In):** Switch to the webcam viewfinder when ready to capture live frames.
- **Attire Selector:** Choose **Auto Detect**, **Gentleman**, or **Lady**.
- Outputs are saved to `photobooth_print.png` / `photobooth_print.jpg`, with full per-stage diagnostics in `output/<timestamp>/`.

---

## Verification & Tests

Run the end-to-end pipeline test (outputs diagnostic trace and asserts $\Delta = 0$ outside the person mask):
```powershell
.venv\Scripts\python.exe test_pipeline.py sample_input.jpg
```

Run the headless QML & Bridge state-machine verification:
```powershell
.venv\Scripts\python.exe test_qml.py
```

---

## Additional Documentation

- [plan.md](plan.md) — Refactoring plan, root-cause analyses, and acceptance results.
- [explain.md](explain.md) — Detailed technical reference and VRAM profile.
