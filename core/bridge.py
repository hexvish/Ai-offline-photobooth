from typing import Optional, Dict, Any
import os
import yaml
import numpy as np
import cv2

from PySide6.QtCore import QObject, Signal, Slot, Property, QTimer, QSize
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtQuick import QQuickImageProvider
from PySide6.QtWidgets import QFileDialog

from core.pipeline_worker import PipelineWorker
from backends.generation.dev_generator import DevGenerator
from backends.generation.prod_generator import ProdGenerator


class FrameImageProvider(QQuickImageProvider):
    """
    In-memory QQuickImageProvider serving NumPy BGR buffers to QML
    under the 'image://frames/<id>' scheme without disk I/O.
    """

    def __init__(self):
        super().__init__(QQuickImageProvider.Pixmap)
        self._frames: Dict[str, np.ndarray] = {}

    def set_frame(self, frame_id: str, bgr_image: np.ndarray):
        """Stores a BGR numpy array frame for the given ID."""
        if bgr_image is not None:
            self._frames[frame_id] = bgr_image.copy()

    def get_frame(self, frame_id: str) -> Optional[np.ndarray]:
        return self._frames.get(frame_id, None)

    def requestPixmap(self, id: str, size: QSize, requestedSize: QSize) -> QPixmap:
        """Called by QML when image://frames/<id> is requested."""
        clean_id = id.split("?")[0]  # strip cache busters
        frame = self._frames.get(clean_id, None)

        if frame is None:
            pixmap = QPixmap(640, 480)
            pixmap.fill("#1a1a1a")
            return pixmap

        h, w, ch = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)

        if requestedSize.isValid() and requestedSize.width() > 0 and requestedSize.height() > 0:
            pixmap = pixmap.scaled(requestedSize)

        return pixmap


class PhotoboothBridge(QObject):
    """
    Central bridge coordinating camera capture, file selection, QML state machine,
    and background PipelineWorker execution.
    """

    # Signals for QML property bindings
    statusChanged = Signal(str)
    progressChanged = Signal(float)
    progressTextChanged = Signal(str)
    cameraFrameUpdated = Signal()
    resultUpdated = Signal()
    errorOccurred = Signal(str)
    attireChanged = Signal(str)
    sourceModeChanged = Signal(str)  # "camera" | "file"

    def __init__(self, config: Dict[str, Any], image_provider: FrameImageProvider, parent=None):
        super().__init__(parent)
        self.config = config
        self.image_provider = image_provider

        self._status = "viewfinder"  # "viewfinder" | "processing" | "result"
        self._progress = 0.0
        self._progress_text = "Ready"
        self._error_message = ""
        self._frame_counter = 0
        self._attire = "auto"        # "auto" | "gentleman" | "lady"
        self._source_mode = "file"   # Default to file selection mode
        self._loaded_file_frame: Optional[np.ndarray] = None
        self._loaded_file_name: str = ""

        # Initialize generation backend
        profile = config.get("profile", "dev")
        models_cfg = config.get("models", {})
        if profile == "prod":
            prod_path = models_cfg.get("generation", {}).get("prod", {}).get("path", "models/prod_generators/sdxl_inpaint")
            self.generator = ProdGenerator(model_path=prod_path)
        else:
            dev_path = models_cfg.get("generation", {}).get("dev", {}).get("path", "models/dev_generators/sd15_inpaint")
            self.generator = DevGenerator(model_path=dev_path)

        self.worker: Optional[PipelineWorker] = None

        # Camera setup: lazy-loaded on explicit user opt-in (do not open on startup)
        self.cap: Optional[cv2.VideoCapture] = None

        # Camera preview timer (~30 FPS) - inactive until camera is activated
        self.camera_timer = QTimer(self)
        self.camera_timer.setInterval(33)
        self.camera_timer.timeout.connect(self._update_camera_frame)

        # Set initial placeholder image in frame provider
        self.image_provider.set_frame("camera", self._generate_file_placeholder())

    # --- Properties ---

    def get_status(self) -> str:
        return self._status

    def set_status(self, val: str):
        if self._status != val:
            self._status = val
            self.statusChanged.emit(val)

    status = Property(str, get_status, set_status, notify=statusChanged)

    def get_progress(self) -> float:
        return self._progress

    def set_progress(self, val: float):
        if self._progress != val:
            self._progress = val
            self.progressChanged.emit(val)

    progress = Property(float, get_progress, set_progress, notify=progressChanged)

    def get_progress_text(self) -> str:
        return self._progress_text

    def set_progress_text(self, val: str):
        if self._progress_text != val:
            self._progress_text = val
            self.progressTextChanged.emit(val)

    progressText = Property(str, get_progress_text, set_progress_text, notify=progressTextChanged)

    def get_attire(self) -> str:
        return self._attire

    def set_attire(self, val: str):
        if self._attire != val:
            self._attire = val
            self.attireChanged.emit(val)

    attire = Property(str, get_attire, set_attire, notify=attireChanged)

    def get_source_mode(self) -> str:
        return self._source_mode

    def set_source_mode(self, val: str):
        if self._source_mode != val:
            self._source_mode = val
            self.sourceModeChanged.emit(val)

    sourceMode = Property(str, get_source_mode, set_source_mode, notify=sourceModeChanged)

    # --- Frame & File Handling ---

    def _generate_file_placeholder(self) -> np.ndarray:
        """Generates an initial welcoming dark canvas for file selection mode."""
        h, w = 720, 1280
        frame = np.full((h, w, 3), 24, dtype=np.uint8)

        # Subtle dark card in center
        cx, cy = w // 2, h // 2
        cv2.rectangle(frame, (cx - 280, cy - 140), (cx + 280, cy + 140), (36, 38, 44), -1)
        cv2.rectangle(frame, (cx - 280, cy - 140), (cx + 280, cy + 140), (60, 64, 75), 1)

        cv2.putText(
            frame,
            "OFFLINE AI PHOTOBOOTH",
            (cx - 210, cy - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (224, 176, 76),
            2,
            cv2.LINE_AA
        )
        cv2.putText(
            frame,
            "Click [Choose Photo] to select a user portrait",
            (cx - 250, cy + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (210, 215, 225),
            1,
            cv2.LINE_AA
        )
        cv2.putText(
            frame,
            "or click [Live Camera] to switch to webcam feed",
            (cx - 225, cy + 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (140, 145, 155),
            1,
            cv2.LINE_AA
        )
        return frame

    def _generate_synthetic_frame(self) -> np.ndarray:
        h, w = 720, 1280
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        for y in range(h):
            val = int(25 + 30 * (y / h))
            frame[y, :] = (val, val + 5, val + 10)

        cx, cy = w // 2, int(h * 0.45)
        cv2.circle(frame, (cx, cy), 130, (70, 80, 95), -1)
        cv2.ellipse(frame, (cx, cy + 240), (200, 160), 0, 0, 360, (60, 70, 85), -1)

        self._frame_counter = (self._frame_counter + 2) % w
        cv2.line(frame, (self._frame_counter, 0), (self._frame_counter, h), (0, 120, 255), 1)

        cv2.putText(
            frame,
            "CAMERA VIEWFINDER ACTIVE",
            (w // 2 - 180, h - 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (200, 200, 200),
            2,
            cv2.LINE_AA
        )
        return frame

    def _update_camera_frame(self):
        if self._status != "viewfinder":
            return

        if self._source_mode == "file" and self._loaded_file_frame is not None:
            # Display user loaded file
            self.image_provider.set_frame("camera", self._loaded_file_frame)
            self.cameraFrameUpdated.emit()
            return

        frame = None
        if self.cap is not None and self.cap.isOpened():
            ret, captured = self.cap.read()
            if ret and captured is not None:
                frame = cv2.flip(captured, 1)

        if frame is None:
            frame = self._generate_synthetic_frame()

        self.image_provider.set_frame("camera", frame)
        self.cameraFrameUpdated.emit()

    @Slot()
    def openFileDialog(self):
        """Opens native file dialog for selecting a user selfie photo."""
        # Stop live camera if running to free hardware resource
        if self.camera_timer.isActive():
            self.camera_timer.stop()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        file_path, _ = QFileDialog.getOpenFileName(
            None,
            "Select User Image",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.webp);;All Files (*)"
        )
        if file_path:
            self.loadInputImage(file_path)

    @Slot(str)
    def loadInputImage(self, file_path: str):
        """Loads a user image from disk for offline pipeline testing."""
        clean_path = file_path.replace("file:///", "").replace("file://", "")
        if not os.path.exists(clean_path):
            print(f"[Bridge] Error: Image file not found at: {clean_path}")
            return

        img = cv2.imread(clean_path)
        if img is None:
            print(f"[Bridge] Failed to decode image: {clean_path}")
            return

        # Ensure camera timer is paused while displaying static file
        if self.camera_timer.isActive():
            self.camera_timer.stop()

        self._loaded_file_frame = img
        self._loaded_file_name = os.path.basename(clean_path)
        self.set_source_mode("file")
        self.image_provider.set_frame("camera", img)
        self.cameraFrameUpdated.emit()
        print(f"[Bridge] Successfully loaded test image: {clean_path} ({img.shape})")

    @Slot()
    def switchToCamera(self):
        """Switches input source back to live camera feed (lazy initialization)."""
        self._source_mode = "camera"
        self._loaded_file_frame = None

        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                print("[Bridge] No physical webcam found on index 0. Using virtual viewfinder.")
                self.cap = None

        if not self.camera_timer.isActive():
            self.camera_timer.start()

        self.sourceModeChanged.emit("camera")
        print("[Bridge] Switched to live camera stream.")

    @Slot(str)
    def setAttireMode(self, mode: str):
        """Sets the demographic attire override: auto, gentleman, or lady."""
        clean = mode.strip().lower()
        if clean in ["auto", "gentleman", "lady"]:
            self.set_attire(clean)
            print(f"[Bridge] Attire mode set to: {clean}")

    # --- Capture & Workflow Slots ---

    @Slot(str)
    def capture(self, scenario_path: str = ""):
        """Captures the current frame and starts background AI processing."""
        if self._status == "processing":
            return

        target_scenario = scenario_path or self.config.get("active_scenario", "config/scenarios/drafting_committee.yaml")

        if self.worker is not None:
            if self.worker.isRunning():
                self.worker.wait(2000)
            self.worker.deleteLater()
            self.worker = None

        self.camera_timer.stop()

        # Grab input frame (either selected file or camera frame)
        if self._source_mode == "file" and self._loaded_file_frame is not None:
            current_frame = self._loaded_file_frame.copy()
        else:
            current_frame = self.image_provider.get_frame("camera")
            if current_frame is None:
                current_frame = self._generate_synthetic_frame()

        # Load historical base canvas
        base_img = None
        if os.path.exists(target_scenario):
            with open(target_scenario, "r", encoding="utf-8") as f:
                sc_data = yaml.safe_load(f) or {}
                base_img_path = sc_data.get("base_image", "")
                if base_img_path:
                    if not os.path.isabs(base_img_path):
                        scenario_dir = os.path.dirname(os.path.abspath(target_scenario))
                        cand1 = os.path.join(scenario_dir, base_img_path)
                        cand2 = os.path.abspath(base_img_path)
                        resolved_path = cand1 if os.path.exists(cand1) else cand2
                    else:
                        resolved_path = base_img_path

                    if os.path.exists(resolved_path):
                        base_img = cv2.imread(resolved_path)

        if base_img is None:
            base_img = np.ones((553, 800, 3), dtype=np.uint8) * 128

        self.set_status("processing")
        self.set_progress(0.05)
        self.set_progress_text("Starting transformation...")

        # Spawn pipeline worker thread
        self.worker = PipelineWorker(
            input_frame=current_frame,
            base_image=base_img,
            scenario_config_path=target_scenario,
            generator=self.generator,
            manual_gender=self._attire if self._attire != "auto" else None
        )

        self.worker.step_progress.connect(self._on_worker_progress)
        self.worker.finished.connect(self._on_worker_finished)
        self.worker.error.connect(self._on_worker_error)
        self.worker.start()

    def _on_worker_progress(self, desc: str, pct: float):
        self.set_progress_text(desc)
        self.set_progress(pct)

    def _on_worker_finished(self, result_image: np.ndarray):
        self.image_provider.set_frame("result", result_image)
        self.set_progress(1.0)
        self.set_progress_text("Transformation complete!")
        self.set_status("result")
        self.resultUpdated.emit()

    def _on_worker_error(self, err_msg: str):
        print(f"[Bridge] Worker error: {err_msg}")
        self._error_message = err_msg
        self.errorOccurred.emit(err_msg)
        self.set_status("viewfinder")
        if not self.camera_timer.isActive():
            self.camera_timer.start()

    @Slot()
    def retake(self):
        self.set_status("viewfinder")
        self.set_progress(0.0)
        self.set_progress_text("Ready")
        if not self.camera_timer.isActive():
            self.camera_timer.start()

    @Slot()
    def printPhoto(self):
        result = self.image_provider.get_frame("result")
        if result is not None:
            cv2.imwrite("photobooth_print.png", result)
            cv2.imwrite("photobooth_print.jpg", result)
            print("[Bridge] Saved lossless master print to photobooth_print.png and photobooth_print.jpg")
