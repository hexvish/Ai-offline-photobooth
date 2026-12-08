from typing import Tuple, List, Optional
import os
import numpy as np
import cv2

from core.interfaces import BaseSegmentor


class BiRefNetSegmentor(BaseSegmentor):
    """
    Foreground matting and segmentation backend powered by BiRefNet / RMBG-1.4 ONNX.
    Supports CUDA with transparent CPU execution provider fallback.
    """

    def __init__(self, model_path: str = "models/segmentation/birefnet.onnx"):
        self.model_path = model_path
        self.session = None
        self.input_name = None
        self.output_name = None
        self.input_size = (1024, 1024)  # Standard BiRefNet / RMBG-1.4 resolution

        self._init_session()

    def _init_session(self):
        if not os.path.exists(self.model_path):
            print(f"[BiRefNetSegmentor] Warning: Model file {self.model_path} not found. Running in fallback mode.")
            return

        try:
            import onnxruntime as ort

            available_providers = ort.get_available_providers()
            providers: List[str] = []
            if "CUDAExecutionProvider" in available_providers:
                providers.append("CUDAExecutionProvider")
            providers.append("CPUExecutionProvider")

            print(f"[BiRefNetSegmentor] Initializing ONNX session with providers: {providers}")
            self.session = ort.InferenceSession(self.model_path, providers=providers)
            active_providers = self.session.get_providers()
            print(f"[BiRefNetSegmentor] Active providers: {active_providers}")

            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name

            # Check if model has fixed input shape
            input_shape = self.session.get_inputs()[0].shape
            if len(input_shape) == 4 and isinstance(input_shape[2], int) and isinstance(input_shape[3], int):
                self.input_size = (input_shape[3], input_shape[2])
        except Exception as e:
            print(f"[BiRefNetSegmentor] Error initializing ONNX session: {e}. Fallback enabled.")
            self.session = None

    def _preprocess(self, bgr_image: np.ndarray) -> np.ndarray:
        """Resizes, normalizes, and reorders dimensions to NCHW."""
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, self.input_size, interpolation=cv2.INTER_LINEAR)

        # BRIA RMBG-1.4 official normalization: (x / 255.0 - 0.5) / 1.0
        norm = (resized.astype(np.float32) / 255.0 - 0.5) / 1.0

        # Transpose HWC to CHW and add batch dimension -> NCHW
        tensor = np.transpose(norm, (2, 0, 1))
        tensor = np.expand_dims(tensor, axis=0).astype(np.float32)
        return tensor

    def _fallback_segment(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Simple GrabCut or center ellipse fallback when model weights are not yet downloaded."""
        h, w = image.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # Draw a reasonable center ellipse representing person silhouette
        center = (w // 2, int(h * 0.55))
        axes = (int(w * 0.35), int(h * 0.45))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (21, 21), 0)

        alpha_float = mask.astype(np.float32) / 255.0
        rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        rgba[:, :, 3] = mask
        return rgba, alpha_float

    def segment(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segments the foreground subject, returning RGBA cutout and single-channel alpha mask.
        """
        if image is None:
            raise ValueError("Input image cannot be None.")

        h, w = image.shape[:2]

        if self.session is None:
            return self._fallback_segment(image)

        try:
            input_tensor = self._preprocess(image)
            outputs = self.session.run([self.output_name], {self.input_name: input_tensor})
            raw_output = outputs[0]

            # Output typically has shape (1, 1, H, W) or (1, H, W)
            if raw_output.ndim == 4:
                alpha = raw_output[0, 0]
            elif raw_output.ndim == 3:
                alpha = raw_output[0]
            else:
                alpha = raw_output

            # Apply sigmoid if values are unnormalized logits
            if np.min(alpha) < 0.0 or np.max(alpha) > 1.0:
                alpha = 1.0 / (1.0 + np.exp(-alpha))

            # Resize alpha back to original image dimensions
            alpha_resized = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
            alpha_resized = np.clip(alpha_resized, 0.0, 1.0).astype(np.float32)

            # Build RGBA cutout
            alpha_uint8 = (alpha_resized * 255.0).astype(np.uint8)
            rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
            rgba[:, :, 3] = alpha_uint8

            return rgba, alpha_resized
        except Exception as e:
            print(f"[BiRefNetSegmentor] Inference failed: {e}. Using fallback.")
            return self._fallback_segment(image)

