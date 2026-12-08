from dataclasses import dataclass, field
from typing import Dict, Any, Optional, Tuple
import numpy as np


class IdentityRejectionException(Exception):
    """
    Raised when an input webcam frame or burst fails quality validation
    (e.g., no face, face too small, eyes closed, strong head turn).
    Carries structured rejection reasons for user retake guidance.
    """
    def __init__(self, reason_code: str, message: str, metrics: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.reason_code = reason_code
        self.message = message
        self.metrics = metrics or {}


@dataclass
class IdentityPackage:
    """
    Stage A Output Package: Contains the clean, normalized identity reference portrait,
    the unit-normalized identity feature vector, demographic predictions, and quality metrics.
    Completely decoupled from downstream generation backends.
    """
    clean_portrait: np.ndarray                  # (512, 512, 3) BGR neutralized reference portrait
    identity_embedding: np.ndarray              # (512,) float32 unit-normalized feature vector
    encoder_name: str                           # e.g. "insightface/buffalo_l/w600k_r50"
    gender: str                                 # "M" or "F"
    gender_confidence: float                    # [0.0, 1.0]
    quality_metrics: Dict[str, Any]             # sharpness, ear_left, ear_right, yaw, pitch, roll
    model_versions: Dict[str, str]              # Component architectures and versions
    best_frame_idx: int = 0                     # Index of the chosen frame in the input burst
    total_burst_frames: int = 1                 # Total frames evaluated in the burst
    face_bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)  # [x, y, w, h] in the selected frame
    portrait_alpha: Optional[np.ndarray] = None # (512, 512) float32 [0.0, 1.0] segmented head/hair matte

