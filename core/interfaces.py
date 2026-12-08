from abc import ABC, abstractmethod
from typing import List, Dict, Any, Tuple, Optional
import numpy as np


class BaseSegmentor(ABC):
    """
    Abstract interface for foreground/subject segmentation.
    Extracts high-resolution alpha mattes and RGBA cutouts.
    """

    @abstractmethod
    def segment(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Segment the foreground person/subject from the input image.

        Args:
            image: BGR uint8 image of shape (H, W, 3).

        Returns:
            Tuple of:
                - rgba_cutout: RGBA uint8 image of shape (H, W, 4)
                - alpha_mask: Single-channel float32 (or uint8) mask of shape (H, W) in [0.0, 1.0] or [0, 255]
        """
        pass


class BaseClassifier(ABC):
    """
    Abstract interface for demographic and facial attribute classification.
    Detects faces, gender, age, age groups, and landmark keypoints.
    """

    @abstractmethod
    def classify(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Classify demographic attributes and extract facial keypoints.

        Args:
            image: BGR uint8 image of shape (H, W, 3).

        Returns:
            List of face dictionaries, each containing:
                - "bbox": [x, y, w, h] in image pixel coordinates
                - "gender": "M" or "F"
                - "age": int
                - "age_group": "adult" or "child"
                - "face_crop": np.ndarray (tight BGR crop of the face)
                - "landmarks": np.ndarray (5-point facial keypoints)
        """
        pass


class BaseGenerator(ABC):
    """
    Abstract interface for image generation / inpainting.
    Model-agnostic backbone for Dev (SD 1.5) or Prod (SDXL).
    """

    @abstractmethod
    def generate(
        self,
        base_img: np.ndarray,
        user_cutout: np.ndarray,
        alpha_mask: np.ndarray,
        prompt_payload: Any,
        step_callback: Optional[Any] = None
    ) -> np.ndarray:
        """
        Generate/inpaint the user into the historical scenario slot.

        Args:
            base_img: Historical background canvas BGR uint8.
            user_cutout: RGBA uint8 cutout of user.
            alpha_mask: Alpha mask of user.
            prompt_payload: PromptPayload containing slot bbox, prompts, demographic info.

        Returns:
            np.ndarray: Composited BGR uint8 image.
        """
        pass

