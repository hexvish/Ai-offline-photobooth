import os
import cv2
import json
import time
from datetime import datetime
from typing import Optional, Dict, Any
import numpy as np


class StageLogger:
    """
    Diagnostic logger that records every stage's image output and metrics
    into a dedicated timestamped folder under output/<YYYYMMDD_HHMMSS>/.
    """

    def __init__(self, base_output_dir: str = "output"):
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_dir = os.path.join(base_output_dir, self.timestamp)
        os.makedirs(self.output_dir, exist_ok=True)
        self.metrics: Dict[str, Any] = {
            "timestamp": self.timestamp,
            "output_dir": self.output_dir,
            "stages": {}
        }
        self.start_time = time.time()
        print(f"[StageLogger] Initialized diagnostic directory: {self.output_dir}")

    def log_image(self, stage_idx: int, stage_name: str, image: np.ndarray) -> str:
        """Saves an image artifact with sequential numbering."""
        if image is None:
            return ""

        filename = f"{stage_idx:02d}_{stage_name}.png"
        file_path = os.path.join(self.output_dir, filename)

        # Convert to 8-bit unsigned integer if necessary
        if image.dtype != np.uint8:
            if float(np.max(image)) <= 1.0:
                img_u8 = (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                img_u8 = np.clip(image, 0, 255).astype(np.uint8)
        else:
            img_u8 = image

        cv2.imwrite(file_path, img_u8)
        print(f"[StageLogger] Logged: {filename} ({img_u8.shape})")
        return file_path

    def log_metric(self, key: str, value: Any):
        """Records a metric or parameter."""
        self.metrics[key] = value

    def finish(self, success: bool = True, error: Optional[str] = None) -> str:
        """Finalizes logging and writes metrics.json."""
        self.metrics["total_elapsed_seconds"] = round(time.time() - self.start_time, 2)
        self.metrics["success"] = success
        if error:
            self.metrics["error"] = error

        metrics_file = os.path.join(self.output_dir, "metrics.json")
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2, default=str)

        print(f"[StageLogger] Finalized trace at: {self.output_dir}")
        return self.output_dir
