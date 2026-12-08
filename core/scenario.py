from typing import Dict, Any, List, Tuple, Optional
import os
import yaml
import numpy as np
import cv2


class ScenarioConfig:
    """
    Encapsulates scenario geometry, slot positioning, occlusion layer,
    keep-out safety masks, and dynamic skin lighting/grain measurement.
    """

    def __init__(self, config_path: str):
        self.config_path = config_path
        with open(config_path, "r", encoding="utf-8") as f:
            self.data: Dict[str, Any] = yaml.safe_load(f)

        self.name: str = self.data.get("name", "scenario")
        self.base_image_path: str = self.data.get("base_image", "")
        self.occlusion_mask_path: str = self.data.get("occlusion_mask", "")
        self.keep_out_mask_path: str = self.data.get("keep_out_mask", "")

        # Slot geometry & attributes
        self.slot: Dict[str, Any] = self.data.get("slot", {})
        self.slot_bbox: Tuple[int, int, int, int] = tuple(self.slot.get("bbox", [126, 10, 86, 260]))
        self.head_anchor: Tuple[int, int] = tuple(self.slot.get("head_anchor", [169, 96]))
        self.target_face_width: int = int(self.slot.get("target_face_width", 35))
        self.target_face_width_at_512: int = int(self.slot.get("target_face_width_at_512", 115))
        self.hair_headroom_factor: float = float(self.slot.get("hair_headroom_factor", 1.0))
        self.arch_top: bool = bool(self.slot.get("arch_top", True))
        self.zoom_factor: float = float(self.slot.get("zoom_factor", 3.2))

        # Prompts & Wardrobe
        self.posture: str = self.slot.get("posture", "")
        self.negative_posture: str = self.slot.get("negative_posture", "")
        self.negative_artifacts: str = self.slot.get("negative_artifacts", "")
        self.wardrobe: Dict[str, Any] = self.slot.get("wardrobe", {})

        # Neighbor measurement regions for skin tone and grain calibration
        self.neighbor_regions: List[Dict[str, Any]] = self.data.get("neighbor_reference_regions", [])

        # Cache
        self._base_image: Optional[np.ndarray] = None
        self._occlusion_mask: Optional[np.ndarray] = None
        self._keep_out_mask: Optional[np.ndarray] = None
        self._neighbor_stats: Optional[Dict[str, Any]] = None

    def get_base_image(self) -> np.ndarray:
        if self._base_image is None:
            if not os.path.exists(self.base_image_path):
                raise FileNotFoundError(f"Base image not found at: {self.base_image_path}")
            self._base_image = cv2.imread(self.base_image_path)
        return self._base_image.copy()

    def get_occlusion_mask(self) -> np.ndarray:
        """Returns the contour-following occlusion mask covering foreground people/furniture."""
        if self._occlusion_mask is None:
            if not os.path.exists(self.occlusion_mask_path):
                base = self.get_base_image()
                self._occlusion_mask = np.zeros(base.shape[:2], dtype=np.uint8)
            else:
                self._occlusion_mask = cv2.imread(self.occlusion_mask_path, cv2.IMREAD_GRAYSCALE)
        return self._occlusion_mask.copy()

    def get_keep_out_mask(self) -> np.ndarray:
        """Returns the keep-out mask covering all neighbor heads, hair, caps, and turbans."""
        if self._keep_out_mask is None:
            if not os.path.exists(self.keep_out_mask_path):
                base = self.get_base_image()
                self._keep_out_mask = np.zeros(base.shape[:2], dtype=np.uint8)
            else:
                self._keep_out_mask = cv2.imread(self.keep_out_mask_path, cv2.IMREAD_GRAYSCALE)
        return self._keep_out_mask.copy()

    def get_slot_mask(self) -> np.ndarray:
        """Returns the shaped slot generation mask with a domed/arched top for hair headroom."""
        base = self.get_base_image()
        h, w = base.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        sx, sy, sw, sh = self.slot_bbox

        if self.arch_top:
            arch_cx = sx + sw // 2
            arch_rx = sw // 2
            # Domed top
            cv2.ellipse(mask, (arch_cx, sy + arch_rx), (arch_rx, arch_rx), 0, 180, 360, 255, -1)
            # Body rectangle below dome
            cv2.rectangle(mask, (sx, sy + arch_rx), (sx + sw, sy + sh), 255, -1)
        else:
            mask[sy:sy + sh, sx:sx + sw] = 255

        return mask

    def get_effective_generation_mask(self) -> np.ndarray:
        """
        Effective generation mask = slot_mask minus occlusion_mask minus keep_out_mask.
        Guarantees that no real person's head, turban, cap, shoulder or sleeve can be repainted.
        """
        slot_m = self.get_slot_mask()
        occ_m = self.get_occlusion_mask()
        keep_m = self.get_keep_out_mask()

        eff = cv2.bitwise_and(slot_m, cv2.bitwise_not(occ_m))
        eff = cv2.bitwise_and(eff, cv2.bitwise_not(keep_m))
        return eff

    def measure_neighbor_skin_statistics(self) -> Dict[str, Any]:
        """
        Measures luminance (median, mean, std, percentiles) and high-pass grain sigma
        strictly from flat skin patches (forehead and cheeks) of standing neighbors at the same depth.
        """
        if self._neighbor_stats is not None:
            return self._neighbor_stats

        base = self.get_base_image()
        gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # High-pass filter for spatial film grain: Gaussian blur kernel size 3, sigma 1.0
        blur = cv2.GaussianBlur(gray, (3, 3), 1.0)
        hf_grain = gray - blur

        per_neighbor = {}
        all_skin_pixels = []
        all_grain_residuals = []

        for reg in self.neighbor_regions:
            nid = reg.get("id", "neighbor")
            patches = reg.get("skin_patches", {})
            n_skin = []
            n_grain = []

            for pname, (px, py, pw, ph) in patches.items():
                spix = gray[py:py + ph, px:px + pw].flatten()
                gpix = hf_grain[py:py + ph, px:px + pw].flatten()
                n_skin.extend(spix)
                n_grain.extend(gpix)

            if n_skin:
                n_skin_arr = np.array(n_skin)
                n_grain_arr = np.array(n_grain)
                all_skin_pixels.extend(n_skin)
                all_grain_residuals.extend(n_grain)

                per_neighbor[nid] = {
                    "median": float(np.median(n_skin_arr)),
                    "mean": float(np.mean(n_skin_arr)),
                    "std": float(np.std(n_skin_arr)),
                    "p5": float(np.percentile(n_skin_arr, 5)),
                    "p10": float(np.percentile(n_skin_arr, 10)),
                    "p90": float(np.percentile(n_skin_arr, 90)),
                    "p95": float(np.percentile(n_skin_arr, 95)),
                    "grain_sigma": float(np.std(n_grain_arr))
                }

        pooled_skin = np.array(all_skin_pixels) if all_skin_pixels else np.array([200.0])
        pooled_grain = np.array(all_grain_residuals) if all_grain_residuals else np.array([6.0])

        self._neighbor_stats = {
            "per_neighbor": per_neighbor,
            "pooled": {
                "median": float(np.median(pooled_skin)),
                "mean": float(np.mean(pooled_skin)),
                "std": float(np.std(pooled_skin)),
                "p5": float(np.percentile(pooled_skin, 5)),
                "p10": float(np.percentile(pooled_skin, 10)),
                "p90": float(np.percentile(pooled_skin, 90)),
                "p95": float(np.percentile(pooled_skin, 95)),
                "grain_sigma": float(np.std(pooled_grain))
            }
        }
        return self._neighbor_stats

    def get_head_window_crop(
        self,
        canvas: np.ndarray,
        crop_size: int = 512
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Dynamically extracts a zoomed crop centered on head_anchor such that the face
        in the 512x512 image has width equal to target_face_width_at_512.
        Uses symmetric boundary reflection padding and tracks exact pixel offsets.
        """
        ch, cw = canvas.shape[:2]
        anchor_x, anchor_y = self.head_anchor

        # Derived window size: window_size = crop_size * (target_face_width / target_face_width_at_512)
        window_size = int(round(crop_size * (float(self.target_face_width) / float(self.target_face_width_at_512))))
        half_w = window_size // 2

        wx1 = anchor_x - half_w
        wy1 = anchor_y - int(half_w * 0.85)  # slightly higher for full hair headroom
        wx2 = wx1 + window_size
        wy2 = wy1 + window_size

        pad_left = max(0, -wx1)
        pad_top = max(0, -wy1)
        pad_right = max(0, wx2 - cw)
        pad_bottom = max(0, wy2 - ch)

        if any([pad_left, pad_top, pad_right, pad_bottom]):
            padded_canvas = cv2.copyMakeBorder(
                canvas,
                pad_top, pad_bottom, pad_left, pad_right,
                borderType=cv2.BORDER_REFLECT_101
            )
        else:
            padded_canvas = canvas

        pw_x1 = wx1 + pad_left
        pw_y1 = wy1 + pad_top
        pw_x2 = pw_x1 + window_size
        pw_y2 = pw_y1 + window_size

        raw_crop = padded_canvas[pw_y1:pw_y2, pw_x1:pw_x2]
        crop_512 = cv2.resize(raw_crop, (crop_size, crop_size), interpolation=cv2.INTER_LANCZOS4)

        metadata = {
            "window_size": window_size,
            "crop_size": crop_size,
            "wx1": wx1, "wy1": wy1, "wx2": wx2, "wy2": wy2,
            "pad_left": pad_left, "pad_top": pad_top,
            "pad_right": pad_right, "pad_bottom": pad_bottom,
            "anchor_rel_x": anchor_x - wx1,
            "anchor_rel_y": anchor_y - wy1
        }
        return crop_512, metadata
