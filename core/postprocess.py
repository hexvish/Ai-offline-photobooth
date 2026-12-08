from typing import Optional, Dict, Any
import numpy as np
import cv2


DEFAULT_LUT_CONFIG = {
    "highlights": {"b": 0, "g": 0, "r": 0},  # Archival neutral silver-gelatin
    "shadows": {"b": 0, "g": 0, "r": 0},
}


def moment_transfer(source: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """
    Performs moment/luminance transfer in LAB color space:
        I_hat = ((I - mu_I) / sigma_I) * sigma_ref + mu_ref
    """
    if source is None or reference is None:
        raise ValueError("Source and reference images must not be None.")

    src_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(reference, cv2.COLOR_BGR2LAB).astype(np.float32)

    result_channels = []
    for i in range(3):
        src_ch = src_lab[:, :, i]
        ref_ch = ref_lab[:, :, i]

        mu_src = float(np.mean(src_ch))
        std_src = max(float(np.std(src_ch)), 1.0)

        mu_ref = float(np.mean(ref_ch))
        std_ref = max(float(np.std(ref_ch)), 0.1)

        transferred = ((src_ch - mu_src) / std_src) * std_ref + mu_ref
        transferred = np.clip(transferred, 0.0, 255.0)
        result_channels.append(transferred)

    result_lab = cv2.merge(result_channels).astype(np.uint8)
    return cv2.cvtColor(result_lab, cv2.COLOR_LAB2BGR)


def build_split_tone_lut(lut_config: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Builds a 256-entry 3-channel (BGR) lookup table for archival split toning."""
    config = lut_config or DEFAULT_LUT_CONFIG
    hl = config.get("highlights", {"b": -10, "g": 5, "r": 10})
    sh = config.get("shadows", {"b": 8, "g": -4, "r": -6})

    lut = np.zeros((1, 256, 3), dtype=np.uint8)
    for i in range(256):
        t = i / 255.0
        w_shadow = max(0.0, 1.0 - 2.0 * t)
        w_highlight = max(0.0, 2.0 * t - 1.0)

        delta_b = w_shadow * sh.get("b", 0) + w_highlight * hl.get("b", 0)
        delta_g = w_shadow * sh.get("g", 0) + w_highlight * hl.get("g", 0)
        delta_r = w_shadow * sh.get("r", 0) + w_highlight * hl.get("r", 0)

        lut[0, i, 0] = np.clip(i + delta_b, 0, 255)
        lut[0, i, 1] = np.clip(i + delta_g, 0, 255)
        lut[0, i, 2] = np.clip(i + delta_r, 0, 255)

    return lut


def apply_split_tone_lut(image: np.ndarray, lut_config: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """Applies archival silver gelatin split-toning LUT."""
    lut = build_split_tone_lut(lut_config)
    return cv2.LUT(image, lut)


def add_film_grain(
    image: np.ndarray,
    noise_sigma: float = 6.21,
    reference: Optional[np.ndarray] = None
) -> np.ndarray:
    """
    Injects spatially correlated film grain calibrated to the archival noise floor.
    """
    h, w, c = image.shape
    # Gaussian micro-grain
    noise = np.random.normal(loc=0.0, scale=noise_sigma, size=(h, w, c)).astype(np.float32)

    # Mild spatial blur gives chemical silver halide crystal clustering rather than raw white noise
    noise_clustered = cv2.GaussianBlur(noise, (3, 3), 0.5)

    noisy_image = image.astype(np.float32) + noise_clustered
    return np.clip(noisy_image, 0, 255).astype(np.uint8)


def postprocess(
    generated: np.ndarray,
    base_reference: np.ndarray,
    effective_mask: Optional[np.ndarray] = None,
    occlusion_mask: Optional[np.ndarray] = None,
    keep_out_mask: Optional[np.ndarray] = None,
    lut_config: Optional[Dict[str, Any]] = None,
    grain_sigma: float = 6.21
) -> np.ndarray:
    """
    Full mask-bounded post-processing pipeline:
    1. Moment transfer (LAB space) on generated person region
    2. Split-toning LUT
    3. Spatially correlated film grain
    4. Strict scenery preservation outside effective_mask (Delta == 0)
    5. Re-imposition of foreground occlusion and keep-out layers
    """
    canvas = generated.copy()
    ref = base_reference.copy()

    # Step 1: Tone and grain processing on the generated candidate
    matched = moment_transfer(canvas, ref)
    toned = apply_split_tone_lut(matched, lut_config=lut_config)
    graded = add_film_grain(toned, noise_sigma=grain_sigma)

    if effective_mask is None:
        return graded

    # Binary mask of generated person slot
    mask_u8 = (effective_mask > 128).astype(np.uint8)

    # Soft feather boundary inside the mask (3px blur) to prevent hard cut edges
    feather_mask = cv2.GaussianBlur(mask_u8.astype(np.float32), (5, 5), 0)
    # Ensure feathering stays strictly within the mask boundary
    feather_mask = np.minimum(feather_mask, mask_u8.astype(np.float32))[:, :, None]

    # Composite: graded person where mask is active, pristine scenery everywhere else
    final = (graded.astype(np.float32) * feather_mask + ref.astype(np.float32) * (1.0 - feather_mask)).astype(np.uint8)

    # Re-impose occlusion mask (foreground seated figures, chairs)
    if occlusion_mask is not None:
        occ_bool = occlusion_mask > 128
        final[occ_bool] = ref[occ_bool]

    # Re-impose keep-out mask (heads/caps/turbans of all historical neighbors)
    if keep_out_mask is not None:
        keep_bool = keep_out_mask > 128
        final[keep_bool] = ref[keep_bool]

    # Final assertion: scenery outside effective_mask must be 100% byte-identical
    outside_mask = mask_u8 == 0
    delta = np.max(np.abs(final[outside_mask].astype(int) - ref[outside_mask].astype(int)))
    assert delta == 0, f"Scenery integrity breach! Delta outside mask: {delta}"

    return final
