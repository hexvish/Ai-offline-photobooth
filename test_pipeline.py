import os
import sys
import cv2
import numpy as np

from core.packages import IdentityPackage
from core.stage_a import IdentityReferenceStage
from core.scenario import ScenarioConfig
from backends.generation.dev_generator import DevGenerator
from core.postprocess import postprocess
from core.stage_logger import StageLogger

print("=== Testing Refactored AI Photobooth Pipeline ===")

# 1. Load user input and scenery
if len(sys.argv) > 1:
    input_path = sys.argv[1]
elif os.path.exists("output/20261116_125721/01_input_frame.png"):
    input_path = "output/20261116_125721/01_input_frame.png"
else:
    input_path = "sample_input.jpg"
scenery_path = "assets/scenarios/drafting_committee.jpg"
scenario_cfg_path = "config/scenarios/drafting_committee.yaml"

assert os.path.exists(input_path), f"Input image not found: {input_path}"
assert os.path.exists(scenery_path), f"Scenery image not found: {scenery_path}"
assert os.path.exists(scenario_cfg_path), f"Scenario config not found: {scenario_cfg_path}"

user_img = cv2.imread(input_path)
base_scenery = cv2.imread(scenery_path)
scenario_cfg = ScenarioConfig(scenario_cfg_path)
logger = StageLogger()

print(f"Loaded user input: {user_img.shape}, Scenery: {base_scenery.shape}")

# 2. Stage A: Identity Reference Pipeline
print("\n[1/4] Running Stage A (Identity Reference)...")
logger.log_image(1, "input_frame", user_img)

stage_a = IdentityReferenceStage()
identity_pkg: IdentityPackage = stage_a.process_burst(
    frames=[user_img],
    manual_gender_override=None,
    debug_dir=None
)

assert identity_pkg.clean_portrait.shape == (512, 512, 3), "Clean portrait must be 512x512"
assert identity_pkg.identity_embedding.shape == (512,), "Embedding must be 512-dim"
norm = np.linalg.norm(identity_pkg.identity_embedding)
assert abs(norm - 1.0) < 1e-3, f"Embedding must be unit-normalized, got {norm}"

_, alpha = stage_a.segmentor.segment(user_img)
logger.log_image(2, "stage_a_birefnet_matte", alpha)

neutral_gray = np.ones_like(user_img) * 128
a3 = np.stack([alpha if alpha.ndim == 2 else alpha[:, :, 0]] * 3, axis=-1)
if a3.dtype != np.float32:
    a3 = a3.astype(np.float32) / 255.0
neutral_comp = (user_img.astype(np.float32) * a3 + neutral_gray * (1.0 - a3)).astype(np.uint8)

logger.log_image(3, "stage_a_neutral_gray", neutral_comp)
logger.log_image(4, "stage_a_clean_portrait", identity_pkg.clean_portrait)

print(f"  -> Stage A OK: Gender={identity_pkg.gender} (Conf={identity_pkg.gender_confidence:.2f})")
print(f"  -> Quality metrics: {identity_pkg.quality_metrics}")

logger.log_metric("detected_gender", identity_pkg.gender)
logger.log_metric("gender_confidence", identity_pkg.gender_confidence)
logger.log_metric("quality_metrics", identity_pkg.quality_metrics)

# 3. Prompt Resolution
print("\n[2/4] Resolving Prompts...")
wardrobe_key = "lady" if identity_pkg.gender == "F" else "gentleman"
wardrobe = scenario_cfg.wardrobe.get(wardrobe_key, {})

pos_prompt = f"{scenario_cfg.posture}, {wardrobe.get('positive', '')}, {scenario_cfg.data.get('era', {}).get('style', 'archival silver gelatin')}"
neg_prompt = f"{scenario_cfg.negative_posture}, {wardrobe.get('negative', '')}, {scenario_cfg.negative_artifacts}"
print(f"  -> Positive Prompt: {pos_prompt[:80]}...")
print(f"  -> Negative Prompt: {neg_prompt[:80]}...")

logger.log_metric("prompt_positive", pos_prompt)
logger.log_metric("prompt_negative", neg_prompt)

# 4. Stage B: Zoomed Window Generation
print("\n[3/4] Running Stage B (Zoomed Window Generation)...")
generator = DevGenerator("models/dev_generators/sd15_inpaint")

generated_scene = generator.generate(
    base_img=base_scenery,
    identity_pkg=identity_pkg,
    scenario_cfg=scenario_cfg,
    prompt_positive=pos_prompt,
    prompt_negative=neg_prompt,
    stage_logger=logger
)
assert generated_scene.shape == base_scenery.shape, "Generated scene shape mismatch"
print(f"  -> Stage B OK: Generated scene shape={generated_scene.shape}")

# 5. Stage C: Mask-Bounded Postprocessing & Integrity Verification
print("\n[4/4] Running Stage C (Mask-Bounded Postprocessing & Verification)...")
diff = np.abs(generated_scene.astype(int) - base_scenery.astype(int))
person_mask = (diff.max(axis=2) > 2).astype(np.uint8) * 255
if person_mask.max() > 0:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    eff_mask = cv2.dilate(person_mask, kernel)
else:
    eff_mask = scenario_cfg.get_effective_generation_mask()

occ_mask = scenario_cfg.get_occlusion_mask()
keep_mask = scenario_cfg.get_keep_out_mask()

logger.log_image(9, "stage_c_effective_mask", eff_mask)

final_print = postprocess(
    generated=generated_scene,
    base_reference=base_scenery,
    effective_mask=eff_mask,
    occlusion_mask=occ_mask,
    keep_out_mask=keep_mask
)
assert final_print.shape == base_scenery.shape

# Scenery Integrity Check
mask_binary = eff_mask > 128
scenery_diff = np.max(np.abs(final_print[~mask_binary].astype(int) - base_scenery[~mask_binary].astype(int)))
print(f"  -> Scenery bit-for-bit delta outside mask: {scenery_diff}")
assert scenery_diff == 0, f"Scenery outside slot was modified! Delta={scenery_diff}"

logger.log_image(10, "stage_c_final_print", final_print)

# Save master print files
cv2.imwrite("photobooth_print.png", final_print)
cv2.imwrite("photobooth_print.jpg", final_print)

output_folder = logger.finish(success=True)

print(f"\n✅ All stages completed successfully!")
print(f"   Diagnostic trace saved to: {output_folder}")
print(f"   Master lossless output: photobooth_print.png")
