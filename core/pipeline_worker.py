from typing import Optional, Dict, Any, List
import os
import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from core.interfaces import BaseGenerator
from core.packages import IdentityPackage, IdentityRejectionException
from core.stage_a import IdentityReferenceStage
from core.scenario import ScenarioConfig
from core.stage_logger import StageLogger
from core.postprocess import postprocess


class PipelineWorker(QThread):
    """
    Asynchronous QThread executing the end-to-end 3-Stage Photobooth Pipeline:
    Stage A (Identity Reference) -> Stage B (Zoomed Inpainting) -> Stage C (Bounded Postprocessing).
    Records intermediate artifacts to output/<timestamp>/ for full observability.
    """

    # Signals
    step_progress = Signal(str, float)  # (description, 0.0 - 1.0)
    finished = Signal(object)           # np.ndarray BGR result
    error = Signal(str)                 # error message

    def __init__(
        self,
        input_frame: np.ndarray,
        base_image: np.ndarray,
        scenario_config_path: str,
        generator: BaseGenerator,
        manual_gender: Optional[str] = None,
        parent=None
    ):
        super().__init__(parent)
        self.input_frame = input_frame.copy()
        self.base_image = base_image.copy()
        self.scenario_config_path = scenario_config_path
        self.generator = generator
        self.manual_gender = manual_gender

        # Load scenario configuration
        self.scenario_cfg = ScenarioConfig(scenario_config_path)
        # Pre-initialize Stage A (BiRefNet + InsightFace)
        self.stage_a = IdentityReferenceStage()

    def run(self):
        logger = StageLogger()
        try:
            # Step 1: Log raw input frame
            logger.log_image(1, "input_frame", self.input_frame)

            # Stage A: Identity Reference Pipeline
            self.step_progress.emit("Extracting clean identity reference (Stage A)...", 0.15)
            # Evaluate frame as single-frame burst or burst list
            identity_pkg: IdentityPackage = self.stage_a.process_burst(
                frames=[self.input_frame],
                manual_gender_override=self.manual_gender,
                debug_dir=None
            )

            # Log Stage A outputs into timestamped diagnostic folder
            _, alpha = self.stage_a.segmentor.segment(self.input_frame)
            logger.log_image(2, "stage_a_birefnet_matte", alpha)

            neutral_gray = np.ones_like(self.input_frame) * 128
            a3 = np.stack([alpha if alpha.ndim == 2 else alpha[:, :, 0]] * 3, axis=-1)
            if a3.dtype != np.float32:
                a3 = a3.astype(np.float32) / 255.0
            neutral_comp = (self.input_frame.astype(np.float32) * a3 + neutral_gray * (1.0 - a3)).astype(np.uint8)
            logger.log_image(3, "stage_a_neutral_gray", neutral_comp)
            logger.log_image(4, "stage_a_clean_portrait", identity_pkg.clean_portrait)

            logger.log_metric("detected_gender", identity_pkg.gender)
            logger.log_metric("gender_confidence", identity_pkg.gender_confidence)
            logger.log_metric("quality_metrics", identity_pkg.quality_metrics)

            # Stage B: Prompt Resolution from Scenario Config
            self.step_progress.emit("Resolving historical wardrobe & posture...", 0.35)
            wardrobe_key = "lady" if identity_pkg.gender == "F" else "gentleman"
            wardrobe = self.scenario_cfg.wardrobe.get(wardrobe_key, {})

            pos_parts = [
                self.scenario_cfg.posture,
                wardrobe.get("positive", ""),
                self.scenario_cfg.data.get("era", {}).get("style", "archival silver gelatin photograph")
            ]
            pos_prompt = ", ".join([p.strip() for p in pos_parts if p.strip()])

            neg_parts = [
                self.scenario_cfg.negative_posture,
                wardrobe.get("negative", ""),
                self.scenario_cfg.negative_artifacts
            ]
            neg_prompt = ", ".join([p.strip() for p in neg_parts if p.strip()])

            logger.log_metric("prompt_positive", pos_prompt)
            logger.log_metric("prompt_negative", neg_prompt)

            # Stage B: Zoomed Attire Synthesis & Face Integration
            self.step_progress.emit("Synthesizing period attire in zoomed window (Stage B)...", 0.45)

            def _on_step(cur_step: int, total_steps: int):
                pct = 0.45 + (cur_step / total_steps) * 0.35
                self.step_progress.emit(
                    f"Synthesizing period attire (step {cur_step}/{total_steps})...",
                    round(pct, 2)
                )

            # Generate via zoomed window generator
            generated_scene = self.generator.generate(
                base_img=self.base_image,
                identity_pkg=identity_pkg,
                scenario_cfg=self.scenario_cfg,
                prompt_positive=pos_prompt,
                prompt_negative=neg_prompt,
                step_callback=_on_step,
                stage_logger=logger
            )

            # Stage C: Mask-Bounded Postprocessing & Historical Grading
            self.step_progress.emit("Archival tone transfer & film grain grading (Stage C)...", 0.85)
            
            # Compute person silhouette mask (difference between generated_scene and base_image)
            diff = np.abs(generated_scene.astype(int) - self.base_image.astype(int))
            person_mask = (diff.max(axis=2) > 2).astype(np.uint8) * 255
            if person_mask.max() > 0:
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
                eff_mask = cv2.dilate(person_mask, kernel)
            else:
                eff_mask = self.scenario_cfg.get_effective_generation_mask()

            occ_mask = self.scenario_cfg.get_occlusion_mask()
            keep_mask = self.scenario_cfg.get_keep_out_mask()

            logger.log_image(9, "stage_c_effective_mask", eff_mask)

            final_composite = postprocess(
                generated=generated_scene,
                base_reference=self.base_image,
                effective_mask=eff_mask,
                occlusion_mask=occ_mask,
                keep_out_mask=keep_mask
            )

            logger.log_image(10, "stage_c_final_print", final_composite)

            # Export master prints
            master_png = "photobooth_print.png"
            cv2.imwrite(master_png, final_composite)
            cv2.imwrite("photobooth_print.jpg", final_composite)
            print(f"[PipelineWorker] Saved master lossless print to {master_png}")

            logger.finish(success=True)
            self.step_progress.emit("Completed!", 1.0)
            self.finished.emit(final_composite)

        except IdentityRejectionException as rej_err:
            print(f"[PipelineWorker] Stage A rejection: {rej_err.message}")
            logger.finish(success=False, error=rej_err.message)
            self.error.emit(f"Photo rejected: {rej_err.message}. Please retake.")
        except Exception as e:
            import traceback
            traceback.print_exc()
            logger.finish(success=False, error=str(e))
            self.error.emit(str(e))
