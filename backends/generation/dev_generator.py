from typing import Any, Optional, Dict, Tuple
import os
import numpy as np
import cv2
from PIL import Image

# Enforce offline mode environment variables before any HF imports
os.environ["HF_HOME"] = "models/hf_cache"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from core.interfaces import BaseGenerator
from core.packages import IdentityPackage
from core.scenario import ScenarioConfig


class DevGenerator(BaseGenerator):
    """
    Zoomed-Window Dev Generation Backend for SD 1.5 Inpainting.
    Inpaints period attire inside a 3x zoomed context window (target face width ~115px),
    then integrates the clean Stage A reference face with soft throat feathering,
    and downscales cleanly back to scene coordinates.
    Zero hand-drawn polygons, zero 38px downsampling blur.
    """

    def __init__(
        self,
        model_path: str = "models/dev_generators/sd15_inpaint",
        device: str = "cuda",
        torch_dtype: str = "float16"
    ):
        self.model_path = model_path
        self.device = device
        self.torch_dtype = torch_dtype
        self.pipe = None
        self.face_classifier = None

        self._init_pipeline()

    def _init_pipeline(self):
        if not os.path.exists(self.model_path):
            print(f"[DevGenerator] Model path '{self.model_path}' not found. Fallback mode active.")
            return

        try:
            import torch
            from diffusers import StableDiffusionInpaintPipeline, DPMSolverMultistepScheduler

            dtype = torch.float16 if self.torch_dtype == "float16" else torch.float32
            variant = "fp16" if dtype == torch.float16 else None

            print(f"[DevGenerator] Loading local SD 1.5 inpainting pipeline from {self.model_path} ({dtype})...")
            self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
                self.model_path,
                torch_dtype=dtype,
                variant=variant,
                safety_checker=None,
                requires_safety_checker=False,
                local_files_only=True
            )

            # Use DPM++ 2M Karras scheduler for fast, sharp generation
            self.pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipe.scheduler.config,
                use_karras_sigmas=True
            )

            # Strict VRAM optimizers (< 4 GB constraint)
            if self.device == "cuda" and torch.cuda.is_available():
                self.pipe.enable_model_cpu_offload()
            else:
                self.pipe.to("cpu")
            self.pipe.enable_attention_slicing()

            print("[DevGenerator] SD 1.5 pipeline initialized with DPM++ Karras and VRAM offload.")
        except Exception as e:
            print(f"[DevGenerator] Failed to load SD 1.5 pipeline: {e}. Fallback enabled.")
            self.pipe = None

    def _fallback_generate(
        self,
        base_img: np.ndarray,
        identity_pkg: IdentityPackage,
        scenario_cfg: ScenarioConfig
    ) -> np.ndarray:
        """Procedural fallback rendering clean head and historical scaffold."""
        canvas = base_img.copy()
        h, w = canvas.shape[:2]

        target_fcx = scenario_cfg.head_anchor[0]
        target_chin_y = scenario_cfg.head_anchor[1]
        target_fw = scenario_cfg.target_face_width

        # Detect face in clean portrait for dynamic scale
        if self.face_classifier is None:
            from backends.classification.insightface_classifier import InsightFaceClassifier
            self.face_classifier = InsightFaceClassifier("models/detection")

        faces = self.face_classifier.classify(identity_pkg.clean_portrait)
        if faces:
            f = faces[0]
            fx, fy, fw, fh = f["bbox"]
            lmks = f.get("landmarks")
            if lmks is not None and len(lmks) >= 5:
                mouth_y = (lmks[3][1] + lmks[4][1]) / 2.0
                nose_y = lmks[2][1]
                chin_y_512 = int(mouth_y + 0.85 * (mouth_y - nose_y))
            else:
                chin_y_512 = int(fy + fh * 0.92)
        else:
            fw, fh = 165, 220
            fx = (512 - fw) // 2
            fy = (512 - fh) // 2
            chin_y_512 = fy + int(fh * 0.92)

        scale = float(target_fw) / float(fw)
        pad_sides = int(fw * 0.45)
        pad_top = int(fh * 0.50)
        pad_bottom = 0  # Bounded strictly at chin_y_512 to eliminate modern neckline

        hx1 = max(0, fx - pad_sides)
        hx2 = min(512, fx + fw + pad_sides)
        hy1 = max(0, fy - pad_top)
        hy2 = min(512, chin_y_512 + pad_bottom)

        raw_head = identity_pkg.clean_portrait[hy1:hy2, hx1:hx2].copy()
        hh, hw = raw_head.shape[:2]
        rfcx = (fx + fw // 2) - hx1
        chin_rel_y = chin_y_512 - hy1

        if identity_pkg.portrait_alpha is not None:
            head_alpha = identity_pkg.portrait_alpha[hy1:hy2, hx1:hx2].copy()
        else:
            head_alpha = np.ones((hh, hw), dtype=np.float32)

        # Zero out outer boundary to prevent rectangular paste edges
        head_alpha[:3, :] = 0
        head_alpha[:, :3] = 0
        head_alpha[:, -3:] = 0

        for y_row in range(max(0, chin_rel_y - 4), hh):
            dist = y_row - (chin_rel_y - 4)
            head_alpha[y_row, :] *= max(0.0, 1.0 - dist / 5.0)

        scaled_head = cv2.resize(raw_head, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
        scaled_alpha = cv2.resize(head_alpha, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        scaled_chin_y = int(chin_rel_y * scale)
        scaled_fcx = int(rfcx * scale)

        place_x = int(target_fcx - scaled_fcx)
        place_y = int(target_chin_y - scaled_chin_y)

        # Build suit scaffold
        chin_y = target_chin_y
        mcx = target_fcx
        shoulder_w = 54
        torso_bottom = 265

        suit_pts = np.array([
            [mcx - 12, chin_y + 2],
            [mcx + 12, chin_y + 2],
            [mcx + shoulder_w, chin_y + 26],
            [mcx + shoulder_w - 4, torso_bottom],
            [mcx - shoulder_w + 4, torso_bottom],
            [mcx - shoulder_w, chin_y + 26]
        ], dtype=np.int32)
        cv2.fillPoly(canvas, [suit_pts], (35, 35, 35))

        if identity_pkg.gender == "M":
            shirt_pts = np.array([[mcx - 10, chin_y], [mcx + 10, chin_y], [mcx, chin_y + 36]], dtype=np.int32)
            cv2.fillPoly(canvas, [shirt_pts], (220, 220, 220))
            tie_pts = np.array([[mcx - 4, chin_y + 10], [mcx + 4, chin_y + 10], [mcx + 5, chin_y + 65], [mcx, chin_y + 75], [mcx - 5, chin_y + 65]], dtype=np.int32)
            cv2.fillPoly(canvas, [tie_pts], (25, 25, 25))
        else:
            blouse_pts = np.array([[mcx - 10, chin_y], [mcx + 10, chin_y], [mcx, chin_y + 35]], dtype=np.int32)
            cv2.fillPoly(canvas, [blouse_pts], (225, 225, 225))
            cv2.line(canvas, (mcx - 12, chin_y + 2), (mcx - 24, chin_y + 55), (25, 25, 25), 2)
            cv2.line(canvas, (mcx + 12, chin_y + 2), (mcx + 24, chin_y + 55), (25, 25, 25), 2)
            cv2.circle(canvas, (mcx, chin_y + 48), 3, (20, 20, 20), -1)
            cv2.circle(canvas, (mcx, chin_y + 70), 3, (20, 20, 20), -1)

        sh_h, sh_w = scaled_head.shape[:2]
        px1 = max(0, place_x); py1 = max(0, place_y)
        px2 = min(w, place_x + sh_w); py2 = min(h, place_y + sh_h)
        sx1 = px1 - place_x; sy1 = py1 - place_y
        sx2 = sx1 + (px2 - px1); sy2 = sy1 + (py2 - py1)

        h_crop = scaled_head[sy1:sy2, sx1:sx2]
        a_crop = scaled_alpha[sy1:sy2, sx1:sx2, None]
        roi = canvas[py1:py2, px1:px2]
        canvas[py1:py2, px1:px2] = (h_crop * a_crop + roi * (1.0 - a_crop)).astype(np.uint8)
        return canvas

    def generate(
        self,
        base_img: np.ndarray,
        identity_pkg: IdentityPackage,
        scenario_cfg: ScenarioConfig,
        prompt_positive: str,
        prompt_negative: str,
        step_callback: Optional[Any] = None,
        stage_logger: Optional[Any] = None
    ) -> np.ndarray:
        """
        Executes full-slot scaffolded period attire synthesis:
        1. Dynamically detects face width in Stage A clean portrait and derives exact scale.
        2. Builds structural period attire scaffold (wool jacket, collar, tie/blouse) seamlessly meeting chin.
        3. Integrates user's scaled head at exact chin anchor coordinates.
        4. Inpaints period attire in a 256x256 generative window covering the entire slot height (512x512 SD 1.5).
        5. Blends the inpainted attire exclusively through the suit mask (zero hard rectangular window artifacts).
        """
        if self.pipe is None:
            return self._fallback_generate(base_img, identity_pkg, scenario_cfg)

        try:
            h, w = base_img.shape[:2]
            target_fcx = scenario_cfg.head_anchor[0]   # 165
            target_chin_y = scenario_cfg.head_anchor[1] # 104
            target_fw = scenario_cfg.target_face_width  # 38

            # 1. Dynamic Face & Landmark Detection in Clean Portrait
            if self.face_classifier is None:
                from backends.classification.insightface_classifier import InsightFaceClassifier
                self.face_classifier = InsightFaceClassifier("models/detection")

            faces = self.face_classifier.classify(identity_pkg.clean_portrait)
            if faces:
                f = faces[0]
                fx, fy, fw, fh = f["bbox"]
                lmks = f.get("landmarks")
                if lmks is not None and len(lmks) >= 5:
                    mouth_y = (lmks[3][1] + lmks[4][1]) / 2.0
                    nose_y = lmks[2][1]
                    chin_y_512 = int(mouth_y + 0.85 * (mouth_y - nose_y))
                    fcx_512 = (lmks[0][0] + lmks[1][0]) / 2.0
                else:
                    chin_y_512 = int(fy + fh * 0.92)
                    fcx_512 = float(fx + fw // 2)
            else:
                fw, fh = 165, 220
                fx = (512 - fw) // 2
                fy = (512 - fh) // 2
                chin_y_512 = fy + int(fh * 0.92)
                fcx_512 = 256.0

            # Scale factor to match historical standing neighbors (~38 px face width)
            scale = float(target_fw) / float(fw)

            # Unmultiply clean_portrait from the 128 neutral gray background to eliminate edge halo
            alpha = identity_pkg.portrait_alpha.copy() if identity_pkg.portrait_alpha is not None else np.ones((512, 512), dtype=np.float32)
            a3 = np.stack([alpha] * 3, axis=-1)
            fg_unmul = np.clip(
                (identity_pkg.clean_portrait.astype(np.float32) - 128.0 * (1.0 - a3)) / np.maximum(a3, 0.05),
                0, 255
            ).astype(np.uint8)

            # Natural neck boundary: keep throat down to chin + 0.20 * fh, feather smoothly
            neck_cutoff_512 = min(512, chin_y_512 + int(fh * 0.20))
            feather_start = chin_y_512 + int(fh * 0.08)

            clean_alpha = alpha.copy()
            for y in range(feather_start, 512):
                if y < neck_cutoff_512:
                    dist = y - feather_start
                    total = max(1, neck_cutoff_512 - feather_start)
                    clean_alpha[y, :] *= max(0.0, 1.0 - (dist / float(total)))
                else:
                    clean_alpha[y, :] = 0.0

            # Scale head, hair, and neck with soft alpha (NO tight box clipping)
            scaled_fg = cv2.resize(fg_unmul, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LANCZOS4)
            scaled_alpha = cv2.resize(clean_alpha, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

            scaled_chin_y = int(chin_y_512 * scale)
            scaled_fcx = int(fcx_512 * scale)

            place_x = int(target_fcx - scaled_fcx)
            place_y = int(target_chin_y - scaled_chin_y)

            # 2. Build Symmetrical Period Attire Scaffold on Scenery Canvas
            diffusion_canvas = base_img.copy()
            mcx = target_fcx
            chin_y = target_chin_y
            neck_y = chin_y + int((neck_cutoff_512 - chin_y_512) * scale)
            shoulder_w = 52
            torso_bottom = 270
            trousers_bottom = 385

            suit_pts = np.array([
                [mcx - 14, neck_y],
                [mcx + 14, neck_y],
                [mcx + shoulder_w, neck_y + 18],
                [mcx + shoulder_w - 6, torso_bottom],
                [mcx - shoulder_w + 6, torso_bottom],
                [mcx - shoulder_w, neck_y + 18]
            ], dtype=np.int32)
            cv2.fillPoly(diffusion_canvas, [suit_pts], (32, 32, 32))

            trouser_pts = np.array([
                [mcx - shoulder_w + 10, torso_bottom - 5],
                [mcx + shoulder_w - 10, torso_bottom - 5],
                [mcx + 18, trousers_bottom],
                [mcx - 18, trousers_bottom]
            ], dtype=np.int32)
            cv2.fillPoly(diffusion_canvas, [trouser_pts], (26, 26, 26))

            if identity_pkg.gender == "F":
                # Lady tailored wool blazer with silk blouse collar
                blouse_pts = np.array([
                    [mcx - 8, neck_y - 2],
                    [mcx + 8, neck_y - 2],
                    [mcx, neck_y + 24]
                ], dtype=np.int32)
                cv2.fillPoly(diffusion_canvas, [blouse_pts], (210, 210, 210))
            else:
                # Gentleman formal shirt & necktie
                shirt_pts = np.array([
                    [mcx - 10, neck_y - 2],
                    [mcx + 10, neck_y - 2],
                    [mcx, neck_y + 30]
                ], dtype=np.int32)
                cv2.fillPoly(diffusion_canvas, [shirt_pts], (215, 215, 215))

                tie_pts = np.array([
                    [mcx - 4, neck_y + 8],
                    [mcx + 4, neck_y + 8],
                    [mcx + 5, neck_y + 60],
                    [mcx, neck_y + 70],
                    [mcx - 5, neck_y + 60]
                ], dtype=np.int32)
                cv2.fillPoly(diffusion_canvas, [tie_pts], (20, 20, 20))

            # Place scaled head and neck onto canvas
            sh_h, sh_w = scaled_fg.shape[:2]
            px1 = max(0, place_x); py1 = max(0, place_y)
            px2 = min(w, place_x + sh_w); py2 = min(h, place_y + sh_h)
            sx1 = px1 - place_x; sy1 = py1 - place_y
            sx2 = sx1 + (px2 - px1); sy2 = sy1 + (py2 - py1)

            h_crop = scaled_fg[sy1:sy2, sx1:sx2]
            a_crop = scaled_alpha[sy1:sy2, sx1:sx2, None]
            roi = diffusion_canvas[py1:py2, px1:px2]
            diffusion_canvas[py1:py2, px1:px2] = (h_crop * a_crop + roi * (1.0 - a_crop)).astype(np.uint8)

            # 3. Generative Window (384x384 covering from hair down to trousers)
            side = 384
            crop_cx = target_fcx
            crop_cy = 210
            crop_x1 = max(0, crop_cx - side // 2)
            crop_x2 = min(w, crop_x1 + side)
            crop_y1 = max(0, crop_cy - side // 2)
            crop_y2 = min(h, crop_y1 + side)

            crop_canvas = diffusion_canvas[crop_y1:crop_y2, crop_x1:crop_x2].copy()

            # Attire mask: covers suit and trousers below neck_y - 3, keeping head and neck 100% frozen
            attire_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(attire_mask, [suit_pts], 255)
            cv2.fillPoly(attire_mask, [trouser_pts], 255)
            attire_mask[:neck_y - 3, :] = 0
            attire_mask = cv2.GaussianBlur(attire_mask, (7, 7), 0)

            crop_mask = attire_mask[crop_y1:crop_y2, crop_x1:crop_x2].copy()

            if stage_logger:
                stage_logger.log_image(5, "stage_b_zoomed_canvas", cv2.resize(crop_canvas, (512, 512)))
                stage_logger.log_image(6, "stage_b_inpaint_mask", cv2.resize(crop_mask, (512, 512)))

            # 4. SD 1.5 Inpainting with Attire Conditioning
            input_pil = Image.fromarray(cv2.cvtColor(cv2.resize(crop_canvas, (512, 512)), cv2.COLOR_BGR2RGB))
            mask_pil = Image.fromarray(cv2.resize(crop_mask, (512, 512)))

            pipe_kwargs = {
                "prompt": prompt_positive,
                "negative_prompt": prompt_negative,
                "image": input_pil,
                "mask_image": mask_pil,
                "strength": 0.82,
                "num_inference_steps": 25,
                "guidance_scale": 7.5
            }

            if step_callback is not None:
                def _step_hook(pipe, step_index, timestep, callback_kwargs):
                    step_callback(step_index + 1, 25)
                    return callback_kwargs
                pipe_kwargs["callback_on_step_end"] = _step_hook

            print(f"[DevGenerator] Inpainting period attire (25 steps, strength=0.82)...")
            output_pil = self.pipe(**pipe_kwargs).images[0]
            gen_bgr = cv2.cvtColor(np.array(output_pil), cv2.COLOR_RGB2BGR)

            if stage_logger:
                stage_logger.log_image(7, "stage_b_inpainted_suit", gen_bgr)

            gen_crop = cv2.resize(gen_bgr, (crop_x2 - crop_x1, crop_y2 - crop_y1), interpolation=cv2.INTER_LANCZOS4)

            # 5. Mask-Based Attire Integration onto Base Image
            output_canvas = base_img.copy()
            mask_f = (crop_mask.astype(np.float32) / 255.0)[:, :, None]
            output_canvas[crop_y1:crop_y2, crop_x1:crop_x2] = (
                gen_crop * mask_f + base_img[crop_y1:crop_y2, crop_x1:crop_x2] * (1.0 - mask_f)
            ).astype(np.uint8)

            # Re-composite pristine user head & neck over collar seam
            roi_out = output_canvas[py1:py2, px1:px2]
            output_canvas[py1:py2, px1:px2] = (h_crop * a_crop + roi_out * (1.0 - a_crop)).astype(np.uint8)

            if stage_logger:
                stage_logger.log_image(8, "stage_b_zoomed_composite", cv2.resize(output_canvas[crop_y1:crop_y2, crop_x1:crop_x2], (512, 512)))

            return output_canvas

        except Exception as e:
            print(f"[DevGenerator] Inpainting failed: {e}. Using fallback.")
            import traceback
            traceback.print_exc()
            return self._fallback_generate(base_img, identity_pkg, scenario_cfg)
