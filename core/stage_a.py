from typing import List, Dict, Any, Optional, Tuple
import os
import cv2
import numpy as np

from core.packages import IdentityPackage, IdentityRejectionException
from backends.classification.insightface_classifier import InsightFaceClassifier
from backends.segmentation.birefnet_onnx import BiRefNetSegmentor


class IdentityReferenceStage:
    """
    Stage A: Identity Reference Pipeline
    
    Responsibilities:
    1. Evaluates a burst of input frames, rejecting low-quality frames (no face, small face,
       eyes closed, strong head turn) and picking the best candidate.
    2. Extracts a salient foreground alpha matte using BiRefNet.
    3. Composites the subject onto neutral studio gray.
    4. Horizontally levels the eyes via affine rotation.
    5. Extracts a generous, hair-inclusive square crop centered on the head.
    6. Neutralizes lighting color casts and normalizes dynamic range.
    7. Computes demographic predictions with facial-hair heuristics and manual overrides.
    8. Computes an averaged, unit-normalized identity embedding from the burst.
    9. Produces a self-contained IdentityPackage for downstream generation.
    """

    def __init__(
        self,
        classifier: Optional[InsightFaceClassifier] = None,
        segmentor: Optional[BiRefNetSegmentor] = None,
        detection_root: str = "models/detection",
        segmentation_model: str = "models/segmentation/birefnet.onnx"
    ):
        self.classifier = classifier or InsightFaceClassifier(root=detection_root)
        self.segmentor = segmentor or BiRefNetSegmentor(model_path=segmentation_model)

        self.model_versions = {
            "segmentor": "BiRefNet-ONNX-244",
            "classifier": "InsightFace-buffalo_l",
            "embedding_encoder": "insightface/buffalo_l/w600k_r50"
        }

    def _calculate_eye_aspect_ratio(self, lmk106: np.ndarray) -> Tuple[float, float]:
        """
        Calculates Eye Aspect Ratio (EAR) for left and right eyes using InsightFace 106-point landmarks.
        Left eye indices: corners (33, 39), vertical pairs (36, 40), (37, 41)
        Right eye indices: corners (87, 93), vertical pairs (90, 94), (89, 95)
        """
        # Left eye
        corner_l = max(np.linalg.norm(lmk106[33] - lmk106[39]), 1e-4)
        v1_l = np.linalg.norm(lmk106[36] - lmk106[40])
        v2_l = np.linalg.norm(lmk106[37] - lmk106[41])
        ear_left = float((v1_l + v2_l) / (2.0 * corner_l))

        # Right eye
        corner_r = max(np.linalg.norm(lmk106[87] - lmk106[93]), 1e-4)
        v1_r = np.linalg.norm(lmk106[90] - lmk106[94])
        v2_r = np.linalg.norm(lmk106[89] - lmk106[95])
        ear_right = float((v1_r + v2_r) / (2.0 * corner_r))

        return ear_left, ear_right

    def _calculate_laplacian_sharpness(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> float:
        """Calculates sharpness (Laplacian variance) inside the face region."""
        h, w = image.shape[:2]
        x, y, fw, fh = bbox
        x1 = max(0, x); y1 = max(0, y)
        x2 = min(w, x + fw); y2 = min(h, y + fh)
        if x2 <= x1 or y2 <= y1:
            return 0.0
        face_roi = image[y1:y2, x1:x2]
        gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(lap.var())

    def _detect_facial_hair(self, image: np.ndarray, face_info: Any) -> bool:
        """
        Heuristic check for mustache/beard to prevent curly/long hair from misclassifying male as female.
        Compares the luminance and texture of the upper forehead vs. the lower jaw/chin region.
        """
        try:
            h, w = image.shape[:2]
            kps = face_info.kps if hasattr(face_info, "kps") else None
            if kps is None or len(kps) < 5:
                return False

            # Nose (kps[2]) and mouth midpoint
            nose_y = int(kps[2][1])
            mouth_y = int((kps[3][1] + kps[4][1]) / 2.0)
            chin_y = min(h - 1, mouth_y + (mouth_y - nose_y))

            x1 = max(0, int(kps[3][0] - 15))
            x2 = min(w - 1, int(kps[4][0] + 15))
            y1 = max(0, mouth_y - 5)
            y2 = min(h - 1, chin_y)

            if x2 <= x1 or y2 <= y1:
                return False

            jaw_roi = image[y1:y2, x1:x2]
            gray_jaw = cv2.cvtColor(jaw_roi, cv2.COLOR_BGR2GRAY)

            # Forehead sample above eye line
            eye_y = int((kps[0][1] + kps[1][1]) / 2.0)
            f_y1 = max(0, eye_y - int(abs(mouth_y - eye_y) * 0.7))
            f_y2 = max(0, eye_y - 5)
            if f_y2 <= f_y1:
                return False
            forehead_roi = image[f_y1:f_y2, x1:x2]
            gray_forehead = cv2.cvtColor(forehead_roi, cv2.COLOR_BGR2GRAY)

            mean_forehead = float(np.mean(gray_forehead))
            mean_jaw = float(np.mean(gray_jaw))

            # Dense beard/mustache significantly darkens the lower face relative to forehead
            darkness_ratio = (mean_forehead - mean_jaw) / max(mean_forehead, 1.0)
            jaw_std = float(np.std(gray_jaw))

            return darkness_ratio > 0.16 and jaw_std > 20.0
        except Exception:
            return False

    def evaluate_burst(
        self,
        frames: List[np.ndarray],
        min_face_size: int = 60,
        max_yaw: float = 25.0,
        max_pitch: float = 20.0,
        min_ear: float = 0.16
    ) -> Tuple[int, List[Dict[str, Any]]]:
        """
        Analyzes all frames in the burst. Filters out invalid candidates,
        computes composite quality scores, and identifies the best frame index.
        """
        if not frames:
            raise IdentityRejectionException("no_frames", "Burst contains zero frames.")

        candidates: List[Dict[str, Any]] = []
        failure_reasons = []

        for idx, frame in enumerate(frames):
            faces = self.classifier.app.get(frame) if self.classifier.app else []
            if not faces:
                failure_reasons.append(f"Frame {idx}: No face detected.")
                continue

            # Pick dominant face in frame
            faces = sorted(faces, key=lambda f: (f.bbox[2]-f.bbox[0])*(f.bbox[3]-f.bbox[1]), reverse=True)
            dominant = faces[0]

            x1, y1, x2, y2 = dominant.bbox
            fw = int(x2 - x1)
            fh = int(y2 - y1)
            bbox = (int(x1), int(y1), fw, fh)

            # Check 1: Face size
            if fw < min_face_size or fh < min_face_size:
                failure_reasons.append(f"Frame {idx}: Face too small ({fw}x{fh} < {min_face_size}px).")
                continue

            # Check 2: Head pose (yaw, pitch)
            pose = getattr(dominant, "pose", [0.0, 0.0, 0.0])
            pitch, yaw, roll = float(pose[0]), float(pose[1]), float(pose[2])
            if abs(yaw) > max_yaw:
                failure_reasons.append(f"Frame {idx}: Strong head turn (yaw={yaw:.1f}° > {max_yaw}°).")
                continue
            if abs(pitch) > max_pitch:
                failure_reasons.append(f"Frame {idx}: Strong vertical tilt (pitch={pitch:.1f}° > {max_pitch}°).")
                continue

            # Check 3: Eye openness (EAR)
            lmk106 = getattr(dominant, "landmark_2d_106", None)
            if lmk106 is not None:
                ear_l, ear_r = self._calculate_eye_aspect_ratio(lmk106)
                if ear_l < min_ear and ear_r < min_ear:
                    failure_reasons.append(f"Frame {idx}: Eyes closed (EAR left={ear_l:.2f}, right={ear_r:.2f} < {min_ear}).")
                    continue
            else:
                ear_l, ear_r = 0.3, 0.3

            # Check 4: Sharpness
            sharpness = self._calculate_laplacian_sharpness(frame, bbox)

            # Composite quality score
            det_score = float(dominant.det_score)
            pose_penalty = 1.0 - (abs(yaw)/max_yaw * 0.5 + abs(pitch)/max_pitch * 0.5)
            norm_sharpness = min(1.0, sharpness / 400.0)
            composite_score = det_score * 0.30 + norm_sharpness * 0.45 + pose_penalty * 0.25

            candidates.append({
                "frame_idx": idx,
                "face": dominant,
                "bbox": bbox,
                "sharpness": sharpness,
                "pose": (pitch, yaw, roll),
                "ear": (ear_l, ear_r),
                "det_score": det_score,
                "composite_score": composite_score,
                "embedding": dominant.normed_embedding if hasattr(dominant, "normed_embedding") else None
            })

        if not candidates:
            summary_msg = "All burst frames rejected: " + "; ".join(failure_reasons[:3])
            raise IdentityRejectionException("quality_rejection", summary_msg, {"reasons": failure_reasons})

        # Sort descending by composite score
        candidates = sorted(candidates, key=lambda c: c["composite_score"], reverse=True)
        best_idx = candidates[0]["frame_idx"]
        return best_idx, candidates

    def _level_eyes(
        self,
        image: np.ndarray,
        alpha: np.ndarray,
        left_eye: np.ndarray,
        right_eye: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Applies affine rotation around the eye midpoint so the inter-eye line is perfectly horizontal.
        Returns rotated image, rotated alpha, rotated eye midpoint, and the rotation angle (degrees).
        """
        h, w = image.shape[:2]
        dx = float(right_eye[0] - left_eye[0])
        dy = float(right_eye[1] - left_eye[1])
        angle = float(np.degrees(np.arctan2(dy, dx)))

        midpoint = (float((left_eye[0] + right_eye[0]) / 2.0), float((left_eye[1] + right_eye[1]) / 2.0))

        # Rotation matrix around eye midpoint
        rot_mat = cv2.getRotationMatrix2D(midpoint, angle, 1.0)

        rot_image = cv2.warpAffine(image, rot_mat, (w, h), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(128, 128, 128))
        rot_alpha = cv2.warpAffine(alpha, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        return rot_image, rot_alpha, np.array(midpoint), angle

    def _hair_inclusive_square_crop(
        self,
        image: np.ndarray,
        alpha: np.ndarray,
        eye_midpoint: np.ndarray,
        face_w: int,
        face_h: int,
        target_size: int = 512
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Crops a generous square window enclosing the face, ears, beard, and full curly hair volume.
        Pads symmetrically with neutral studio gray (128) if the crop crosses boundaries.
        """
        h, w = image.shape[:2]
        mx, my = float(eye_midpoint[0]), float(eye_midpoint[1])

        # Generous square dimension: 2.3x the larger face dimension
        crop_side = int(round(max(face_w, face_h) * 2.3))

        # Center vertically slightly above eye midpoint to provide ample curly hair headroom
        cx = int(round(mx))
        cy = int(round(my + face_h * 0.12))

        half_side = crop_side // 2
        x1 = cx - half_side
        y1 = cy - half_side
        x2 = x1 + crop_side
        y2 = y1 + crop_side

        pad_left = max(0, -x1)
        pad_top = max(0, -y1)
        pad_right = max(0, x2 - w)
        pad_bottom = max(0, y2 - h)

        if any([pad_left, pad_top, pad_right, pad_bottom]):
            padded_img = cv2.copyMakeBorder(
                image, pad_top, pad_bottom, pad_left, pad_right,
                borderType=cv2.BORDER_CONSTANT, value=(128, 128, 128)
            )
            padded_alpha = cv2.copyMakeBorder(
                alpha, pad_top, pad_bottom, pad_left, pad_right,
                borderType=cv2.BORDER_CONSTANT, value=0.0
            )
        else:
            padded_img = image
            padded_alpha = alpha

        px1 = x1 + pad_left
        py1 = y1 + pad_top
        px2 = px1 + crop_side
        py2 = py1 + crop_side

        crop_bgr = padded_img[py1:py2, px1:px2]
        crop_alpha = padded_alpha[py1:py2, px1:px2]

        crop_512 = cv2.resize(crop_bgr, (target_size, target_size), interpolation=cv2.INTER_LANCZOS4)
        alpha_512 = cv2.resize(crop_alpha, (target_size, target_size), interpolation=cv2.INTER_LINEAR)

        return crop_512, alpha_512

    def _neutralize_lighting(
        self,
        portrait_512: np.ndarray,
        alpha_512: np.ndarray
    ) -> np.ndarray:
        """
        Removes strong colored room lighting casts (Gray-world white balance on foreground subject)
        and normalizes dynamic range to prevent crushed shadows in dark webcam environments.
        Leaves neutral studio gray background unaffected.
        """
        output = portrait_512.copy().astype(np.float32)
        fg_mask = alpha_512 > 0.4

        if np.count_nonzero(fg_mask) > 100:
            # Channel-wise mean on foreground
            b_mean = float(np.mean(output[:, :, 0][fg_mask]))
            g_mean = float(np.mean(output[:, :, 1][fg_mask]))
            r_mean = float(np.mean(output[:, :, 2][fg_mask]))
            gray_target = (b_mean + g_mean + r_mean) / 3.0

            # White balance gains
            kb = gray_target / max(b_mean, 1.0)
            kg = gray_target / max(g_mean, 1.0)
            kr = gray_target / max(r_mean, 1.0)

            # Dampen gains toward 1.0 to prevent unnatural oversaturation
            damp = 0.65
            kb = 1.0 + (kb - 1.0) * damp
            kg = 1.0 + (kg - 1.0) * damp
            kr = 1.0 + (kr - 1.0) * damp

            output[:, :, 0][fg_mask] = np.clip(output[:, :, 0][fg_mask] * kb, 0, 255)
            output[:, :, 1][fg_mask] = np.clip(output[:, :, 1][fg_mask] * kg, 0, 255)
            output[:, :, 2][fg_mask] = np.clip(output[:, :, 2][fg_mask] * kr, 0, 255)

            # Prevent crushed dark-room shadows (lift floor slightly on foreground)
            gray_fg = cv2.cvtColor(output.astype(np.uint8), cv2.COLOR_BGR2GRAY)[fg_mask]
            p2 = float(np.percentile(gray_fg, 2))
            if p2 < 25.0:
                lift = 25.0 - p2
                for c in range(3):
                    output[:, :, c][fg_mask] = np.clip(output[:, :, c][fg_mask] + lift, 0, 255)

        # Composite cleanly back onto neutral gray background (128, 128, 128)
        a3 = np.stack([alpha_512] * 3, axis=-1)
        bg = np.ones_like(output) * 128.0
        final = np.clip(output * a3 + bg * (1.0 - a3), 0, 255).astype(np.uint8)
        return final

    def process_burst(
        self,
        frames: List[np.ndarray],
        manual_gender_override: Optional[str] = None,
        debug_dir: Optional[str] = "debug"
    ) -> IdentityPackage:
        """
        Executes complete Stage A processing on the input burst of frames.
        Returns a validated IdentityPackage and saves intermediate debug dumps.
        """
        # 1. Evaluate burst and pick best frame
        best_idx, candidates = self.evaluate_burst(frames)
        best_candidate = candidates[0]
        best_frame = frames[best_idx].copy()
        dominant_face = best_candidate["face"]
        fw, fh = best_candidate["bbox"][2], best_candidate["bbox"][3]

        # 2. Extract BiRefNet continuous alpha matte
        _, alpha = self.segmentor.segment(best_frame)
        if alpha.dtype == np.uint8:
            alpha_f32 = alpha.astype(np.float32) / 255.0
        else:
            alpha_f32 = np.clip(alpha, 0.0, 1.0).astype(np.float32)

        # Composite onto neutral gray
        neutral_gray = np.ones_like(best_frame) * 128
        a3 = np.stack([alpha_f32] * 3, axis=-1)
        neutral_comp = (best_frame.astype(np.float32) * a3 + neutral_gray * (1.0 - a3)).astype(np.uint8)

        # 3. Eye Leveling
        kps = dominant_face.kps
        left_eye, right_eye = kps[0], kps[1]
        leveled_img, leveled_alpha, eye_midpoint, rot_angle = self._level_eyes(
            neutral_comp, alpha_f32, left_eye, right_eye
        )

        # 4. Hair-inclusive square crop
        crop_512, alpha_512 = self._hair_inclusive_square_crop(
            leveled_img, leveled_alpha, eye_midpoint, fw, fh, target_size=512
        )

        # 5. Lighting neutralization
        clean_portrait = self._neutralize_lighting(crop_512, alpha_512)

        # Convert to archival silver gelatin monochrome matching historical scene
        gray_portrait = cv2.cvtColor(clean_portrait, cv2.COLOR_BGR2GRAY)
        clean_portrait_mono = cv2.cvtColor(gray_portrait, cv2.COLOR_GRAY2BGR)

        # 6. Demographic classification: trust InsightFace Buffalo_L (0=F, 1=M)
        gender = "M" if dominant_face.gender == 1 else "F"
        gender_conf = float(getattr(dominant_face, "sex_score", None) or 0.95)
        has_facial_hair = False
        if gender == "M":
            has_facial_hair = self._detect_facial_hair(best_frame, dominant_face)

        # Manual override fallback if provided
        if manual_gender_override:
            override_clean = manual_gender_override.strip().lower()
            if "gentleman" in override_clean or override_clean == "m":
                gender = "M"
                gender_conf = 1.0
            elif "lady" in override_clean or override_clean == "f":
                gender = "F"
                gender_conf = 1.0

        # 7. Averaged normalized ArcFace identity embedding across all valid candidates
        embeddings = [c["embedding"] for c in candidates if c["embedding"] is not None]
        if embeddings:
            avg_emb = np.mean(embeddings, axis=0)
            norm = np.linalg.norm(avg_emb)
            normed_embedding = (avg_emb / max(norm, 1e-6)).astype(np.float32)
        else:
            normed_embedding = np.zeros(512, dtype=np.float32)

        # 8. Package metrics
        quality_metrics = {
            "sharpness": best_candidate["sharpness"],
            "pose_pitch": best_candidate["pose"][0],
            "pose_yaw": best_candidate["pose"][1],
            "pose_roll": best_candidate["pose"][2],
            "eye_aspect_ratio_left": best_candidate["ear"][0],
            "eye_aspect_ratio_right": best_candidate["ear"][1],
            "eye_leveling_angle": rot_angle,
            "has_facial_hair": has_facial_hair,
            "best_frame_score": best_candidate["composite_score"],
            "valid_candidates_count": len(candidates)
        }

        # 9. Dump debug images
        if debug_dir:
            os.makedirs(debug_dir, exist_ok=True)
            # Burst pick with annotation
            vis_pick = best_frame.copy()
            bx, by, bfw, bfh = best_candidate["bbox"]
            cv2.rectangle(vis_pick, (bx, by), (bx + bfw, by + bfh), (0, 255, 0), 2)
            cv2.circle(vis_pick, (int(left_eye[0]), int(left_eye[1])), 4, (0, 255, 255), -1)
            cv2.circle(vis_pick, (int(right_eye[0]), int(right_eye[1])), 4, (0, 255, 255), -1)
            cv2.putText(vis_pick, f"Frame {best_idx} (Score: {best_candidate['composite_score']:.2f})", (bx, by - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            cv2.imwrite(os.path.join(debug_dir, "stage_a_01_burst_pick.png"), vis_pick)
            cv2.imwrite(os.path.join(debug_dir, "stage_a_02_birefnet_matte.png"), (alpha_f32 * 255).astype(np.uint8))
            cv2.imwrite(os.path.join(debug_dir, "stage_a_03_neutral_gray_composite.png"), neutral_comp)
            cv2.imwrite(os.path.join(debug_dir, "stage_a_04_leveled_and_cropped.png"), crop_512)
            cv2.imwrite(os.path.join(debug_dir, "stage_a_05_clean_reference_portrait.png"), clean_portrait_mono)

        return IdentityPackage(
            clean_portrait=clean_portrait_mono,
            identity_embedding=normed_embedding,
            encoder_name=self.model_versions["embedding_encoder"],
            gender=gender,
            gender_confidence=gender_conf,
            quality_metrics=quality_metrics,
            model_versions=self.model_versions,
            best_frame_idx=best_idx,
            total_burst_frames=len(frames),
            face_bbox=best_candidate["bbox"],
            portrait_alpha=alpha_512
        )

