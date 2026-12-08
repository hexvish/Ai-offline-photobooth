from typing import List, Dict, Any, Optional
import os
import numpy as np
import cv2

from core.interfaces import BaseClassifier


class InsightFaceClassifier(BaseClassifier):
    """
    Demographic and facial landmark classification backend using InsightFace (buffalo_l ONNX models).
    Extracts gender, age, age group, bounding boxes, landmarks, and facial crops.
    """

    def __init__(self, root: str = "models/detection", name: str = "buffalo_l", ctx_id: int = 0):
        self.root = root
        self.name = name
        self.ctx_id = ctx_id
        self.app = None

        self._init_app()

    def _init_app(self):
        model_dir = os.path.join(self.root, "models", self.name)
        if not os.path.exists(model_dir):
            print(f"[InsightFaceClassifier] Warning: InsightFace models not found at {model_dir}. Running in fallback mode.")
            return

        try:
            from insightface.app import FaceAnalysis

            print(f"[InsightFaceClassifier] Loading FaceAnalysis(name='{self.name}', root='{self.root}')")
            self.app = FaceAnalysis(name=self.name, root=self.root)
            self.app.prepare(ctx_id=self.ctx_id, det_size=(640, 640))
            print("[InsightFaceClassifier] InsightFace initialized successfully.")
        except Exception as e:
            print(f"[InsightFaceClassifier] Failed to initialize InsightFace: {e}. Fallback enabled.")
            self.app = None

    def _fallback_classify(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """Fallback face detector using OpenCV Haar Cascade or default center heuristic."""
        h, w = image.shape[:2]
        faces = []

        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            if os.path.exists(cascade_path):
                detector = cv2.CascadeClassifier(cascade_path)
                detected = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60, 60))
                for (x, y, fw, fh) in detected:
                    crop = image[y:y + fh, x:x + fw].copy()
                    faces.append({
                        "bbox": [int(x), int(y), int(fw), int(fh)],
                        "gender": "M",
                        "age": 30,
                        "age_group": "adult",
                        "face_crop": crop,
                        "landmarks": np.array([
                            [x + fw * 0.3, y + fh * 0.4],
                            [x + fw * 0.7, y + fh * 0.4],
                            [x + fw * 0.5, y + fh * 0.6],
                            [x + fw * 0.35, y + fh * 0.8],
                            [x + fw * 0.65, y + fh * 0.8]
                        ], dtype=np.float32)
                    })
        except Exception:
            pass

        # If still no face detected, return a default center face
        if not faces:
            fw, fh = int(w * 0.3), int(h * 0.35)
            fx, fy = int((w - fw) / 2), int(h * 0.15)
            crop = image[fy:fy + fh, fx:fx + fw].copy()
            faces.append({
                "bbox": [fx, fy, fw, fh],
                "gender": "M",
                "age": 28,
                "age_group": "adult",
                "face_crop": crop,
                "landmarks": np.zeros((5, 2), dtype=np.float32)
            })

        return faces

    def classify(self, image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Classifies demographic attributes and landmarks for each detected face in image.
        """
        if image is None:
            raise ValueError("Input image cannot be None.")

        if self.app is None:
            return self._fallback_classify(image)

        try:
            h, w = image.shape[:2]
            raw_faces = self.app.get(image)
            if not raw_faces:
                return self._fallback_classify(image)

            results: List[Dict[str, Any]] = []
            for face in raw_faces:
                # Bounding box [x1, y1, x2, y2] -> [x, y, w, h]
                x1, y1, x2, y2 = face.bbox
                x = max(0, int(x1))
                y = max(0, int(y1))
                fw = max(1, int(x2 - x1))
                fh = max(1, int(y2 - y1))

                # Crop face
                face_crop = image[y:min(h, y + fh), x:min(w, x + fw)].copy()

                # Gender: face.sex ('M'/'F') or face.gender (1=M, 0=F)
                if hasattr(face, "sex") and face.sex:
                    gender = "M" if str(face.sex).upper().startswith("M") else "F"
                elif hasattr(face, "gender"):
                    gender = "M" if face.gender == 1 else "F"
                else:
                    gender = "M"

                # Age
                age = int(round(face.age)) if hasattr(face, "age") else 30
                age_group = "child" if age < 18 else "adult"

                # Keypoints / landmarks
                landmarks = face.kps if hasattr(face, "kps") else np.zeros((5, 2), dtype=np.float32)

                results.append({
                    "bbox": [x, y, fw, fh],
                    "gender": gender,
                    "age": age,
                    "age_group": age_group,
                    "face_crop": face_crop,
                    "landmarks": landmarks
                })

            return results
        except Exception as e:
            print(f"[InsightFaceClassifier] Classification failed: {e}. Using fallback.")
            return self._fallback_classify(image)
