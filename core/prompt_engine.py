from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import os
import yaml


@dataclass
class PromptPayload:
    slot_id: str
    bbox: List[int]        # [x, y, w, h]
    positive: str
    negative: str
    demographic: str
    face_info: Optional[Dict[str, Any]] = None


class PromptEngine:
    def __init__(self, scenario_config_path: Optional[str] = None):
        self.scenario = {}
        self.scenario_path = scenario_config_path
        if scenario_config_path:
            self.load_scenario(scenario_config_path)

    def load_scenario(self, scenario_config_path: str) -> Dict[str, Any]:
        """Loads and parses a scenario YAML configuration file."""
        if not os.path.exists(scenario_config_path):
            raise FileNotFoundError(f"Scenario configuration file not found: {scenario_config_path}")
        with open(scenario_config_path, "r", encoding="utf-8") as f:
            self.scenario = yaml.safe_load(f)
        self.scenario_path = scenario_config_path
        return self.scenario

    def classify_demographic(self, face: Dict[str, Any]) -> str:
        """Classifies detected face into demographic categories: adult_male, adult_female, child."""
        age = face.get("age", 25)
        age_group = face.get("age_group", None)
        gender = str(face.get("gender", "M")).upper()

        # Check demographic rules from scenario if present
        demo_rules = self.scenario.get("demographic_rules", {})
        child_rule = demo_rules.get("child", {})
        max_child_age = child_rule.get("max_age", 17)

        if age_group == "child" or (age is not None and age <= max_child_age):
            return "child"

        if gender.startswith("F"):
            return "adult_female"
        return "adult_male"

    @staticmethod
    def _box_iou_or_containment(face_bbox: List[int], slot_bbox: List[int]) -> float:
        """Computes overlap score between face center/box and slot bounding box."""
        fx, fy, fw, fh = face_bbox
        sx, sy, sw, sh = slot_bbox

        fcx, fcy = fx + fw / 2.0, fy + fh / 2.0

        # Check if face center falls inside slot
        inside = (sx <= fcx <= sx + sw) and (sy <= fcy <= sy + sh)

        # Standard IoU computation
        ix1 = max(fx, sx)
        iy1 = max(fy, sy)
        ix2 = min(fx + fw, sx + sw)
        iy2 = min(fy + fh, sy + sh)

        iw = max(0.0, ix2 - ix1)
        ih = max(0.0, iy2 - iy1)
        intersection = iw * ih
        union = (fw * fh) + (sw * sh) - intersection
        iou = intersection / union if union > 0 else 0.0

        score = iou + (1.0 if inside else 0.0)
        return score

    def resolve_prompts(
        self,
        faces: List[Dict[str, Any]],
        scenario: Optional[Dict[str, Any]] = None
    ) -> List[PromptPayload]:
        """
        Matches faces to scenario slots and constructs prompt payloads.

        Args:
            faces: List of face dicts from classifier.
            scenario: Optional override scenario dictionary.

        Returns:
            List of PromptPayload instances for each matched face/slot.
        """
        active_scenario = scenario or self.scenario
        if not active_scenario:
            raise ValueError("No scenario loaded in PromptEngine.")

        slots = active_scenario.get("slots", [])
        if not slots:
            raise ValueError("No slots defined in scenario configuration.")

        era = active_scenario.get("era", {})
        era_style = era.get("style", "").strip()
        era_desc = era.get("description", "").strip()
        era_grain = era.get("grain", "").strip()
        era_neg = era.get("negative_global", "").strip()

        assigned_slots = set()
        payloads: List[PromptPayload] = []

        for face in faces:
            demographic = self.classify_demographic(face)
            face_bbox = face.get("bbox", [0, 0, 0, 0])

            # Find matching slot candidates with the same demographic
            candidates = [
                (idx, s) for idx, s in enumerate(slots)
                if s.get("demographic") == demographic and s.get("id") not in assigned_slots
            ]

            # If no exact demographic match among free slots, fall back to any unassigned slot
            if not candidates:
                candidates = [
                    (idx, s) for idx, s in enumerate(slots)
                    if s.get("id") not in assigned_slots
                ]

            if not candidates:
                # No more slots available
                break

            # If multiple candidates, rank by spatial alignment with slot bbox
            if len(candidates) > 1 and any(face_bbox):
                candidates.sort(
                    key=lambda item: self._box_iou_or_containment(face_bbox, item[1]["bbox"]),
                    reverse=True
                )

            _, matched_slot = candidates[0]
            assigned_slots.add(matched_slot["id"])

            slot_positive = matched_slot.get("prompt_positive", "").strip()
            slot_negative = matched_slot.get("prompt_negative", "").strip()

            positive_parts = [p for p in [era_desc, era_style, era_grain, slot_positive] if p]
            negative_parts = [p for p in [era_neg, slot_negative] if p]

            payload = PromptPayload(
                slot_id=matched_slot["id"],
                bbox=matched_slot["bbox"],
                positive=", ".join(positive_parts),
                negative=", ".join(negative_parts),
                demographic=demographic,
                face_info=face
            )
            payloads.append(payload)

        return payloads
