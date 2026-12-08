from core.prompt_engine import PromptEngine

pe = PromptEngine("config/scenarios/drafting_committee.yaml")

# Simulate face detections
faces = [
    {"bbox": [130, 90, 60, 80], "gender": "M", "age": 35, "age_group": "adult"},
    {"bbox": [390, 90, 60, 80], "gender": "F", "age": 28, "age_group": "adult"},
    {"bbox": [650, 190, 50, 60], "gender": "M", "age": 10, "age_group": "child"},
]

payloads = pe.resolve_prompts(faces)

print("Payload 0:", payloads[0].demographic, "Slot:", payloads[0].slot_id)
print("Payload 1:", payloads[1].demographic, "Slot:", payloads[1].slot_id)
print("Payload 2:", payloads[2].demographic, "Slot:", payloads[2].slot_id)

assert payloads[0].demographic == "adult_male", f"Expected adult_male, got {payloads[0].demographic}"
assert payloads[1].demographic == "adult_female", f"Expected adult_female, got {payloads[1].demographic}"
assert payloads[2].demographic == "child", f"Expected child, got {payloads[2].demographic}"
assert "three-piece wool suit" in payloads[0].positive
assert "tailored skirt suit" in payloads[1].positive
assert "pinafore" in payloads[2].positive or "suspenders" in payloads[2].positive

print("✅ Demographic switching: PASS")

