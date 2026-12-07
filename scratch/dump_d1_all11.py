import json
from pathlib import Path

d1 = Path(r"c:\Users\ammua\Desktop\final_prompt\Diagnosis_1")
folders = sorted([p for p in d1.iterdir() if p.is_dir()])

for idx, folder in enumerate(folders, 1):
    print(f"================ CASE {idx}: {folder.name} ================")
    mr = json.loads((folder / "medical_report.json").read_text(encoding="utf-8"))
    dx = json.loads((folder / "openbiollm_diagnosis.json").read_text(encoding="utf-8"))
    tr = (folder / "transcript.txt").read_text(encoding="utf-8")

    print("[Report Keys & Counts]:", {k: len(v) if isinstance(v, list) else v for k, v in mr.items()})
    for sec in ["chief_complaint", "history_of_present_illness", "past_medical_history", "social_history", "existing_diagnosis_notes", "medications_suggestions"]:
        items = mr.get(sec, [])
        if items:
            print(f"  -- {sec} ({len(items)}):")
            for it in items:
                if isinstance(it, dict):
                    tags = [(t.get("entity"), t.get("type")) for t in it.get("NER_tags", [])]
                    print(f"     * {it.get('sentence')} [DAC={it.get('DAC_tag')}] NER={tags}")
                else:
                    print(f"     * {it}")
    print(f"[OpenBioLLM api_used={dx.get('api_used')} model={dx.get('model')}]:")
    print("  Primary:", dx.get("prediction", {}).get("primary_diagnosis"))
    print("  Secondary:", dx.get("prediction", {}).get("secondary_diagnoses"))
    print(f"[Transcript Preview (lines={len(tr.splitlines())})]:")
    for line in tr.splitlines():
        if line.strip() and not line.startswith("#"):
            print("  >", line.strip())
