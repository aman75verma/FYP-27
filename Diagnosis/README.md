# Diagnosis Module: 11-Case 3-Way Clinical Comparison

This directory stores the resolved benchmark comparison artifacts consumed by `pipeline/app.py`, synchronized with `evaluations/comparison - Copy.xlsx`, `evaluations/Diagnosis_Doctor.docx`, and the merged pipeline outputs in `results/process_1`..`results/process_11`.

## Files

- `diagnosis_comparison.json` — Master 11-case benchmark comparison dataset with three sections per case (`claude_on_report`, `doctor_ground_truth`, `openbiollm_on_report`) plus structured `comparison` commentary and alignment statuses.
- `diagnosis_comparison.html` — Standalone 3-way HTML visual benchmark report (downloadable from `pipeline/app.py`).
- `README.md` — Documentation and summary table.

## 11-Case Summary (`Claude (on Report)` vs `Doctor (Ground Truth)` vs `OpenBioLLM-8B`)

| Case | Process ID | Claude (on Report) | Doctor Ground Truth (`Diagnosis_Doctor.docx`) | OpenBioLLM-8B (on Report) |
| :--- | :--- | :--- | :--- | :--- |
| **01** | `process_1` | Functional (chronic) constipation, likely secondary to medication/comorbidity, with RA and asymptomatic gallstones | Clinically only functional constipation, Cholelithiasis diagnosis only by USG as asymptomatic for it | Chronic Constipation |
| **02** | `process_2` | Likely gastritis / GERD (acid reflux–type dyspepsia) | Clinically functional dyspepsia; rule out PUD or GERD by appropriate test | Gastroesophageal Reflux Disease (GERD) |
| **03** | `process_3` | Likely gastroesophageal reflux disease (GERD) or gastritis | Clinically functional dyspepsia; rule out PUD or GERD by appropriate test | Gastroesophageal Reflux Disease (GERD) |
| **04** | `process_4` | IBS (diarrhea-predominant or mixed) with food intolerance and possible gastritis/dyspepsia | Clinically functional dyspepsia; rule out eosinophilic gastroenteritis (clue – discomfort with nuts) | Gastric Ulcer |
| **05** | `process_5` | Gastritis or GERD (acid reflux/dyspepsia) | Clinically post prandial distress syndrome; rule out PUD | Gastroesophageal Reflux Disease (GERD) |
| **06** | `process_6` | Gallstone disease (cholelithiasis) with possible passed stone or intermittent bile duct obstruction | Clinically resolving jaundice, on investigation review Choledocholithiasis | Choledocholithiasis / Biliary Calculi with Intermittent Obstructive Jaundice |
| **07** | `process_7` | Chronic relapsing diarrhea / IBS-D (rule out IBD or chronic infection) | Inflammatory bowel disease > Irritable bowel syndrome (clue blood in stool) | Irritable Bowel Syndrome (IBS) |
| **08** | `process_8` | Functional GI disorder with recent anemia from probable occult GI blood loss | Malignancy (probably stomach/colon) — clue: appetite loss, drop in haemoglobin, generalised unwell | Malabsorption |
| **09** | `process_9` | Upper GI bleed (melena) from peptic ulcer, probably H. pylori–related | Peptic ulcer disease / PUD related Upper GI bleed | Melena (Upper GI Bleed) |
| **10** | `process_10` | Chronic constipation with bloating; generalized swelling red flag | Post prandial distress syndrome and functional constipation | Celiac disease |
| **11** | `process_11` | Non-alcoholic fatty liver disease (hepatic steatosis) | Post prandial distress syndrome | Acute Pancreatitis |
