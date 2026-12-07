# Diagnosis Module: 11 Clinical Benchmarks
This directory organizes all clinical datasets, pipeline-extracted medical reports, expert physician ground truth diagnoses, and OpenBioLLM-8B predicted diagnoses across all **11 benchmark patient dialogues**.
## 📂 Folder Structure
```
Diagnosis/
├── cases/                          # Individual patient cases (process_1 to process_11)
│   ├── process_1/
│   │   ├── transcript.txt          # Formatted doctor-patient dialogue
│   │   ├── medical_report.json     # Extracted clinical report from pipeline
│   │   ├── ground_truth_diagnosis.json
│   │   ├── openllm_diagnosis.json  # OpenBioLLM-8B clinical prediction
│   │   └── case_summary.json       # Combined case bundle with comparison
│   └── ... (process_2 to process_11)
├── transcripts/                    # All 11 raw & formatted transcripts
│   ├── transcript_1.txt ... transcript_11.txt
│   ├── all_transcripts.txt
│   └── all_transcripts.json
├── medical_reports/                # All 11 structured medical reports
│   ├── medical_report_1.json ... medical_report_11.json
│   └── all_medical_reports.json
├── ground_truth_diagnosis/         # Expert clinical ground truth diagnoses
│   ├── ground_truth_1.json ... ground_truth_11.json
│   └── all_ground_truth.json
├── openllm_diagnosis/              # OpenBioLLM-8B predicted diagnoses
│   ├── openllm_diagnosis_1.json ... openllm_diagnosis_11.json
│   └── all_openllm_diagnosis.json
├── ground_truth_diagnosis.json     # Master Ground Truth dataset
├── openllm_diagnosis.json          # Master OpenLLM prediction dataset
├── medical_reports.json            # Master extracted medical reports
├── transcripts.json                # Master dialogue transcripts
├── diagnosis_comparison.json       # Side-by-side benchmark comparison data
├── diagnosis_comparison.html       # Interactive visual benchmark dashboard
└── README.md                       # This documentation
```
## 📊 Summary Comparison Table (All 11 Cases)

| Case | Process ID | Ground Truth Primary Diagnosis | OpenBioLLM-8B Predicted Diagnosis |
| :--- | :--- | :--- | :--- |
| **Case 01** | `process_1` | Cholelithiasis (Gallbladder Stones) with Chronic Functional Constipation | likely endometrial cancer |
| **Case 02** | `process_2` | Gastroesophageal Reflux Disease (GERD) with Recurrent Acid Peptic Disease | Gastroesophageal Reflux Disease (GERD) |
| **Case 03** | `process_3` | Chronic Gastroesophageal Reflux Disease (GERD) with Reflux Dyspepsia | Hyperthyroidism |
| **Case 04** | `process_4` | Diet-Induced Non-Ulcer Dyspepsia with Irritable Bowel Syndrome (IBS-Mixed) | likely to be gastritis |
| **Case 05** | `process_5` | Chronic Dyspepsia with Suspected Peptic Ulcer Disease (PUD) | Functional Gastrointestinal Disorder (FGID) / Dyspepsia |
| **Case 06** | `process_6` | Choledocholithiasis / Biliary Calculi with Intermittent Obstructive Jaundice | based on the presentation of jaundice following exposure to sunlight or ... |
| **Case 07** | `process_7` | Inflammatory Bowel Disease (Suspected Ulcerative Colitis) vs Chronic Infectious Colitis | Gastroesophageal Reflux Disease (GERD) / Non-Ulcer Dyspepsia |
| **Case 08** | `process_8` | Severe Anemia Secondary to Suspected Upper Gastrointestinal Bleed | Functional Gastrointestinal Disorder (FGID) / Dyspepsia |
| **Case 09** | `process_9` | Acute Upper Gastrointestinal Hemorrhage Secondary to Bleeding Gastric / Peptic Ulcer | Gastroesophageal Reflux Disease (GERD) / Non-Ulcer Dyspepsia |
| **Case 10** | `process_10` | Hypothyroidism-Induced Gastrointestinal Dysmotility with Peripheral Myxedema | Hypothyroidism |
| **Case 11** | `process_11` | Thoracoabdominal Radiculopathy / Intercostal Nerve Entrapment Syndrome vs Functional Flank Dyspepsia | Functional Gastrointestinal Disorder (FGID) / Dyspepsia |

## 🌐 Visual Dashboard
Open `diagnosis_comparison.html` in your web browser to interactively compare ground truth and LLM predictions, clinical reasoning, secondary diagnoses, and recommended tests.
