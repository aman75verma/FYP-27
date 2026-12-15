# 🩺 MediTOD (`FYP-27`): Clinical Task-Oriented Dialogue Pipeline for Information Extraction & Diagnostic Decision Support

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/%F0%9F%A4%97%20Transformers-4.36%2B-yellow.svg)](https://huggingface.co/)
[![Streamlit App](https://img.shields.io/badge/Streamlit-App-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Research Paper & Final Year Project Repository (`FYP-27`)**  
> An end-to-end biomedical NLP framework that processes unstructured, conversational doctor-patient consultations, performs fine-grained **Named Entity Recognition (NER)** and **Dialogue Act Classification (DAC)** via fine-tuned **PubMedBERT**, builds de-contaminated structured clinical reports, and generates differential diagnoses using **OpenBioLLM-8B**.

---

## 📑 Table of Contents

- [1. Research Overview & Highlights](#1-research-overview--highlights)
- [2. System Architecture & Pipeline Flow](#2-system-architecture--pipeline-flow)
- [3. Repository Navigation Plan](#3-repository-navigation-plan)
- [4. Quantitative Benchmarks & Results](#4-quantitative-benchmarks--results)
- [5. Clinical Ontology Reference](#5-clinical-ontology-reference)
- [6. Installation & Quickstart Guide](#6-installation--quickstart-guide)
- [7. Clinician Dashboard & Streamlit Web UI](#7-clinician-dashboard--streamlit-web-ui)
- [8. Weight Exclusion (.gitignore) & GitHub Upload](#8-weight-exclusion-gitignore--github-upload)
- [9. Citation & Academic Attribution](#9-citation--academic-attribution)

---

## 1. Research Overview & Highlights

In clinical practice, consultation dialogues between physicians and patients are colloquial, non-linear, and dense with tangential discussions. Automated transcription systems often fail to distinguish active presenting complaints from resolved past medical history or routine screening queries.

**MediTOD** addresses these challenges through a 5-stage architecture:

1. **Speaker-Conditioned Dialogue Processing**: Injects dedicated `[DOCTOR]` and `[PATIENT]` special tokens into the tokenizer vocabulary ($V = 30,524$), conditioning sequence representations on the conversational speaker.
2. **PubMedBERT NER (Strict Span $F_1 = 0.7944$)**: Fine-tuned with frozen bottom 6 representation layers to prevent catastrophic forgetting while extracting 12 clinical entity classes (symptoms, locations, durations, frequencies, medications, and medical history).
3. **PubMedBERT DAC (Macro $F_1 = 0.8178$, Accuracy = $86.92\%$)**: Incorporates Class-Balanced Focal Loss and a deep 2-layer MLP classification head to resolve severe class imbalance across 16 dialogue act intents.
4. **Clinical De-Contamination Engine**:
   - **Screening Question Filter**: Prevents doctor screening queries answered negatively by the patient from polluting the Electronic Health Record.
   - **Temporal History Isolation**: Routes resolved past conditions and prior lab tests to `past_medical_history`, protecting `chief_complaint` integrity.
5. **OpenBioLLM-8B Diagnostic Inference**: Employs local quantized biomedical reasoning (`OpenBioLLM-8B-GGUF`) with strict clinical JSON schemas, audited against both Claude reference standards and real consulted physician labels (`evaluations/Diagnosis_LLM.docx`).

---

## 2. System Architecture & Pipeline Flow

```mermaid
flowchart TD
    A["Raw Patient-Doctor Transcript<br/>(Colloquial Consultation Dialogue)"] --> B["Sentence Processor & Speaker Attribution<br/>• Reconstructs turn boundaries<br/>• Injects [DOCTOR] and [PATIENT] tokens"]
    
    B --> C["Dual-Head Transformer Extraction<br/>(PubMedBERT Biomedical Representations)"]
    
    C --> D1["PubMedBERT NER (v2)<br/>12 Clinical Entity Spans<br/>Strict Span F1: 0.7944"]
    C --> D2["PubMedBERT DAC (v3)<br/>16 Dialogue Act Intents<br/>Macro F1: 0.8178 | Acc: 86.92%"]
    
    D1 --> E["Clinical De-Contamination Engine<br/>• Negation & Polarity Filtering<br/>• Doctor Screening Question Exclusion<br/>• Active vs Historical Complaint Isolation"]
    D2 --> E
    
    E --> F["Structured Clinical Medical Report<br/>• Chief Complaint (Active, Uncontaminated)<br/>• History of Present Illness (HPI)<br/>• Past Medical History (PMH)"]
    
    F --> G["OpenBioLLM-8B Diagnostic Inference<br/>(Local Ollama Engine / HF API Fallback)<br/>• Primary Diagnosis<br/>• Ranked Differential Diagnoses<br/>• Clinical Reasoning & Lab Workup"]
    
    G --> H1["Interactive Streamlit UI<br/>(pipeline/app.py)"]
    G --> H2["Doctor Audit & Evaluation Dossier<br/>(Diagnosis_1/ & evaluations/)"]
```

---

## 3. Repository Navigation Plan

```text
FYP-27/
├── README.md                                  <-- Primary documentation & navigation guide
├── requirements.txt                           <-- Minimal Python dependencies for .venv
├── .gitignore                                 <-- Excludes .venv/, model checkpoints (*.pt, *.safetensors), zips & caches
│
├── pipeline/                                  <-- [CORE PIPELINE & UI]
│   ├── app.py                                 <-- Interactive Streamlit Clinician Dashboard (port 8501)
│   ├── pipeline.py                            <-- End-to-end orchestrator (Dialogue -> Report -> Diagnosis)
│   ├── ner_inference.py                       <-- PubMedBERT NER inference & BIO span extractor
│   ├── dac_inference.py                       <-- PubMedBERT DAC inference with speaker token conditioning
│   ├── diagnosis_inference.py                 <-- OpenBioLLM-8B client (Ollama + HF_TOKEN env var fallback)
│   ├── sentence_processor.py                  <-- Clinical transcript cleaner & speaker turn splitter
│   ├── preprocess.py                          <-- Text normalization & formatting utilities
│   ├── pipeline_logic.html                    <-- Interactive pipeline routing visualizer
│   └── models/                                <-- Active deployed model configs, tokenizers & label_map.json
│       ├── ner/                               <-- Production v2 NER config & vocabulary
│       └── dac/                               <-- Production v3 DAC config & vocabulary
│
├── evaluations/                               <-- [PHYSICIAN AUDIT & COMPARISONS]
│   ├── Diagnosis_LLM.docx                     <-- Ground truth consulted with real doctors (Cases 1-11)
│   ├── doctor_comparison.html                 <-- Doctor GT vs OpenBioLLM-8B primary disease failure analysis
│   ├── comparison - Copy.xlsx                 <-- Annotated comparison sheet (Claude, OpenBioLLM, Doctor + COMMENT)
│   ├── comparison.xlsx                        <-- Base comparison sheet
│   ├── Diagnosis_Report.pdf                   <-- Compiled 29-page Executive Clinician PDF
│   ├── model_comparison.html                  <-- Visual comparative analysis across model versions
│   └── presentation.html                      <-- Project presentation deck
│
├── Diagnosis_1/                               <-- [V3 CLINICAL DOSSIER] 11 Case Folders + HTML Report
│   ├── Clinical_Doctor_Evaluation_Report.html <-- Complete side-by-side HTML evaluation dossier
│   └── Case_01_Cholelithiasis/ ... Case_11_Pancreatitis/
│       ├── transcript.txt                     <-- Raw consultation dialogue
│       ├── ner_dac_tags.json                  <-- Sentence-level NER spans & DAC tags
│       ├── medical_report.json                <-- Extracted SOAP report
│       ├── annotated_report.txt               <-- Structured text chart
│       ├── ground_truth_diagnosis.json        <-- Claude reference evaluation
│       └── openbiollm_diagnosis.json          <-- OpenBioLLM-8B inference output
│
├── Diagnosis/                                 <-- [STREAMLIT BENCHMARK DATA] Used by app.py Comparison tab
│   ├── diagnosis_comparison.json / .html      <-- 11-report benchmark comparison data & HTML view
│   ├── predict_diagnosis.py                   <-- Standalone OpenBioLLM prediction script
│   └── cases/ / transcripts/ / medical_reports/
│
├── data/                                      <-- [DATASETS & ONTOLOGY]
│   ├── train.jsonl / val.jsonl / test.jsonl   <-- Gold-standard clinical training/val/test turns
│   ├── dataset_analysis.md / deep_analysis.md <-- Statistical & class-imbalance documentation
│   └── generation/                            <-- Synthetic dialogue generation scripts & knowledge base
│
├── DAC/                                       <-- [DAC EXPERIMENTS] Notebooks (v1-v3, BERT, BioBERT) & metrics
│   ├── v1_output/ / v2_output/ / v3/          <-- Curves, confusion matrices, classification reports & configs
│   └── *.ipynb                                <-- Training & ablation Jupyter notebooks
│
├── NER/                                       <-- [NER EXPERIMENTS] Notebooks (v1-v3, SciBERT, BioClinicalBERT)
│   ├── v1_output/ / v2_output/ / v3/          <-- Curves, confusion matrices, evaluation reports & configs
│   └── *.ipynb                                <-- Training & ablation Jupyter notebooks
│
├── results/                                   <-- [BENCHMARK LOGS]
│   ├── v3_benchmark/                          <-- Per-case intermediate JSONs & benchmark_summary.json
│   └── process_1/ ... process_11/             <-- Live pipeline outputs
│
├── reports/                                   <-- [TECHNICAL SPECS & EVALUATION LOGS]
│   ├── SYSTEM_IMPROVEMENT_SPECIFICATION.md    <-- Deep failure cascade & architecture specification
│   ├── ammu.md                                <-- Technical training summary & viva/PPT guide
│   ├── session_improvement_report.html        <-- Engineering benchmark report
│   └── classif-*.txt / eval-*.txt             <-- Baseline model evaluation logs
│
└── scratch/                                   <-- [REPRODUCIBILITY SCRIPTS] Batch runners & PDF/HTML compilers
```

---

## 4. Quantitative Benchmarks & Results

### 4.1 Named Entity Recognition (NER) Benchmark (`seqeval` Strict Span)

| Model Architecture | Base Weights | Strict Entity $F_1$ | Precision | Recall | Test Loss |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **PubMedBERT (v2 - Production)** | `microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract` | **0.7944** | 0.7295 | **0.8720** | **0.0067** |
| **SciBERT** | `allenai/scibert_scivocab_uncased` | 0.7793 | **0.7305** | 0.8560 | 0.0072 |
| **BioClinicalBERT** | `emilyalsentzer/Bio_ClinicalBERT` | 0.7657 | 0.6914 | 0.8578 | 0.0093 |

### 4.2 Dialogue Act Classification (DAC) Benchmark (16 Intents)

| Model Architecture | Intent Accuracy (%) | Weighted Precision | Weighted Recall | Macro $F_1$ | Best Epoch | Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PubMedBERT (v3 - Production)** | **86.92%** | **0.8840** | **0.8692** | **0.8178** | 11 | **0.3541** |
| **PubMedBERT (v2)** | 86.12% | 0.8723 | 0.8612 | 0.8015 | 6 | 0.3810 |
| **BERT-base-uncased** | 85.92% | 0.8653 | 0.8592 | 0.7984 | 11 | 0.4012 |
| **BioBERT v1.1** | 84.91% | 0.8688 | 0.8491 | 0.7892 | 10 | 0.4236 |

### 4.3 Clinical Diagnostic Audit Summary (`evaluations/doctor_comparison.html`)
Comparing OpenBioLLM-8B (v3 pipeline) primary disease predictions against real physician diagnoses in `evaluations/Diagnosis_LLM.docx` across 11 cases:
- **Direct Primary Matches:** 2 / 11 (Cases 1, 9)
- **Partial / Rule-Out Overlaps:** 3 / 11 (Cases 2, 3, 5)
- **Fallback-Assisted Match:** 1 / 11 (Case 6 — live LLM fell back to deterministic engine)
- **Primary Disease Misses:** 5 / 11 (Cases 4, 7, 8, 10, 11 — see `evaluations/doctor_comparison.html` for trace-level root causes such as anaphoric red-flag drops like *"blood in stool"* in Case 7 and meal-trigger/duration drops in Case 11).

---

## 5. Clinical Ontology Reference

- **NER (12 Classes, BIO Schema):** `SYMPTOM_VALUE`, `SYMPTOM_LOCATION`, `SYMPTOM_CHARACTERISTICS`, `SYMPTOM_FREQUENCY`, `TEMPORAL`, `POLARITY`, `MEDICATION`, `MEDICAL_TEST_NAME`, `MEDICAL_HISTORY_VALUE`, `HABIT_VALUE`, `HABIT_FREQUENCY`, `EXPOSURE_VALUE`.
- **DAC (16 Classes):** `Inform-Symptom`, `Inform-Etiology`, `Inform-Basic_Information`, `Inform-Medical_History`, `Inform-Existing_Examination_and_Treatment`, `Inform-Drug_Recommendation`, `Inform-Medical_Advice`, `Inform-Precautions`, `Request-Symptom`, `Request-Etiology`, `Request-Basic_Information`, `Request-Medical_History`, `Request-Existing_Examination_and_Treatment`, `Request-Drug_Recommendation`, `Request-Medical_Advice`, `Request-Precautions`, `Diagnose`, `Other`.

---

## 6. Installation & Quickstart Guide

### Prerequisites & Required Models (After `git clone`)
Because large model weights are excluded from Git (`.gitignore`), someone cloning this repository needs:

1. **System Tools:**
   - **Python 3.10+**
   - **Ollama** ([ollama.com/download](https://ollama.com/download)) — required for local OpenBioLLM-8B diagnosis inference.
2. **Model Files (not tracked in Git):**

| Model | Purpose | Where It Goes | Size | How to Get It |
| :--- | :--- | :--- | :---: | :--- |
| **NER v2 (`best_model.pt`)** | Clinical entity extraction | `pipeline/models/ner/best_model.pt` | ~742 MB | Ask the repo owner for the trained checkpoint (or retrain via `NER/meditod_ner_training_v2.ipynb`) |
| **DAC v3 (`best_dac_model.pt`)** | Dialogue act classification | `pipeline/models/dac/best_dac_model.pt` | ~862 MB | Ask the repo owner for the trained checkpoint (or retrain via `DAC/meditod_dac_training_v3.ipynb`) |
| **OpenBioLLM-8B (`Q4_K_M`)** | Local differential diagnosis | `pipeline/models/ollama/` | ~4.9 GB | Automatically downloaded into the repo by `python setup.py` / `.\run.ps1` |

> **Note:** `ner_inference.py` and `dac_inference.py` build the PubMedBERT architecture directly from `BertConfig` and load weights from `best_model.pt` / `best_dac_model.pt`, so no separate base PubMedBERT download is needed.

### One-Command Self-Contained Setup ("In a Box")
Once `best_model.pt` and `best_dac_model.pt` are placed in `pipeline/models/ner/` and `pipeline/models/dac/`, everything else (`.venv`, Python packages, and the local Ollama model in `pipeline/models/ollama/`) is bootstrapped inside the project directory:

```powershell
# Windows (PowerShell) — installs deps, pulls OpenBioLLM-8B locally, and launches UI
.\run.ps1
```

Or run the cross-platform setup script directly:
```bash
python setup.py              # Full setup (venv + deps + OpenBioLLM-8B)
python setup.py --skip-llm   # Setup without downloading the 4.9 GB Ollama model
python setup.py --check-only # Verify all dependencies and models are present
```

### Manual Step-by-Step Setup
```bash
git clone https://github.com/<your-username>/FYP-27.git
cd FYP-27

python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
python setup.py
```

### Step 2: Set Environment Variables (Optional HuggingFace Fallback)
Primary diagnosis uses local **Ollama**. To optionally enable the HuggingFace Inference API fallback:
```powershell
# Windows (PowerShell)
$env:HF_TOKEN = "hf_your_token_here"
```
```bash
# Linux / macOS
export HF_TOKEN="hf_your_token_here"
```

### Step 3: Run the Streamlit Clinician Dashboard
```bash
.\.venv\Scripts\python.exe -m streamlit run pipeline/app.py --server.port 8501
```
Open `http://localhost:8501` in your browser (or just run `.\run.ps1`, which handles setup + Ollama + Streamlit together).

---

## 7. Clinician Dashboard & Streamlit Web UI

`pipeline/app.py` provides:
- **Process Dialogue Mode**: Paste raw doctor-patient text or upload `.txt` files for live NER, DAC, de-contaminated SOAP report generation, and OpenBioLLM diagnosis.
- **View Results Mode**: Inspect saved `results/process_*` outputs across tabs (Sentences, Medical Report, AI Diagnosis, NER Tags, DAC Tags, Statistics).
- **11-Report Benchmark Comparison Mode**: Side-by-side comparison cards across all 11 benchmark consultations.

---

## 8. Weight Exclusion (`.gitignore`) & GitHub Upload

Large binaries (`*.pt`, `*.safetensors`, `*.zip`, `.venv/`, `waste/`, `~$*`) are excluded in `.gitignore` so the tracked repository stays lightweight and pushes cleanly to GitHub:

```bash
git remote add origin https://github.com/<your-username>/FYP-27.git
git push -u origin main
```

---

## 9. Citation & Academic Attribution

```bibtex
@article{meditod2026,
  title   = {MediTOD: A Speaker-Conditioned Task-Oriented Dialogue Pipeline for Clinical Information Extraction and Diagnostic Decision Support},
  author  = {MediTOD Research Team},
  journal = {Preprint / In Preparation},
  year    = {2026}
}
```
