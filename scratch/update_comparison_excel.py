from copy import copy
import openpyxl
from openpyxl.styles import Alignment

XLSX_PATH = r"c:\Users\ammua\Desktop\final_prompt\comparison - Copy.xlsx"

COMMENTS = {
    1: (
        "• Report & Models: Report kept the key constipation and asymptomatic gallstone details, helping both Claude (same as transcript) and OpenBioLLM match the Doctor's label (Chronic Constipation).\n"
        "• Deviation: No primary deviation; old 2018/2019 RA and menorrhagia lines still leaked into HPI, adding minor noise."
    ),
    2: (
        "• Report & Models: Report helped Claude match its transcript diagnosis (missed only the self-medication line), while OpenBioLLM picked GERD from the report's \"burning sensation\" clue.\n"
        "• Deviation vs Doctor: Doctors label this Functional Dyspepsia first and keep PUD/GERD as rule-outs, whereas both LLMs jumped straight to GERD/gastritis."
    ),
    3: (
        "• Report & Models: Report dropped the \"2–3 year\" duration and \"not able to sleep\", yet kept burning/chest/vomiting clues so Claude (same as transcript) and OpenBioLLM both predicted GERD.\n"
        "• Deviation vs Doctor: Doctors diagnose Functional Dyspepsia first (with PUD/GERD to rule out by test), while both LLMs treated GERD as primary."
    ),
    4: (
        "• Report & Models: Report kept almost all food-trigger and bowel clues (helping Claude match its transcript output), but OpenBioLLM failed on the report by over-diagnosing Gastric Ulcer.\n"
        "• Deviation vs Doctor: Although \"peanuts/chickpeas\" were in the report, both LLMs missed the specialist cue to rule out Eosinophilic Gastroenteritis, and OpenBioLLM missed Functional Dyspepsia."
    ),
    5: (
        "• Report & Models: Report kept all key clues (post-meal heaviness, burning, 6–7 months, low appetite) helping Claude; however, OpenBioLLM over-focused on \"burning\" and picked GERD.\n"
        "• Deviation vs Doctor: Post-meal heaviness + poor appetite point to Postprandial Distress Syndrome (rule out PUD), which OpenBioLLM missed by defaulting to GERD."
    ),
    6: (
        "• Report & Models: Report kept the old stone/jaundice report, evening urine clearing, and pale stools, helping Claude match the transcript and Doctor's label; OpenBioLLM used fallback rules (live LLM failed) to output Choledocholithiasis.\n"
        "• Deviation vs Doctor: Closely aligned with Doctor's Choledocholithiasis label, though models did not explicitly highlight \"resolving\" jaundice."
    ),
    7: (
        "• Report Hurt Both Models: Report completely dropped \"blood in stool\" (patient replied \"Sometimes\" to the doctor's question, which got filtered out), causing Claude to drop from IBD (transcript) to IBS-D (report) and OpenBioLLM to predict IBS.\n"
        "• Deviation vs Doctor: Losing the blood-in-stool red flag in the report directly caused both report-based models to choose IBS instead of IBD."
    ),
    8: (
        "• Report & Models: Report dropped the doctor's weight-loss finding (\"blouse has become loose\"), weakening Claude from \"serious stomach cause\" (transcript) to functional GI + anemia (report); OpenBioLLM failed on the report and predicted Malabsorption.\n"
        "• Deviation vs Doctor: Missing visible weight loss reduced alarm for Claude, while OpenBioLLM failed to connect Hb drop + appetite loss + weakness to stomach/colon Malignancy."
    ),
    9: (
        "• Report & Models: Report preserved ulcer history, black tarry stools (melena), and fresh blood, so both Claude (report & transcript) and OpenBioLLM (Melena / Upper GI Bleed) worked accurately.\n"
        "• Deviation vs Doctor: Matches the Doctor's PUD-related Upper GI bleed (OpenBioLLM simply placed Melena as primary and PUD as top secondary)."
    ),
    10: (
        "• Report Hurt Both Models: Report dropped confirmed thyroid history (\"100 power\"), appetite loss, and 1-year duration, forcing Claude (report) to guess generic edema causes instead of hypothyroidism (transcript), while OpenBioLLM hallucinated Celiac disease.\n"
        "• Deviation vs Doctor: Without thyroid/appetite clues, OpenBioLLM over-interpreted swelling + bloating as Celiac disease instead of Postprandial Distress Syndrome + Functional Constipation."
    ),
    11: (
        "• Report Misled Both Models: Report dropped \"whatever I eat\" (meal trigger), \"For many days\" (duration), and the doctor's nerve note — shifting Claude from Functional Dyspepsia (transcript) to NAFLD (report) and pushing OpenBioLLM to Acute Pancreatitis.\n"
        "• Deviation vs Doctor: Losing the meal trigger and chronicity in the report prevented both report-based models from identifying Postprandial Distress Syndrome."
    ),
}

wb = openpyxl.load_workbook(XLSX_PATH)
ws = wb["Sheet1"]

# Check if "COMMENT" already exists in header; if so reuse that col, else col 6
target_col = 6
for c in range(1, ws.max_column + 1):
    val = str(ws.cell(1, c).value or "").strip().upper()
    if val in ("COMMENT", "COMMENTS"):
        target_col = c
        break

# Header cell (Row 1)
ref_header = ws.cell(1, 5)
hdr = ws.cell(1, target_col, value="COMMENT")
hdr.font = copy(ref_header.font)
hdr.fill = copy(ref_header.fill)
hdr.border = copy(ref_header.border)
hdr.alignment = copy(ref_header.alignment)

# Data rows (Rows 2..12)
for r in range(2, ws.max_row + 1):
    case_no = ws.cell(r, 1).value
    if case_no is None:
        continue
    case_id = int(case_no)
    ref_cell = ws.cell(r, 5)
    cell = ws.cell(r, target_col, value=COMMENTS[case_id])
    cell.font = copy(ref_cell.font)
    cell.fill = copy(ref_cell.fill)
    cell.border = copy(ref_cell.border)
    cell.alignment = Alignment(
        horizontal="left",
        vertical="center",
        wrap_text=True,
    )
    # Ensure sufficient row height so 2 wrapped bullets never clip
    current_h = ws.row_dimensions[r].height or 60
    line_count = len(COMMENTS[case_id]) / 68 + COMMENTS[case_id].count("\n") + 1
    needed_h = max(current_h, line_count * 15.5)
    ws.row_dimensions[r].height = round(needed_h, 1)

col_letter = openpyxl.utils.get_column_letter(target_col)
ws.column_dimensions[col_letter].width = 72

wb.save(XLSX_PATH)
print(f"Updated {XLSX_PATH} successfully (Column {col_letter}).")
