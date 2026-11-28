"""
Reproducible Dataset Splitting Script for Gold/Silver Annotation Workflow.

This script splits an AI-labeled conversational empathy/politeness dataset into:
1. A 30% Gold evaluation/annotation subset (`to_label_gold_<N>.xlsx`) with
   the AI labels completely wiped and Excel formatting + dropdown validation
   applied for blind manual annotation.
2. A remaining 70% Silver training subset (`train_silver_<M>.csv` and
   `train_silver_<M>.xlsx`) preserving all original columns and AI labels.

If a thread/post/conversation ID column is present, GroupShuffleSplit is used
so replies belonging to the same thread remain in the same split (preventing
data leakage across train/evaluation sets).
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

# ==============================================================================
# Configuration Constants
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "Empathy_datasets_labelled_balanced_600.csv"

RANDOM_STATE = 42          # Fixed seed for full reproducibility
GOLD_SPLIT_RATIO = 0.30    # Take 30% of the processed dataset for Gold (70% Silver)
VALID_LABELS = ["Magalang", "Neutral", "Bastos"]

# Candidate column names used to automatically identify label and group columns
LABEL_CANDIDATES = {"label", "labels", "sentiment", "class", "target", "annotation"}
GROUP_CANDIDATES = {
    "thread_id",
    "post_id",
    "conversation_id",
    "conv_id",
    "parent_id",
    "group_id",
}

# Sensible column widths (in Excel character units) for readability
PREFERRED_COLUMN_WIDTHS = {
    "thread_id": 20,
    "category": 15,
    "context": 55,
    "response": 55,
    "label": 18,
}


def detect_column(columns: pd.Index, candidates: set[str]) -> str | None:
    """Return the first column name matching any candidate (case-insensitive)."""
    normalized_map = {col.strip().lower(): col for col in columns}
    for candidate in candidates:
        if candidate in normalized_map:
            return normalized_map[candidate]
    return None


def compute_column_width(df: pd.DataFrame, col_name: str) -> int:
    """Return a bounded, readable column width for Excel formatting."""
    key = col_name.strip().lower()
    if key in PREFERRED_COLUMN_WIDTHS:
        return PREFERRED_COLUMN_WIDTHS[key]

    max_len = max(
        [len(str(col_name))] + [len(str(val)) for val in df[col_name].dropna().head(100)]
    )
    return max(15, min(max_len + 4, 55))


def format_gold_workbook(
    xlsx_path: Path, df: pd.DataFrame, label_col: str, valid_labels: list[str]
) -> None:
    """Apply header styling, text wrapping, frozen panes, widths, and dropdown validation."""
    wb = load_workbook(xlsx_path)
    ws = wb.active

    # Freeze the top header row so column headers remain visible while scrolling
    ws.freeze_panes = "A2"

    # Style header row: bold text, subtle blue-gray fill, centered vertical alignment
    header_font = Font(bold=True, color="1F2937")
    header_fill = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
    header_alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.row_dimensions[1].height = 24

    for col_idx, col_name in enumerate(df.columns, start=1):
        col_letter = get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = compute_column_width(df, col_name)

        header_cell = ws.cell(row=1, column=col_idx)
        header_cell.font = header_font
        header_cell.fill = header_fill
        header_cell.alignment = header_alignment

    # Enable text wrapping and top alignment for all data rows
    data_alignment = Alignment(wrap_text=True, vertical="top")
    num_rows = len(df)
    num_cols = len(df.columns)
    for row_idx in range(2, num_rows + 2):
        for col_idx in range(1, num_cols + 1):
            ws.cell(row=row_idx, column=col_idx).alignment = data_alignment

    # Add strict dropdown Data Validation on the blank label column
    label_col_idx = list(df.columns).index(label_col) + 1
    label_col_letter = get_column_letter(label_col_idx)
    validation_range = f"{label_col_letter}2:{label_col_letter}{num_rows + 1}"

    formula = f'"{",".join(valid_labels)}"'
    dv = DataValidation(type="list", formula1=formula, allow_blank=True)
    dv.errorStyle = "stop"
    dv.errorTitle = "Invalid Label"
    dv.error = f"Please select one of: {', '.join(valid_labels)}."
    dv.promptTitle = "Select Label"
    dv.prompt = f"Choose from: {', '.join(valid_labels)}"

    ws.add_data_validation(dv)
    dv.add(validation_range)

    wb.save(xlsx_path)


def main() -> None:
    # --------------------------------------------------------------------------
    # Step 1: Load the CSV and identify label + group (thread/post/conv) columns
    # --------------------------------------------------------------------------
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input CSV not found: {INPUT_CSV}")

    # Use utf-8-sig to cleanly strip any UTF-8 BOM if present
    df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    print(f"Loaded dataset: {INPUT_CSV.name} ({len(df)} rows, {len(df.columns)} columns)")
    print(f"Columns found: {list(df.columns)}")

    label_col = detect_column(df.columns, LABEL_CANDIDATES)
    if label_col is None:
        raise ValueError(
            f"Could not identify label column among {list(df.columns)}. "
            f"Expected one of {sorted(LABEL_CANDIDATES)}."
        )

    group_col = detect_column(df.columns, GROUP_CANDIDATES)
    print(f"Identified label column: '{label_col}'")
    if group_col is not None:
        print(
            f"Identified group column: '{group_col}' "
            f"({df[group_col].nunique()} unique groups)"
        )
    else:
        print("No thread/post/conversation ID column found; using random row sampling.")

    # --------------------------------------------------------------------------
    # Step 2: Reproducible, non-overlapping 30% Gold / 70% Silver split
    # --------------------------------------------------------------------------
    if group_col is not None:
        # GroupShuffleSplit keeps all replies from the same thread together
        # in either the Silver set (70%) or the Gold set (30%) to avoid leakage.
        gss = GroupShuffleSplit(
            n_splits=1, test_size=GOLD_SPLIT_RATIO, random_state=RANDOM_STATE
        )
        silver_idx, gold_idx = next(gss.split(df, groups=df[group_col]))
        silver_df = df.iloc[silver_idx].copy()
        gold_df = df.iloc[gold_idx].copy()
        split_method = (
            f"GroupShuffleSplit on '{group_col}' "
            f"(test_size={GOLD_SPLIT_RATIO:.0%}, random_state={RANDOM_STATE})"
        )
    else:
        # Fallback if no thread/post/conversation ID column exists
        gold_df = df.sample(frac=GOLD_SPLIT_RATIO, random_state=RANDOM_STATE).copy()
        silver_df = df.drop(index=gold_df.index).copy()
        split_method = (
            f"Random row sampling "
            f"(frac={GOLD_SPLIT_RATIO:.0%}, random_state={RANDOM_STATE})"
        )

    # Preserve original row indices prior to exporting for strict overlap checks
    silver_orig_indices = set(silver_df.index)
    gold_orig_indices = set(gold_df.index)

    # Dynamically name output files according to their exact row counts
    silver_csv = BASE_DIR / f"train_silver_{len(silver_df)}.csv"
    silver_xlsx = BASE_DIR / f"train_silver_{len(silver_df)}.xlsx"
    gold_xlsx = BASE_DIR / f"to_label_gold_{len(gold_df)}.xlsx"

    # Save Silver training set with all original columns and AI labels intact
    silver_df.to_csv(silver_csv, index=False, encoding="utf-8-sig")
    silver_df.to_excel(silver_xlsx, index=False)

    # --------------------------------------------------------------------------
    # Step 3: Prepare the Gold set for blind manual annotation
    # --------------------------------------------------------------------------
    # Create a clean copy and wipe the AI-assigned labels completely
    gold_blind_df = gold_df.copy()
    gold_blind_df[label_col] = None

    # Export raw table to Excel, then apply formatting and dropdown validation
    gold_blind_df.to_excel(gold_xlsx, index=False, sheet_name="Gold_Annotation")
    format_gold_workbook(gold_xlsx, gold_blind_df, label_col, VALID_LABELS)

    # --------------------------------------------------------------------------
    # Step 4: Verification Summary (read back saved files to confirm invariants)
    # --------------------------------------------------------------------------
    verified_silver_csv = pd.read_csv(silver_csv, encoding="utf-8-sig")
    verified_silver_xlsx = pd.read_excel(silver_xlsx)
    verified_gold_xlsx = pd.read_excel(gold_xlsx)

    # Check row counts match and sum to the original dataset size
    assert len(verified_silver_csv) == len(silver_df)
    assert len(verified_silver_xlsx) == len(silver_df)
    assert len(verified_gold_xlsx) == len(gold_df)
    assert len(verified_silver_xlsx) + len(verified_gold_xlsx) == len(df)

    # Check zero index overlap and zero group overlap (when grouped)
    index_overlap = silver_orig_indices.intersection(gold_orig_indices)
    assert len(index_overlap) == 0, f"Found {len(index_overlap)} overlapping rows!"

    group_overlap_count = 0
    if group_col is not None:
        silver_groups = set(verified_silver_xlsx[group_col])
        gold_groups = set(verified_gold_xlsx[group_col])
        group_overlap = silver_groups.intersection(gold_groups)
        group_overlap_count = len(group_overlap)
        assert group_overlap_count == 0, (
            f"Found {group_overlap_count} overlapping '{group_col}' values!"
        )

    # Inspect the saved Gold Excel workbook directly with openpyxl to verify:
    # 1) Every data cell in the label column is completely empty (None / "")
    # 2) Header row is frozen at A2
    # 3) Dropdown data validation is attached to the label column range
    wb_check = load_workbook(gold_xlsx)
    ws_check = wb_check.active
    label_col_idx = list(gold_blind_df.columns).index(label_col) + 1
    non_empty_gold_labels = sum(
        1
        for r in range(2, len(gold_blind_df) + 2)
        if ws_check.cell(row=r, column=label_col_idx).value not in (None, "")
    )
    assert non_empty_gold_labels == 0, (
        f"Expected 0 non-empty label cells in Gold file, found {non_empty_gold_labels}!"
    )
    assert ws_check.freeze_panes == "A2", f"Unexpected freeze_panes: {ws_check.freeze_panes}"

    dv_list = list(ws_check.data_validations.dataValidation)
    assert len(dv_list) == 1, f"Expected 1 DataValidation rule, found {len(dv_list)}"
    dv_rule = dv_list[0]
    assert dv_rule.formula1 == f'"{",".join(VALID_LABELS)}"'

    print("\n" + "=" * 70)
    print("DATASET SPLIT & BLIND ANNOTATION VERIFICATION SUMMARY")
    print("=" * 70)
    print(f"Split method                  : {split_method}")
    print(f"Original CSV rows             : {len(df)}")
    print(f"Silver CSV rows  ({silver_csv.name}) : {len(verified_silver_csv)}")
    print(f"Silver XLSX rows ({silver_xlsx.name}): {len(verified_silver_xlsx)}")
    print(f"Gold XLSX rows   ({gold_xlsx.name})  : {len(verified_gold_xlsx)}")
    print(
        f"Combined row check            : "
        f"{len(verified_silver_xlsx)} + {len(verified_gold_xlsx)} == {len(df)} (PASS)"
    )
    print(f"Row index overlap count       : {len(index_overlap)} (PASS)")
    if group_col is not None:
        print(
            f"Unique '{group_col}' overlap    : {group_overlap_count} "
            f"(Silver={len(silver_groups)}, Gold={len(gold_groups)}) (PASS)"
        )
    print(
        f"Gold '{label_col}' non-empty cells  : {non_empty_gold_labels} / "
        f"{len(verified_gold_xlsx)} (COMPLETELY EMPTY - PASS)"
    )
    print(f"Gold frozen header pane       : {ws_check.freeze_panes} (PASS)")
    print(
        f"Gold dropdown validation      : {dv_rule.formula1} on {dv_rule.sqref} (PASS)"
    )
    print("-" * 70)
    print("UNDERLYING AI LABEL DISTRIBUTION ACROSS SPLITS (PRE-WIPE FOR GOLD):")
    print(f"{'Class':<12} | {'Total (600)':>12} | {'Silver (' + str(len(silver_df)) + ')':>16} | {'Gold (' + str(len(gold_df)) + ')':>16}")
    print("-" * 70)
    for lbl in VALID_LABELS:
        tot_c = int((df[label_col] == lbl).sum())
        sil_c = int((silver_df[label_col] == lbl).sum())
        gld_c = int((gold_df[label_col] == lbl).sum())
        sil_pct = (sil_c / len(silver_df) * 100.0) if len(silver_df) else 0.0
        gld_pct = (gld_c / len(gold_df) * 100.0) if len(gold_df) else 0.0
        print(
            f"{lbl:<12} | {tot_c:>12} | "
            f"{sil_c:>7} ({sil_pct:5.1f}%) | "
            f"{gld_c:>7} ({gld_pct:5.1f}%)"
        )
    print("=" * 70)


if __name__ == "__main__":
    main()
