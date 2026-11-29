"""
Reproducible Gold Dataset 50/50 Validation/Test Splitting Script.

This standalone script processes the finalized, adjudicated human-labeled Gold
dataset and splits it 50/50 into Validation and Test sets:

1. Loads the finalized Gold dataset from either `.csv` or `.xlsx` format based
   on the file extension of `INPUT_PATH`.
2. Cleans and validates the dataset before splitting:
   - Strips leading/trailing whitespace and standardizes label capitalization
     to `Magalang`, `Neutral`, and `Bastos`.
   - Flags and drops any rows with missing/empty `context`, `response`, or
     `thread_id`, or missing/invalid labels in `LABEL_COL`.
3. Splits the cleaned Gold dataset 50/50 into Validation and Test sets using
   `StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)`:
   - Stratifies on `LABEL_COL` so both splits receive an equal share of
     `Magalang`, `Neutral`, and `Bastos`.
   - Groups by `thread_id` so replies from the same conversation thread never
     leak across Validation and Test.
4. Exports the splits to `VAL_OUT` and `TEST_OUT` with `utf-8-sig` encoding
   (automatically creating parent directories such as `data/` if needed).
5. Prints a comprehensive verification summary including rows loaded/dropped,
   exact class distributions (counts and percentages) for Validation and Test,
   and an explicit assertion confirming ZERO `thread_id` overlap.
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

# ==============================================================================
# Configuration Variables (Update as needed when finalized Gold file arrives)
# ==============================================================================
INPUT_PATH = "Final_Gold_Label.csv"         # Supports .csv or .xlsx
LABEL_COL = "Final_Label"                   # Finalized adjudicated human label column
VAL_OUT = "data/val_gold.csv"
TEST_OUT = "data/test_gold.csv"
SEED = 42

# Required dataset columns and valid class labels
THREAD_COL = "thread_id"
CONTEXT_COL = "context"
RESPONSE_COL = "response"
VALID_LABELS = ("Magalang", "Neutral", "Bastos")


def load_dataset(input_path: Path) -> pd.DataFrame:
    """Load the Gold dataset from either a CSV or Excel (.xlsx/.xls) file."""
    if not input_path.exists():
        raise FileNotFoundError(
            f"Finalized Gold dataset not found at '{input_path}'. "
            f"Please place the labeled file there or update INPUT_PATH."
        )

    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(input_path, encoding="utf-8-sig")
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(input_path)

    raise ValueError(
        f"Unsupported file extension '{suffix}' for '{input_path}'. "
        f"Expected '.csv' or '.xlsx'."
    )


def print_distribution_table(df: pd.DataFrame, label_col: str, title: str) -> None:
    """Print exact class counts and percentages for a dataset split."""
    total = len(df)
    counts = df[label_col].value_counts()
    print(f"\n{title} (Total = {total:,} rows):")
    print("-" * 55)
    print(f"{'Class':<15} | {'Count':>10} | {'Percentage':>12}")
    print("-" * 55)
    for label in VALID_LABELS:
        cnt = int(counts.get(label, 0))
        pct = (cnt / total * 100.0) if total > 0 else 0.0
        print(f"{label:<15} | {cnt:>10,} | {pct:>11.2f}%")
    print("-" * 55)


def clean_and_validate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Clean whitespace, standardize label capitalization, and drop rows with
    missing required fields (`context`, `response`, `thread_id`) or invalid labels.
    """
    required_cols = [THREAD_COL, CONTEXT_COL, RESPONSE_COL, LABEL_COL]
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Input file is missing required column(s): {missing_cols}. "
            f"Found columns: {list(df.columns)}"
        )

    work_df = df.copy()
    initial_count = len(work_df)

    # Identify rows with missing or whitespace-only context, response, or thread_id
    missing_required_mask = pd.Series(False, index=work_df.index)
    for col in (THREAD_COL, CONTEXT_COL, RESPONSE_COL):
        col_missing = work_df[col].isna() | (work_df[col].astype(str).str.strip() == "")
        missing_required_mask = missing_required_mask | col_missing

    # Normalize text fields by stripping outer whitespace on non-null values
    for col in (THREAD_COL, CONTEXT_COL, RESPONSE_COL):
        non_null = work_df[col].notna()
        work_df.loc[non_null, col] = work_df.loc[non_null, col].astype(str).str.strip()

    # Standardize label capitalization to 'Magalang', 'Neutral', 'Bastos'
    raw_labels = work_df[LABEL_COL]
    standardized_labels = (
        raw_labels.where(raw_labels.notna(), "")
        .astype(str)
        .str.strip()
        .str.title()
    )
    work_df[LABEL_COL] = standardized_labels

    invalid_label_mask = ~work_df[LABEL_COL].isin(VALID_LABELS)
    drop_mask = missing_required_mask | invalid_label_mask

    # Flag dropped rows with specific reasons for transparency
    if drop_mask.any():
        print("\n[WARNING] Flagged rows to be dropped during cleaning:")
        for idx in work_df.index[drop_mask]:
            reasons = []
            if missing_required_mask.loc[idx]:
                reasons.append("missing context/response/thread_id")
            if invalid_label_mask.loc[idx]:
                raw_val = raw_labels.loc[idx]
                reasons.append(f"invalid/missing label ({raw_val!r})")
            print(f"  - Row index {idx}: {', '.join(reasons)}")

    clean_df = work_df.loc[~drop_mask].copy().reset_index(drop=True)

    stats = {
        "initial_rows": initial_count,
        "dropped_missing_fields": int(missing_required_mask.sum()),
        "dropped_invalid_labels": int(invalid_label_mask.sum()),
        "dropped_total": int(drop_mask.sum()),
        "clean_rows": len(clean_df),
    }
    return clean_df, stats


def main() -> None:
    input_path = Path(INPUT_PATH)
    val_out_path = Path(VAL_OUT)
    test_out_path = Path(TEST_OUT)

    # --------------------------------------------------------------------------
    # Step 1: Load the finalized human-labeled Gold dataset
    # --------------------------------------------------------------------------
    raw_df = load_dataset(input_path)

    # --------------------------------------------------------------------------
    # Step 2: Clean and validate the data before splitting
    # --------------------------------------------------------------------------
    clean_df, stats = clean_and_validate(raw_df)
    if clean_df.empty:
        raise ValueError("No valid rows remaining after cleaning and validation.")

    # --------------------------------------------------------------------------
    # Step 3: Split 50/50 into Validation and Test using StratifiedGroupKFold
    # --------------------------------------------------------------------------
    sgkf = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED)
    val_indices, test_indices = next(
        sgkf.split(
            X=clean_df,
            y=clean_df[LABEL_COL],
            groups=clean_df[THREAD_COL],
        )
    )

    val_df = clean_df.iloc[val_indices].copy().reset_index(drop=True)
    test_df = clean_df.iloc[test_indices].copy().reset_index(drop=True)

    # Verify zero thread_id overlap between Validation and Test splits
    val_threads = set(val_df[THREAD_COL].unique())
    test_threads = set(test_df[THREAD_COL].unique())
    overlap_threads = val_threads.intersection(test_threads)
    assert len(overlap_threads) == 0, (
        f"Data leakage detected! {len(overlap_threads)} thread_id(s) overlap "
        f"between Validation and Test: {sorted(overlap_threads)[:5]}"
    )
    assert len(val_df) + len(test_df) == len(clean_df), (
        "Row count mismatch after 50/50 StratifiedGroupKFold split."
    )

    # --------------------------------------------------------------------------
    # Step 4: Export Validation and Test splits with utf-8-sig encoding
    # --------------------------------------------------------------------------
    val_out_path.parent.mkdir(parents=True, exist_ok=True)
    test_out_path.parent.mkdir(parents=True, exist_ok=True)

    val_df.to_csv(val_out_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(test_out_path, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # Step 5: Print verification summary
    # --------------------------------------------------------------------------
    print("\n" + "=" * 65)
    print("GOLD DATASET 50/50 VALIDATION & TEST SPLIT SUMMARY")
    print("=" * 65)
    print(f"Input file                   : {input_path}")
    print(f"Label column                 : {LABEL_COL}")
    print(f"Random seed                  : {SEED}")
    print(f"Total rows loaded            : {stats['initial_rows']:,}")
    print(f"Rows dropped (total)         : {stats['dropped_total']:,}")
    print(f"  - Missing text/thread_id   : {stats['dropped_missing_fields']:,}")
    print(f"  - Missing/invalid label    : {stats['dropped_invalid_labels']:,}")
    print(f"Total valid rows split       : {stats['clean_rows']:,}")
    print("-" * 65)
    print(f"Validation rows ({val_out_path}) : {len(val_df):,} ({len(val_threads):,} unique threads)")
    print(f"Test rows       ({test_out_path}): {len(test_df):,} ({len(test_threads):,} unique threads)")
    print(
        f"Thread overlap check         : PASSED (0 overlapping thread_ids "
        f"between Validation and Test)"
    )

    print_distribution_table(clean_df, LABEL_COL, "Cleaned Gold Pool Distribution")
    print_distribution_table(val_df, LABEL_COL, "Validation Split (val_gold.csv) Distribution")
    print_distribution_table(test_df, LABEL_COL, "Test Split (test_gold.csv) Distribution")
    print("=" * 65)


if __name__ == "__main__":
    main()
