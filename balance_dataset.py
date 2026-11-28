"""
Reproducible Dataset Cleaning, Downsampling, and Balancing Script.

This standalone script processes the 3,000-row AI-labeled conversational
empathy/politeness dataset (`empathy_pool_3000.csv`) for research paper
documentation and reproducibility:

1. Loads the 3,000-row AI-labeled CSV and identifies the key columns:
   `thread_id`, `category`, text columns (`context`, `response`), and `label`.
2. Cleans the dataset prior to downsampling:
   - Strips leading/trailing whitespace and standardizes label capitalization
     to `Magalang`, `Neutral`, and `Bastos`.
   - Flags and drops any rows with missing or invalid labels.
   - Removes duplicate rows based on (`context`, `response`), keeping the
     first occurrence.
3. Prints the exact class distribution (counts and percentages) BEFORE
   downsampling.
4. Downscales and balances the cleaned dataset to 600 total rows using
   `random_state=42`:
   - Retains ALL unique `Bastos` and `Magalang` rows.
   - Randomly samples `Neutral` rows (`random_state=42`) to fill the remaining
     slots up to 600 total rows.
   - Shuffles the combined 600-row DataFrame (`random_state=42`) and resets
     the index.
5. Exports the balanced dataset to `Empathy_datasets_labelled_balanced_600.csv`
   with `utf-8-sig` encoding, preserving all original columns.
6. Prints a comprehensive verification summary including initial count,
   invalid/duplicate rows removed, final row count and zero-duplicate check,
   and final class distribution (counts, percentages, and breakdown by
   `category`).
"""

from pathlib import Path
import pandas as pd

# ==============================================================================
# Configuration Constants
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "empathy_pool_3000.csv"
OUTPUT_CSV = BASE_DIR / "Empathy_datasets_labelled_balanced_600.csv"

RANDOM_STATE = 42
TARGET_TOTAL_ROWS = 600
VALID_LABELS = ("Magalang", "Neutral", "Bastos")

# Candidate column names for automatic column identification
LABEL_CANDIDATES = {"label", "labels", "sentiment", "class", "target", "annotation"}
THREAD_CANDIDATES = {"thread_id", "post_id", "conversation_id", "conv_id", "group_id"}
CATEGORY_CANDIDATES = {"category", "source", "domain", "subreddit"}
CONTEXT_CANDIDATES = {"context", "prompt", "parent_text", "post"}
RESPONSE_CANDIDATES = {"response", "reply", "comment", "text"}


def detect_column(columns: pd.Index, candidates: set[str], required: bool = True) -> str | None:
    """Identify a column name matching one of the candidate names (case-insensitive)."""
    normalized_map = {col.strip().lower(): col for col in columns}
    for candidate in candidates:
        if candidate in normalized_map:
            return normalized_map[candidate]
    if required:
        raise ValueError(
            f"Could not find required column among {list(columns)}. "
            f"Expected one of: {sorted(candidates)}"
        )
    return None


def print_distribution_table(df: pd.DataFrame, label_col: str, title: str) -> None:
    """Print exact counts and percentages for each label class."""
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


def main() -> None:
    # --------------------------------------------------------------------------
    # Step 1: Load the 3,000-row AI-labeled CSV and identify key columns
    # --------------------------------------------------------------------------
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Input CSV file not found: {INPUT_CSV}")

    # Load CSV with utf-8-sig to handle any UTF-8 BOM cleanly
    raw_df = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    initial_row_count = len(raw_df)
    original_columns = list(raw_df.columns)

    label_col = detect_column(raw_df.columns, LABEL_CANDIDATES, required=True)
    thread_col = detect_column(raw_df.columns, THREAD_CANDIDATES, required=True)
    category_col = detect_column(raw_df.columns, CATEGORY_CANDIDATES, required=True)
    context_col = detect_column(raw_df.columns, CONTEXT_CANDIDATES, required=True)
    response_col = detect_column(raw_df.columns, RESPONSE_CANDIDATES, required=True)

    print("=" * 72)
    print("DATASET INSPECTION & COLUMN IDENTIFICATION")
    print("=" * 72)
    print(f"Input file           : {INPUT_CSV.name}")
    print(f"Initial row count    : {initial_row_count:,}")
    print(f"All columns          : {original_columns}")
    print(f"Identified columns   : thread_id='{thread_col}', category='{category_col}', "
          f"context='{context_col}', response='{response_col}', label='{label_col}'")

    # --------------------------------------------------------------------------
    # Step 2: Clean the data before downsampling
    # --------------------------------------------------------------------------
    df = raw_df.copy()

    # 2a. Strip whitespace on text columns and standardize label capitalization
    #     to 'Magalang', 'Neutral', and 'Bastos'
    df[label_col] = (
        df[label_col]
        .astype("string")
        .str.strip()
        .str.title()
    )

    # Flag and drop any rows with missing or invalid labels
    valid_mask = df[label_col].isin(VALID_LABELS)
    invalid_rows_df = df[~valid_mask]
    invalid_label_count = len(invalid_rows_df)
    if invalid_label_count > 0:
        print(f"\n[FLAG] Dropping {invalid_label_count} row(s) with missing/invalid labels:")
        print(invalid_rows_df[[thread_col, label_col]])
    df = df[valid_mask].copy()

    # 2b. Remove duplicates based on (context, response), keeping first occurrence
    dedup_subset = [context_col, response_col]
    before_dedup_count = len(df)
    df = df.drop_duplicates(subset=dedup_subset, keep="first").copy()
    duplicate_rows_removed = before_dedup_count - len(df)
    cleaned_row_count = len(df)

    # --------------------------------------------------------------------------
    # Step 3: Print class distribution BEFORE downsampling
    # --------------------------------------------------------------------------
    print_distribution_table(
        df,
        label_col=label_col,
        title="CLASS DISTRIBUTION BEFORE DOWNSAMPLING (CLEANED 3K POOL)",
    )

    # --------------------------------------------------------------------------
    # Step 4: Downscale and balance to 600 total rows using random_state=42
    # --------------------------------------------------------------------------
    bastos_df = df[df[label_col] == "Bastos"].copy()
    magalang_df = df[df[label_col] == "Magalang"].copy()
    neutral_df = df[df[label_col] == "Neutral"].copy()

    minority_combined = len(bastos_df) + len(magalang_df)

    if minority_combined <= TARGET_TOTAL_ROWS:
        # Keep ALL unique Bastos and Magalang rows
        kept_bastos = bastos_df
        kept_magalang = magalang_df

        # Fill the remaining slots up to 600 with randomly sampled Neutral rows
        remaining_slots = TARGET_TOTAL_ROWS - minority_combined
        if remaining_slots > len(neutral_df):
            raise ValueError(
                f"Not enough Neutral rows ({len(neutral_df)}) to fill "
                f"{remaining_slots} remaining slots up to {TARGET_TOTAL_ROWS}."
            )
        sampled_neutral = neutral_df.sample(
            n=remaining_slots, random_state=RANDOM_STATE
        )
    else:
        # Defensive fallback if Bastos + Magalang ever exceeds TARGET_TOTAL_ROWS
        bastos_quota = round(TARGET_TOTAL_ROWS * (len(bastos_df) / minority_combined))
        magalang_quota = TARGET_TOTAL_ROWS - bastos_quota
        kept_bastos = bastos_df.sample(n=bastos_quota, random_state=RANDOM_STATE)
        kept_magalang = magalang_df.sample(n=magalang_quota, random_state=RANDOM_STATE)
        sampled_neutral = neutral_df.iloc[0:0].copy()

    # Combine, shuffle with random_state=42, and reset index
    balanced_df = pd.concat(
        [kept_magalang, kept_bastos, sampled_neutral], ignore_index=True
    )
    balanced_df = (
        balanced_df.sample(frac=1.0, random_state=RANDOM_STATE)
        .reset_index(drop=True)
    )

    # Preserve exact original column ordering
    balanced_df = balanced_df[original_columns]

    # --------------------------------------------------------------------------
    # Step 5: Export as Empathy_datasets_labelled_balanced_600.csv (utf-8-sig)
    # --------------------------------------------------------------------------
    balanced_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    # --------------------------------------------------------------------------
    # Step 6: Verification Summary (read back saved file to confirm invariants)
    # --------------------------------------------------------------------------
    verified_df = pd.read_csv(OUTPUT_CSV, encoding="utf-8-sig")
    final_row_count = len(verified_df)
    final_duplicates = int(verified_df.duplicated(subset=dedup_subset).sum())
    final_invalid_labels = int((~verified_df[label_col].isin(VALID_LABELS)).sum())

    assert final_row_count == TARGET_TOTAL_ROWS, (
        f"Expected {TARGET_TOTAL_ROWS} rows, got {final_row_count}"
    )
    assert final_duplicates == 0, (
        f"Expected 0 duplicates on {dedup_subset}, found {final_duplicates}"
    )
    assert final_invalid_labels == 0, (
        f"Expected 0 invalid labels, found {final_invalid_labels}"
    )
    assert list(verified_df.columns) == original_columns, (
        f"Column mismatch: {list(verified_df.columns)} != {original_columns}"
    )

    print("\n" + "=" * 72)
    print("BALANCED DATASET VERIFICATION SUMMARY")
    print("=" * 72)
    print(f"Input file                           : {INPUT_CSV.name}")
    print(f"Output file                          : {OUTPUT_CSV.name} (encoding='utf-8-sig')")
    print(f"Initial row count                    : {initial_row_count:,}")
    print(f"Invalid/missing label rows removed   : {invalid_label_count:,}")
    print(f"Duplicate (context, response) removed: {duplicate_rows_removed:,}")
    print(f"Total rows removed during cleaning   : {invalid_label_count + duplicate_rows_removed:,}")
    print(f"Cleaned pool row count               : {cleaned_row_count:,}")
    print(f"Final balanced row count             : {final_row_count:,} (TARGET = {TARGET_TOTAL_ROWS:,} - PASS)")
    print(f"Duplicate (context, response) check  : {final_duplicates} duplicates (ZERO DUPLICATES - PASS)")
    print(f"Preserved columns                    : {list(verified_df.columns)}")

    print_distribution_table(
        verified_df,
        label_col=label_col,
        title="FINAL CLASS DISTRIBUTION AFTER BALANCING (600 ROWS)",
    )

    # Breakdown by category (counts and row-wise percentages within each class)
    print(f"\nFINAL CLASS BREAKDOWN BY '{category_col}':")
    print("-" * 72)
    crosstab_counts = pd.crosstab(
        verified_df[label_col],
        verified_df[category_col],
        margins=True,
        margins_name="Total",
    )
    # Reorder rows to Magalang, Neutral, Bastos, Total
    ordered_rows = [lbl for lbl in VALID_LABELS if lbl in crosstab_counts.index] + ["Total"]
    crosstab_counts = crosstab_counts.loc[ordered_rows]
    print(crosstab_counts.to_string())

    print("\nCategory Share Within Each Label (%):")
    print("-" * 72)
    crosstab_pct = (
        pd.crosstab(
            verified_df[label_col],
            verified_df[category_col],
            normalize="index",
        )
        * 100.0
    ).loc[[lbl for lbl in VALID_LABELS if lbl in verified_df[label_col].unique()]]
    print(crosstab_pct.round(2).to_string())
    print("=" * 72)


if __name__ == "__main__":
    main()
