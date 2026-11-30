"""
TF-IDF + Logistic Regression Baseline for Conversational Politeness Classification.

This standalone script trains and evaluates a leakage-free TF-IDF + Logistic
Regression baseline on the EMPATHY dataset (classes: Magalang, Neutral, Bastos)
using the exact Silver Train / Gold Validation / Gold Test splits used by
`train_roberta.py`:

- Train : train_silver_433.csv  (Silver labels in column `label`)
- Val   : data/val_gold.csv     (Adjudicated Gold labels in column `Final_Label`)
- Test  : data/test_gold.csv    (Adjudicated Gold labels in column `Final_Label`)

Two input setups are evaluated cleanly:
- Setup A (context + response): Concatenates `context` and `response` to mirror
  the paired input used in `train_roberta.py`.
- Setup B (response only): Uses only `response` to test whether bag-of-words
  generalizes better without parent-comment noise.

For each setup:
1. Fits a scikit-learn `Pipeline` (`TfidfVectorizer` -> `LogisticRegression`)
   strictly on the Silver Train split for each candidate regularization value
   `C` in [0.1, 0.5, 1.0, 2.0, 5.0].
2. Tunes `C` strictly on the Gold Validation split, selecting the best `C` by
   Macro F1 (Test is never touched during fitting or hyperparameter selection).
3. Evaluates the winning pipeline once on the held-out Gold Test split and
   prints `classification_report` and `confusion_matrix` in the exact label
   order ["Magalang", "Neutral", "Bastos"].
"""

from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline

# ==============================================================================
# 1. Configuration (Matched to train_roberta.py)
# ==============================================================================
TRAIN_PATH = Path("train_silver_433.csv")
VAL_PATH = Path("data/val_gold.csv")
TEST_PATH = Path("data/test_gold.csv")

LABELS = ["Magalang", "Neutral", "Bastos"]
C_GRID = [0.1, 0.5, 1.0, 2.0, 5.0]
SEED = 42


# ==============================================================================
# 2. Data Loading & Cleaning
# ==============================================================================
def load_split(path: Path) -> pd.DataFrame:
    """
    Load a CSV split, standardize the label column (`label` or `Final_Label`),
    strip whitespace, and drop any rows with missing context, response, or label.
    """
    if not path.exists():
        raise FileNotFoundError(f"Dataset split not found: {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")

    # Auto-detect the label column (Silver uses `label`; Gold uses `Final_Label`)
    if "label" in df.columns:
        raw_label_col = "label"
    elif "Final_Label" in df.columns:
        raw_label_col = "Final_Label"
    else:
        raise ValueError(
            f"Could not find 'label' or 'Final_Label' in {path}. "
            f"Available columns: {list(df.columns)}"
        )

    # Ensure required text columns exist
    for col in ("context", "response"):
        if col not in df.columns:
            raise ValueError(f"Missing required column '{col}' in {path}.")

    work_df = df.copy()

    # Strip whitespace and standardize label capitalization; map invalid labels to NA
    work_df["label"] = (
        work_df[raw_label_col]
        .where(work_df[raw_label_col].notna(), None)
        .astype("string")
        .str.strip()
        .str.title()
    )
    work_df.loc[~work_df["label"].isin(LABELS), "label"] = pd.NA

    # Normalize text columns and treat empty/whitespace-only strings as missing
    for col in ("context", "response"):
        work_df[col] = (
            work_df[col]
            .where(work_df[col].notna(), None)
            .astype("string")
            .str.strip()
        )
        work_df.loc[work_df[col] == "", col] = pd.NA

    # Drop any row missing context, response, or a valid label
    before_count = len(work_df)
    work_df = work_df.dropna(subset=["context", "response", "label"]).reset_index(drop=True)
    dropped = before_count - len(work_df)

    # Convert columns back to plain Python strings for scikit-learn compatibility
    work_df["context"] = work_df["context"].astype(str)
    work_df["response"] = work_df["response"].astype(str)
    work_df["label"] = work_df["label"].astype(str)

    print(
        f"Loaded {str(path):<24} | Label col: {raw_label_col:<11} | "
        f"Rows: {len(work_df):>3} (dropped: {dropped})"
    )
    return work_df


# ==============================================================================
# 3. Leakage-Free Pipeline Builder & Evaluation Routine
# ==============================================================================
def build_pipeline(c_value: float) -> Pipeline:
    """
    Build a leakage-free TF-IDF + Logistic Regression pipeline.
    Vectorizer vocabulary and IDF weights are learned strictly inside `.fit()`
    on the training split only.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=10000,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=1000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def build_features(df: pd.DataFrame, mode: str) -> pd.Series:
    """Create the text input series for either Setup A or Setup B."""
    if mode == "context_response":
        # Concatenate context and response with a clean space separator
        return df["context"] + " " + df["response"]
    if mode == "response_only":
        return df["response"]
    raise ValueError(f"Unknown feature mode: {mode}")


def run_setup(
    setup_name: str,
    mode: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict:
    """
    Tune regularization C strictly on Train/Val, select best C by Val Macro F1,
    and run a single final evaluation of the winning pipeline on Gold Test.
    """
    print("\n" + "=" * 72)
    print(f"EVALUATING {setup_name}")
    print("=" * 72)

    X_train = build_features(train_df, mode)
    y_train = train_df["label"]

    X_val = build_features(val_df, mode)
    y_val = val_df["label"]

    X_test = build_features(test_df, mode)
    y_test = test_df["label"]

    # --- Hyperparameter Tuning on Gold Validation Set (Test untouched) ---
    best_c = None
    best_val_f1 = -1.0
    best_val_acc = -1.0
    best_pipeline = None

    print("\nValidation Tuning Results (selecting best C by Macro F1):")
    print("-" * 52)
    print(f"{'C':>6} | {'Val Macro F1':>14} | {'Val Accuracy':>14}")
    print("-" * 52)

    for c in C_GRID:
        pipe = build_pipeline(c_value=c)
        pipe.fit(X_train, y_train)

        val_preds = pipe.predict(X_val)
        val_macro_f1 = f1_score(y_val, val_preds, labels=LABELS, average="macro", zero_division=0)
        val_acc = accuracy_score(y_val, val_preds)

        print(f"{c:>6.1f} | {val_macro_f1:>14.4f} | {val_acc:>14.4f}")

        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            best_val_acc = val_acc
            best_c = c
            best_pipeline = pipe

    print("-" * 52)
    print(
        f"Selected Best C = {best_c} "
        f"(Val Macro F1 = {best_val_f1:.4f}, Val Accuracy = {best_val_acc:.4f})"
    )

    # --- Single Final Evaluation on Held-Out Gold Test Set ---
    test_preds = best_pipeline.predict(X_test)
    test_macro_f1 = f1_score(y_test, test_preds, labels=LABELS, average="macro", zero_division=0)
    test_acc = accuracy_score(y_test, test_preds)

    print(f"\n--- Final Evaluation on Gold Test Set ({setup_name}, C={best_c}) ---")
    print(f"Test Macro F1 : {test_macro_f1:.4f}")
    print(f"Test Accuracy : {test_acc:.4f}\n")

    print("Classification Report:")
    print(
        classification_report(
            y_test,
            test_preds,
            labels=LABELS,
            target_names=LABELS,
            digits=4,
            zero_division=0,
        )
    )

    cm = confusion_matrix(y_test, test_preds, labels=LABELS)
    cm_df = pd.DataFrame(
        cm,
        index=[f"True_{lbl}" for lbl in LABELS],
        columns=[f"Pred_{lbl}" for lbl in LABELS],
    )
    print("Confusion Matrix (label order: ['Magalang', 'Neutral', 'Bastos']):")
    print(cm_df)
    print("\nRaw Confusion Matrix:\n", cm)

    return {
        "setup": setup_name,
        "best_c": best_c,
        "val_macro_f1": best_val_f1,
        "val_acc": best_val_acc,
        "test_macro_f1": test_macro_f1,
        "test_acc": test_acc,
        "test_preds": test_preds,
        "test_probs": best_pipeline.predict_proba(X_test),
        "classes": list(best_pipeline.classes_),
    }


def export_test_predictions(
    test_df: pd.DataFrame,
    setup_a_res: dict,
    setup_b_res: dict,
    out_path: Path = Path("logs/tfidf_test_predictions.csv"),
) -> None:
    """Save row-level TF-IDF predictions for all 83 Gold Test samples."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    export_df = pd.DataFrame(
        {
            "row_id": range(1, len(test_df) + 1),
            "thread_id": test_df["thread_id"] if "thread_id" in test_df.columns else "",
            "category": test_df["category"] if "category" in test_df.columns else "",
            "context": test_df["context"],
            "response": test_df["response"],
            "true_label": test_df["label"],
            "tfidf_setupA_pred": setup_a_res["test_preds"],
            "tfidf_setupA_correct": setup_a_res["test_preds"] == test_df["label"].to_numpy(),
            "tfidf_setupB_pred": setup_b_res["test_preds"],
            "tfidf_setupB_correct": setup_b_res["test_preds"] == test_df["label"].to_numpy(),
        }
    )

    # Include class probabilities for both setups (in Magalang, Neutral, Bastos order)
    for prefix, res in (("tfidf_setupA", setup_a_res), ("tfidf_setupB", setup_b_res)):
        class_to_idx = {cls: i for i, cls in enumerate(res["classes"])}
        for lbl in LABELS:
            export_df[f"{prefix}_prob_{lbl}"] = res["test_probs"][:, class_to_idx[lbl]].round(4)

    export_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(export_df)} row-level TF-IDF test predictions to: {out_path}")


def main() -> None:
    print("=" * 72)
    print("TF-IDF + LOGISTIC REGRESSION BASELINE")
    print("=" * 72)

    # Step 1: Load Silver Train, Gold Validation, and Gold Test splits
    train_df = load_split(TRAIN_PATH)
    val_df = load_split(VAL_PATH)
    test_df = load_split(TEST_PATH)

    # Step 2: Run Setup A (context + response) and Setup B (response only)
    setup_a_res = run_setup(
        setup_name="Setup A (context + response)",
        mode="context_response",
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )
    setup_b_res = run_setup(
        setup_name="Setup B (response only)",
        mode="response_only",
        train_df=train_df,
        val_df=val_df,
        test_df=test_df,
    )
    results = [setup_a_res, setup_b_res]

    # Step 3: Side-by-side comparison summary
    print("\n" + "=" * 72)
    print("SUMMARY COMPARISON (SETUP A vs. SETUP B)")
    print("=" * 72)
    print(
        f"{'Setup':<30} | {'Best C':>6} | {'Val F1':>8} | "
        f"{'Test F1':>8} | {'Test Acc':>8}"
    )
    print("-" * 72)
    for res in results:
        print(
            f"{res['setup']:<30} | {res['best_c']:>6.1f} | "
            f"{res['val_macro_f1']:>8.4f} | {res['test_macro_f1']:>8.4f} | "
            f"{res['test_acc']:>8.4f}"
        )
    print("=" * 72)

    # Step 4: Export row-level predictions for the 83 Gold Test samples
    export_test_predictions(test_df, setup_a_res, setup_b_res)


if __name__ == "__main__":
    main()
