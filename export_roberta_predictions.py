"""
Export Row-Level XLM-RoBERTa Predictions on the 83 Gold Test Samples (No Retraining).

Run this script on the machine that has the trained checkpoint saved at
`./saved_models/xlmr_best` (from `train_roberta.py`).

Outputs:
1. `logs/roberta_test_predictions.csv` — row-level XLM-RoBERTa predictions +
   class probabilities for all 83 rows of `data/test_gold.csv`.
2. `logs/all_test_predictions_83.csv` — combined side-by-side table merging
   XLM-RoBERTa and TF-IDF (Setup A & Setup B) predictions when
   `logs/tfidf_test_predictions.csv` is present.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ==============================================================================
# Configuration
# ==============================================================================
MODEL_DIR = Path("./saved_models/xlmr_best")
TEST_PATH = Path("data/test_gold.csv")
TFIDF_PREDS_PATH = Path("logs/tfidf_test_predictions.csv")
ROBERTA_OUT_PATH = Path("logs/roberta_test_predictions.csv")
COMBINED_OUT_PATH = Path("logs/all_test_predictions_83.csv")

LABELS = ["Magalang", "Neutral", "Bastos"]
LABEL2ID = {"Magalang": 0, "Neutral": 1, "Bastos": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
BATCH_SIZE = 32
MAX_LENGTH = 256


def main() -> None:
    if not MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Saved XLM-RoBERTa model not found at '{MODEL_DIR}'. "
            f"Run this script on the machine where `train_roberta.py` saved "
            f"`./saved_models/xlmr_best` (or run `train_roberta.py` first)."
        )

    # 1. Load Gold Test set
    df = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
    label_col = "label" if "label" in df.columns else "Final_Label"
    df["true_label"] = df[label_col].astype(str).str.strip().str.title()
    df["true_id"] = df["true_label"].map(LABEL2ID)
    df = df.dropna(subset=["context", "response", "true_id"]).reset_index(drop=True)
    df["true_id"] = df["true_id"].astype(int)

    # 2. Load saved XLM-RoBERTa model & tokenizer
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading XLM-RoBERTa model from '{MODEL_DIR}' on {device}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    model.eval()

    # 3. Run batched inference matching train_roberta.py tokenization
    all_logits = []
    contexts = df["context"].astype(str).tolist()
    responses = df["response"].astype(str).tolist()

    with torch.no_grad():
        for start in range(0, len(df), BATCH_SIZE):
            enc = tokenizer(
                contexts[start : start + BATCH_SIZE],
                responses[start : start + BATCH_SIZE],
                truncation=True,
                max_length=MAX_LENGTH,
                padding=True,
                return_tensors="pt",
            ).to(device)
            outputs = model(**enc)
            all_logits.append(outputs.logits.float().cpu())

    logits = torch.cat(all_logits, dim=0)
    probs = torch.softmax(logits, dim=-1).numpy()
    y_pred = np.argmax(probs, axis=-1)
    y_true = df["true_id"].to_numpy()

    # 4. Print verification metrics
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    acc = accuracy_score(y_true, y_pred)
    print(f"\n--- XLM-RoBERTa Gold Test Verification ({len(df)} samples) ---")
    print(f"Test Macro F1 : {macro_f1:.4f}")
    print(f"Test Accuracy : {acc:.4f}\n")
    print(classification_report(y_true, y_pred, target_names=LABELS, digits=4))
    print("Confusion Matrix (['Magalang', 'Neutral', 'Bastos']):\n", confusion_matrix(y_true, y_pred))

    # 5. Export row-level XLM-RoBERTa predictions
    ROBERTA_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    roberta_df = pd.DataFrame(
        {
            "row_id": range(1, len(df) + 1),
            "thread_id": df["thread_id"],
            "category": df["category"],
            "context": df["context"],
            "response": df["response"],
            "true_label": df["true_label"],
            "roberta_pred": [ID2LABEL[int(i)] for i in y_pred],
            "roberta_correct": y_pred == y_true,
            "roberta_prob_Magalang": probs[:, 0].round(4),
            "roberta_prob_Neutral": probs[:, 1].round(4),
            "roberta_prob_Bastos": probs[:, 2].round(4),
        }
    )
    roberta_df.to_csv(ROBERTA_OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(roberta_df)} XLM-RoBERTa predictions to: {ROBERTA_OUT_PATH}")

    # 6. Merge with TF-IDF predictions if available
    if TFIDF_PREDS_PATH.exists():
        tfidf_df = pd.read_csv(TFIDF_PREDS_PATH, encoding="utf-8-sig")
        assert len(tfidf_df) == len(roberta_df), (
            f"Row count mismatch: TF-IDF has {len(tfidf_df)} rows vs RoBERTa {len(roberta_df)}"
        )
        assert (tfidf_df["thread_id"].astype(str) == roberta_df["thread_id"].astype(str)).all(), (
            "Row alignment mismatch on thread_id between TF-IDF and RoBERTa predictions!"
        )

        combined_df = pd.concat(
            [
                roberta_df[
                    [
                        "row_id",
                        "thread_id",
                        "category",
                        "context",
                        "response",
                        "true_label",
                        "roberta_pred",
                        "roberta_correct",
                    ]
                ],
                tfidf_df[
                    [
                        "tfidf_setupA_pred",
                        "tfidf_setupA_correct",
                        "tfidf_setupB_pred",
                        "tfidf_setupB_correct",
                    ]
                ],
                roberta_df[
                    [
                        "roberta_prob_Magalang",
                        "roberta_prob_Neutral",
                        "roberta_prob_Bastos",
                    ]
                ],
                tfidf_df[
                    [
                        "tfidf_setupA_prob_Magalang",
                        "tfidf_setupA_prob_Neutral",
                        "tfidf_setupA_prob_Bastos",
                        "tfidf_setupB_prob_Magalang",
                        "tfidf_setupB_prob_Neutral",
                        "tfidf_setupB_prob_Bastos",
                    ]
                ],
            ],
            axis=1,
        )
        combined_df.to_csv(COMBINED_OUT_PATH, index=False, encoding="utf-8-sig")
        print(f"Saved combined RoBERTa + TF-IDF predictions to: {COMBINED_OUT_PATH}")
    else:
        print(
            f"Note: '{TFIDF_PREDS_PATH}' not found; run `python train_baseline.py` "
            f"first to generate the combined comparison CSV."
        )


if __name__ == "__main__":
    main()
