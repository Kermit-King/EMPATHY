import numpy as np
import pandas as pd
import torch
from torch import nn
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)

# --- 1. Configuration ---
MODEL_ID = "xlm-roberta-base"
LABEL2ID = {"Magalang": 0, "Neutral": 1, "Bastos": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Paths to Silver training set and Gold Val/Test splits
TRAIN_PATH = "train_silver_433.csv"
VAL_PATH = "data/val_gold.csv"
TEST_PATH = "data/test_gold.csv"

# --- 2. Load Data ---
def load_split(path: str) -> Dataset:
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "label" in df.columns:
        label_col = "label"
    elif "Final_Label" in df.columns:
        label_col = "Final_Label"
    else:
        raise ValueError(f"Could not find 'label' or 'Final_Label' column in {path}. Found: {list(df.columns)}")

    df["label"] = df[label_col].astype(str).str.strip().str.title().map(LABEL2ID)
    df = df.dropna(subset=["context", "response", "label"])
    df["label"] = df["label"].astype(int)
    return Dataset.from_pandas(df[["context", "response", "label"]], preserve_index=False)

train_ds = load_split(TRAIN_PATH)
val_ds = load_split(VAL_PATH)
test_ds = load_split(TEST_PATH)

# Compute class weights from training set to handle imbalance
y_train = np.array(train_ds["label"])
class_weights = compute_class_weight(
    class_weight="balanced", classes=np.array([0, 1, 2]), y=y_train
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)
print("Class weights (Magalang, Neutral, Bastos):", class_weights)

# --- 3. Tokenize (Context + Response Pair) ---
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

def tokenize_fn(batch):
    return tokenizer(
        batch["context"],
        batch["response"],
        truncation=True,
        max_length=256,
    )

train_ds = train_ds.map(tokenize_fn, batched=True)
val_ds = val_ds.map(tokenize_fn, batched=True)
test_ds = test_ds.map(tokenize_fn, batched=True)

# --- 4. Custom Trainer with Weighted Loss ---
class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=class_weights_tensor.to(logits.device))
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }

# --- 5. Initialize Model & Training Arguments ---
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_ID,
    num_labels=3,
    id2label=ID2LABEL,
    label2id=LABEL2ID,
)

training_args = TrainingArguments(
    output_dir="./results/xlmr_politeness",  
    eval_strategy="epoch",                  
    save_strategy="epoch",                   
    learning_rate=2e-5,                      
    per_device_train_batch_size=8,           # model processes n samples at a time
    per_device_eval_batch_size=32,           # evaluates n samples at a time
    num_train_epochs=14,                     # Max full passes over train_ds
    weight_decay=0.01,                       # L2 regularization to reduce overfitting
    warmup_steps=0.1,                        # Linearly ramp LR over first 10% of steps
    bf16=True,                              
    load_best_model_at_end=True,             # Reload the best checkpoint when training ends
    metric_for_best_model="macro_f1",        # Validation metric used to pick the best model
    greater_is_better=True,                  # Higher macro_f1 means a better model
    save_total_limit=1,                      # Only keep the single best checkpoint on disk
    seed=42,                                
    logging_steps=10,                       
    report_to="none",                       
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=4)],
)

# --- 6. Train & Evaluate on Gold Test Set ---
trainer.train()

print("\n--- Final Evaluation on Gold Test Set ---")
test_preds = trainer.predict(test_ds)
y_pred = np.argmax(test_preds.predictions, axis=-1)
y_true = test_preds.label_ids

print(classification_report(y_true, y_pred, target_names=["Magalang", "Neutral", "Bastos"]))
print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

# Export row-level predictions on the 83 Gold Test samples
from pathlib import Path
Path("logs").mkdir(parents=True, exist_ok=True)
probs = torch.softmax(torch.tensor(test_preds.predictions), dim=-1).numpy()
raw_test_df = pd.read_csv(TEST_PATH, encoding="utf-8-sig")
roberta_out = pd.DataFrame({
    "row_id": range(1, len(raw_test_df) + 1),
    "thread_id": raw_test_df["thread_id"],
    "category": raw_test_df["category"],
    "context": raw_test_df["context"],
    "response": raw_test_df["response"],
    "true_label": [ID2LABEL[int(i)] for i in y_true],
    "roberta_pred": [ID2LABEL[int(i)] for i in y_pred],
    "roberta_correct": y_pred == y_true,
    "roberta_prob_Magalang": probs[:, 0].round(4),
    "roberta_prob_Neutral": probs[:, 1].round(4),
    "roberta_prob_Bastos": probs[:, 2].round(4),
})
roberta_out.to_csv("logs/roberta_test_predictions.csv", index=False, encoding="utf-8-sig")
print("Saved row-level XLM-RoBERTa predictions to logs/roberta_test_predictions.csv")

# Save the best model locally for inference
trainer.save_model("./saved_models/xlmr_best")
tokenizer.save_pretrained("./saved_models/xlmr_best")
