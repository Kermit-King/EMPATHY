# EMPATHY

Conversational empathy and politeness classification dataset & preprocessing pipeline (`Magalang`, `Neutral`, `Bastos`) using `xlm-roberta-base`.

## Installation

Follow the two-step installation below to set up the environment:

```bash
# 1. Install PyTorch (CUDA 12.8 for RTX 50-series; adjust for your hardware)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 2. Install remaining dependencies
pip install -r requirements.txt
```

## Verify Installation

To verify PyTorch CUDA support and pre-cache `xlm-roberta-base`:

```bash
python -c "
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0))
print('Compute capability:', torch.cuda.get_device_capability(0))

model_id = 'xlm-roberta-base'
AutoTokenizer.from_pretrained(model_id)
AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=3)
print('Success: xlm-roberta-base is cached and ready!')
"
```

## Dataset Pipeline

1. **Clean, Downsample, and Balance (`balance_dataset.py`)**
   Processes `empathy_pool_3000.csv` (standardizes labels, removes invalid/duplicate entries, and downsamples to 600 rows with `random_state=42`) to produce `Empathy_datasets_labelled_balanced_600.csv`:
   ```bash
   python balance_dataset.py
   ```

2. **Gold / Silver Split (`split_dataset.py`)**
   Splits `Empathy_datasets_labelled_balanced_600.csv` using thread-grouped splitting (`GroupShuffleSplit`, `random_state=42`) into a 30% blind Gold annotation workbook (`to_label_gold_167.xlsx`) and a 70% Silver training set (`train_silver_433.csv` / `train_silver_433.xlsx`):
   ```bash
   python split_dataset.py
   ```
