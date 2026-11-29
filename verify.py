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
