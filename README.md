# EMPATHY

## Culturally Aware Politeness Recognition in Filipino Online Conversations

This study classifies replies in Filipino online conversations as **Magalang** (polite), **Neutral**, or **Bastos** (impolite). It compares TF-IDF with logistic regression against fine-tuned XLM-RoBERTa and examines errors involving cues such as honorifics, teasing, and nonstandard spelling.

**Authors** · Jerry King Deveza, Jose Gabriel Espineli, Kim Francis Herrera, Ronald Gabriel Leoncio, and Carl Martin Manalo

**Affiliation** · College of Computer Studies, De La Salle University, Manila, Philippines

### Research questions

1. How does fine-tuned XLM-RoBERTa compare with a conventional text classifier on Filipino politeness recognition?
2. What linguistic characteristics appear in the models' classification errors?

## Research framework

```mermaid
flowchart LR
    A["Filipino online conversations"] --> B["Context–response pairs"]
    B --> C["Silver labels for training"]
    B --> D["Human Gold labels for validation and testing"]
    C --> E["Train TF-IDF baseline and XLM-RoBERTa"]
    D --> F["Select models and evaluate on held-out replies"]
    E --> F
    F --> G["Compare performance and analyze errors"]
```

## Data sources and preprocessing

| Source | Material used | Upstream license |
| --- | --- | --- |
| [PinoyExchange (PEx) Conversations](https://huggingface.co/datasets/gabtan99/pex-conversations) | Parent posts and replies from the small-talk category | Unknown, as reported in the study |
| [mDIA via SEACrowd](https://huggingface.co/datasets/SEACrowd/mdia) · [mDIA paper](https://arxiv.org/abs/2208.13078) | Tagalog context–response pairs from Reddit | CC BY 4.0 |

The [preprocessing notebook on Google Colab](https://colab.research.google.com/drive/1NqBtgTVWyWI_m4ozOobk7y3yBTTqQaIH?usp=sharing) documents how the sources were converted to context–response pairs. The study sampled 1,500 pairs per source with seed 42, assigned preliminary labels using guideline-based zero-shot prompting, and downsampled Neutral replies to build the 600-record working dataset.

- [Labeled starting pool (3,000 pairs)](empathy_pool_3000.csv)
- [Downsampled dataset (600 pairs)](Empathy_datasets_labelled_balanced_600.csv)

## Annotation and dataset splits

Annotators judged each reply in its conversational context. **Magalang** covers respectful or considerate replies, **Neutral** covers ordinary replies without clear respect or hostility cues, and **Bastos** covers insults, ridicule, or other directed hostility. The [annotation criteria](criteria.png) and [annotation guidelines](guidlines.png) show how cues such as `po`, `opo`, sarcasm, punctuation, and emojis factor into the judgment.

The [blind annotation workbook](to_label_gold_167.xlsx) is the annotation proof of concept. Three annotators independently labeled the 167 Gold replies. The [final Gold CSV](Final_Gold_Label.csv) contains their individual votes and the majority label. There were 135 unanimous decisions and 32 two-vote majorities. All 167 final labels match the majority vote, and Fleiss’ kappa was **0.7669**.

Each conversation thread belongs to a single split.

| Split | Label source | Magalang | Neutral | Bastos | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| [Silver training](train_silver_433.csv) | AI labels | 173 | 182 | 78 | 433 |
| [Gold validation](data/val_gold.csv) | Human majority vote | 28 | 48 | 8 | 84 |
| [Gold test](data/test_gold.csv) | Human majority vote | 28 | 47 | 8 | 83 |

## Reproduce the experiments

Run these commands from the repository root. The first command installs the CUDA 12.8 PyTorch build used for the RTX 50-series setup. Choose a [PyTorch build](https://pytorch.org/get-started/locally/) that matches your hardware. The XLM-RoBERTa training script enables BF16.

```bash
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
```

Use the checked-in training, validation, and test CSVs to reproduce the reported comparison. The optional export command reads the saved XLM-RoBERTa checkpoint and joins its predictions with the baseline export.

```bash
python train_baseline.py
python train_roberta.py
# Optional: merge the test predictions into a single CSV.
python export_roberta_predictions.py
```

| Model | Input and configuration |
| --- | --- |
| TF-IDF + logistic regression, Setup A | Context and reply. Unigrams and bigrams, minimum document frequency of 2, up to 10,000 features, sublinear term frequency, and balanced class weights. Best validation `C = 2.0`. |
| TF-IDF + logistic regression, Setup B | Reply only, with the same features and class weighting. Best validation `C = 1.0`. |
| [XLM-RoBERTa base](https://huggingface.co/FacebookAI/xlm-roberta-base) | Context and reply as a paired input with a 256-token limit. Uses weighted cross-entropy, learning rate `2e-5`, train/evaluation batch sizes of 8/32, weight decay `0.01`, and seed 42. Trains for up to 14 epochs with early stopping after four epochs without an improvement in validation macro F1. |

### Prepare new splits

Run the preparation scripts in a separate checkout if you want to regenerate the dataset from the tracked pool and completed Gold annotations. With scikit-learn 1.7.2, the Gold split script produced 82 validation and 85 test records. The reported experiments use the checked-in 84/83 split.

```bash
python balance_dataset.py
python split_dataset.py
python split_gold.py
```

## Held-out results

All scores are percentages on the same 83 human-labeled Gold test replies. Macro F1 gives each class equal weight.

| Model | Accuracy | Macro F1 | Magalang F1 | Neutral F1 | Bastos F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| TF-IDF + logistic regression, Setup A | 59.04 | 53.87 | 60.00 | 65.91 | 35.71 |
| TF-IDF + logistic regression, Setup B | 59.04 | 55.14 | 64.00 | 65.06 | 36.36 |
| XLM-RoBERTa | 74.70 | 69.41 | 80.00 | 75.61 | 52.63 |

- [Baseline tuning, classification reports, and confusion matrices](logs/baseline_results.txt)
- [XLM-RoBERTa training log](logs/xlmr_trainer_state.json)
- [TF-IDF predictions](logs/tfidf_test_predictions.csv) · [XLM-RoBERTa predictions](logs/roberta_test_predictions.csv) · [Combined predictions](logs/all_test_predictions_83.csv)

XLM-RoBERTa had the highest macro F1. Sixteen of its 21 errors came from Neutral replies assigned to Magalang or Bastos. Test errors included replies with honorifics, playful teasing, and nonstandard spelling.

### Limitations

The evaluation used a single split, three Gold annotators, and eight Bastos test replies. The Silver training labels can contain AI labeling errors. XLM-RoBERTa was evaluated only with paired input, so the effect of adding context was measured only for the TF-IDF baseline. The task measures perceived politeness in text.

### AI use

Generative AI provided the initial Silver labels and supported preprocessing, literature discovery, agreement-method selection, review, drafting, and formatting. The research team independently annotated the Gold examples and took responsibility for the methods, verification, interpretation, and final paper.
