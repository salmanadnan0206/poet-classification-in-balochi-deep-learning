# Balochi Poet Classification - Complete Guide

## Project Overview

A deep learning system to classify Balochi poetry couplets by their poet using state-of-the-art transformer models.

### Quick Stats
- **Dataset Size**: 1,670 verses
- **Poets**: 3 (Adam Haqqani 51.5%, M.H. Khalil 40.1%, Mir Ahmed Ali Mir 8.4%)
- **Model**: XLM-RoBERTa (multilingual transformer)
- **Expected Accuracy**: >85%

## Step-by-Step Instructions

### 1. Install Dependencies (5-10 minutes)

```bash
pip install -r requirements.txt
```

**Troubleshooting**: If you encounter NumPy  version issues:
```bash
pip install --force-reinstall "numpy<2.0"
```

### 2. Data Preprocessing (< 1 minute)

```bash
python3 preprocessing.py
```

**What this does**:
- Loads `Data.csv` with proper UTF-8 encoding
- Splits data: 70% train (1,168), 15% val (251), 15% test (251)
- Creates stratified splits (preserves class distribution)
- Generates label mapping and visualizations

**Output**:
- `output/train.csv`, `val.csv`, `test.csv`
- `output/label_mapping.json`
- `output/results/data_analysis.png`

### 3. Model Training (10-30 minutes depending on hardware)

```bash
python3 train_model.py
```

**What this does**:
- Downloads XLM-RoBERTa-base model (~1GB)
- Fine-tunes for poet classification
- Uses weighted loss to handle class imbalance
- Implements early stopping (patience=3 epochs)
- Evaluates on validation set each epoch

**Training Parameters**:
- Batch size: 16
- Learning rate: 2e-5
- Max epochs: 10
- Optimization: AdamW with warmup

**Output**:
- `output/model/` (trained model & tokenizer)
- `output/results/training_metrics.json`
- Training logs showing loss/accuracy per epoch

### 4. Model Evaluation (< 1 minute)

```bash
python3 evaluate_model.py
```

**What this does**:
- Evaluates model on held-out test set
- Generates comprehensive metrics
- Creates visualization plots
- Analyzes misclassifications

**Output**:
- `output/results/confusion_matrix.png`
- `output/results/per_class_metrics.png`
- `output/results/classification_report.json`
- `output/results/evaluation_summary.json`
- `output/results/misclassifications.csv`

### 5. Make Predictions

```bash
# Test with sample verses from each poet
python3 predict.py --test-samples

# Interactive prediction mode
python3 predict.py --interactive
```

## Complete Pipeline (One Command)

Run everything at once:
```bash
chmod +x run_pipeline.sh
./run_pipeline.sh
```

## Using the Trained Model

```python
from predict import PoetPredictor

# Initialize
predictor = PoetPredictor()

# Single prediction
verse = "دست بُرز ءَ اَنت کنال من واہ ءُ زار ءُ زاجरات"
poet, confidence = predictor.predict(verse)
print(f"{poet}: {confidence:.1%}")

# With all probabilities
poet, conf, all_probs = predictor.predict(verse, return_probabilities=True)
for p, prob in all_probs.items():
    print(f"{p}: {prob:.1%}")

# Batch prediction
verses = ["verse1", "verse2", "verse3"]
results = predictor.predict_batch(verses)
```

## Understanding the Results

### Accuracy Metrics

1. **Overall Accuracy**: Percentage of correctly classified verses
2. **Per-Class Metrics**:
   - **Precision**: Of all verses predicted as poet X, how many were actually poet  X?
   - **Recall**: Of all verses by poet X, how many did we find?
   - **F1-Score**: Harmonic mean of precision and recall

### Confusion Matrix

Shows which poets are confused with each other:
- Diagonal = correct predictions
- Off-diagonal = misclassifications
- Darker colors = more verses

### Expected Performance

- Adam Haqqani (860 samples): F1 > 0.90
- M.H. Khalil (670 samples): F1 > 0.85
- Mir Ahmed Ali Mir (140 samples): F1 > 0.75 (fewer training examples)

## Comparing with BiLSTM

If you have BiLSTM results:

| Metric | BiLSTM | XLM-RoBERTa |
|--------|--------|-------------|
| Accuracy | ? | >85% |
| Training Time | ? | 10-30 min |
| Parameters | ~5M | ~270M |
| Multilingual | No | Yes |

**Advantages of XLM-RoBERTa**:
- Pre-trained on massive multilingual data
- Better understanding of Urdu/Arabic script
- Transfer learning from related languages (Urdu, Persian)
- State-of-the-art contextual embeddings

## Configuration

Edit `config.py` to customize:

```python
# Model
MODEL_NAME = "xlm-roberta-base"  # or "bert-base-multilingual-cased"

# Training
BATCH_SIZE = 16  # Reduce if GPU memory issues (try 8 or 4)
LEARNING_RATE = 2e-5
NUM_EPOCHS = 10
MAX_LENGTH = 128  # Max tokens per verse

# Data splits
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
```

## Hardware Notes

**CPU Only** (no GPU):
- Training: ~30-45 minutes
- Inference: ~1 second per verse
- Set `BATCH_SIZE = 8` for faster training

**With GPU** (NVIDIA with CUDA):
- Training: ~10-15 minutes
- Inference: ~0.1 seconds per verse
- Automatic mixed precision (FP16) enabled

Check your device:
```bash
python3 -c "import torch; print(torch.cuda.is_available())"
```

## Troubleshooting

**Issue**: ImportError related to transformers/tensorflow
**Solution**: Set environment variable before running:
```bash
export USE_TF=0
export USE_TORCH=1
python3 train_model.py
```

**Issue**: CUDA out of memory
**Solution**: Reduce BATCH_SIZE in `config.py`:
```python
BATCH_SIZE = 8  # or even 4
```

**Issue**: Model takes too long to download
**Solution**: XLM-RoBERTa is ~1GB. Ensure stable internet. Model is cached after first download.

**Issue**: Low accuracy on Mir Ahmed Ali Mir
**Solution**: Expected due to class imbalance (only 140 samples vs 860). Consider:
- Data augmentation
- Collecting more verses from this poet
- Adjusting class weights in `train_model.py`

## Files Created

```
output/
├── train.csv                           # 1,168 verses
├── val.csv                             # 251 verses  
├── test.csv                            # 251 verses
├── label_mapping.json                  # Poet ID → Name
├── model/
│   ├── config.json                    # Model configuration
│   ├── pytorch_model.bin               # Trained weights (~1GB)
│   ├── tokenizer_config.json          # Tokenizer settings
│   └── special_tokens_map.json        # Special tokens
└── results/
    ├── data_analysis.png               # Dataset visualization
    ├── confusion_matrix.png            # Classification confusion
    ├── per_class_metrics.png           # Per-poet performance
    ├── classification_report.json      # Detailed metrics
    ├── evaluation_summary.json         # Overall results
    ├── misclassifications.csv          # Wrong predictions
    └── training_metrics.json           # Training history
```

## Next Steps

1. **Improve Performance**:
   - Collect more data for Mir Ahmed Ali Mir
   - Try ensemble methods (combine multiple models)
   - Experiment with different learning rates
   - Try XLM-RoBERTa-large (better but slower)

2. **Deploy Model**:
   - Create web API (Flask/FastAPI)
   - Build mobile app interface
   - Integrate into poetry analysis tools

3. **Expand Dataset**:
   - Add more poets
   - Include verse metadata (era, style, themes)
   - Multi-label classification (poet + era)

## Contact & Support

For questions or issues, refer to:
- README.md (this file)
- Implementation plan: `implementation_plan.md`
- Task checklist: `task.md`

Happy classifying! 🎭📚
