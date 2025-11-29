# Balochi Poet Classification using XLM-RoBERTa

Deep Learning model to classify Balochi poetry couplets by their poet using transformer-based architecture (XLM-RoBERTa).

## Dataset

- **Total Verses**: 1,671
- **Poets**: 3 (Adam Haqqani, M.H. Khalil, Mir Ahmed Ali Mir)
- **Script**: Balochi in Urdu/Arabic script
- **Format**: CSV with columns [`Beyts`, `Poet Name`]

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

```bash
chmod +x run_pipeline.sh
./run_pipeline.sh
```

This will automatically:
- Preprocess data (split into train/val/test)
- Train XLM-RoBERTa model
- Evaluate on test set
- Generate visualizations and metrics

### 3. Individual Steps

**a) Data Preprocessing:**
```bash
python3 preprocessing.py
```

**b) Model Training:**
```bash
python3 train_model.py
```

**c) Model Evaluation:**
```bash
python3 evaluate_model.py
```

**d) Make Predictions:**
```bash
# Test with sample verses
python3 predict.py --test-samples

# Interactive mode
python3 predict.py --interactive
```

## Project Structure

```
.
├── Data.csv                    # Original dataset
├── config.py                   # Configuration and hyperparameters
├── preprocessing.py            # Data preprocessing and splitting
├── train_model.py              # Model training pipeline
├── evaluate_model.py           # Model evaluation and metrics
├── predict.py                  # Inference script for predictions
├── run_pipeline.sh             # Complete pipeline automation script
├── requirements.txt            # Python dependencies
└── output/
    ├── train.csv               # Training set (70%)
    ├── val.csv                 # Validation set (15%)
    ├── test.csv                # Test set (15%)
    ├── label_mapping.json      # Poet name to ID mapping
    ├── model/                  # Trained model checkpoints
    └── results/
        ├── data_analysis.png           # Dataset visualization
        ├── confusion_matrix.png        # Confusion matrix
        ├── per_class_metrics.png       # Per-poet performance
        ├── classification_report.json  # Detailed metrics
        └── evaluation_summary.json     # Overall results
```

## Model Architecture

- **Base Model**: `xlm-roberta-base`
- **Why XLM-RoBERTa?**
  - Multilingual support (100+ languages)
  - Excellent performance on Urdu/Arabic script
  - Better than mBERT for low-resource languages

## Training Configuration

- **Max Sequence Length**: 128 tokens
- **Batch Size**: 16
- **Learning Rate**: 2e-5
- **Epochs**: 10 (with early stopping, patience=3)
- **Optimizer**: AdamW with weight decay (0.01)
- **Loss**: Weighted Cross-Entropy (handles class imbalance)

## Expected Performance

- **Target Accuracy**: >85%
- **F1-Score per Class**: >0.80
- **Training Time**: ~10-30 minutes (depending on hardware)

## Hardware Requirements

- **Minimum**: CPU with 8GB RAM
- **Recommended**: NVIDIA GPU with 8GB+ VRAM (much faster training)
- **Storage**: ~2GB for model weights and dependencies

## Using the Trained Model

```python
from predict import PoetPredictor

# Load model
predictor = PoetPredictor()

# Predict single verse
verse = "دست بُرز ءَ اَنت کنال من واہ ءُ زار ءُ زاجرات"
poet, confidence = predictor.predict(verse)
print(f"Predicted Poet: {poet} (Confidence: {confidence:.2%})")

# Batch prediction
verses = [...list of verses...]
results = predictor.predict_batch(verses)
```

## Troubleshooting

**NumPy Version Conflict:**
```bash
pip install --force-reinstall "numpy<2.0"
```

**CUDA Out of Memory:**
Reduce `BATCH_SIZE` in `config.py` (try 8 or 4)

**Model Not Loading:**
Ensure `output/model` directory exists and contains trained model files

## Performance Metrics

After training, check `output/results/evaluation_summary.json` for:
- Overall accuracy
- Per-class precision, recall, F1-score
- Confusion matrix
- Misclassification analysis

## Citation

If you use this code, please cite:
```
Balochi Poet Classification using XLM-RoBERTa
Deep Learning Project, 2025
```

## License

MIT License - feel free to use and modify for your research!
