"""
Configuration file for Balochi Poet Classification
"""
import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "Data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(OUTPUT_DIR, "model")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")

# Create directories if they don't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Model Configuration
MODEL_NAME = "xlm-roberta-base"  # Best for multilingual including Urdu/Arabic script
# Alternative: "bert-base-multilingual-cased" (faster but slightly lower performance)

# Training Hyperparameters
MAX_LENGTH = 128  # Maximum sequence length for tokenization
BATCH_SIZE = 16  # Adjust based on GPU memory (8 for smaller GPUs, 32 for larger)
LEARNING_RATE = 2e-5  # Standard learning rate for BERT fine-tuning
NUM_EPOCHS = 10  # Maximum epochs with early stopping
WARMUP_STEPS = 500  # Warmup steps for learning rate scheduler
WEIGHT_DECAY = 0.01  # L2 regularization

# Early Stopping
EARLY_STOPPING_PATIENCE = 3  # Stop if no improvement for 3 epochs
EARLY_STOPPING_METRIC = "f1"  # Monitor F1 score for early stopping

# Data Split Ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Random Seed for reproducibility
RANDOM_SEED = 42

# Evaluation
EVALUATION_STRATEGY = "epoch"  # Evaluate at the end of each epoch
SAVE_STRATEGY = "epoch"  # Save model at the end of each epoch
SAVE_TOTAL_LIMIT = 3  # Keep only best 3 checkpoints

# Device
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Configuration loaded. Using device: {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
