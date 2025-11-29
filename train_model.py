"""
Model Training for Balochi Poet Classification
Fine-tunes XLM-RoBERTa for poet classification
"""
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.utils.class_weight import compute_class_weight
import json
import os
from config import *

class PoetDataset(Dataset):
    """Custom Dataset for Balochi poetry"""
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def load_splits():
    """Load train, val, test splits"""
    print("Loading data splits...")
    train_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'train.csv'))
    val_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'val.csv'))
    test_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'test.csv'))
    
    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    return train_df, val_df, test_df

def compute_metrics(pred):
    """Compute evaluation metrics"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='weighted', zero_division=0
    )
    acc = accuracy_score(labels, preds)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def compute_class_weights(train_df):
    """Compute class weights to handle imbalance"""
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(train_df['label']),
        y=train_df['label']
    )
    print("\nClass weights (for imbalance handling):")
    for i, weight in enumerate(class_weights):
        print(f"  Class {i}: {weight:.3f}")
    
    return torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)

class WeightedTrainer(Trainer):
    """Custom Trainer with class weights"""
    def __init__(self, class_weights, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights
    
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits
        
        # Weighted cross-entropy loss
        loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights)
        loss = loss_fct(logits, labels)
        
        return (loss, outputs) if return_outputs else loss

def main():
    """Main training pipeline"""
    print("="*60)
    print("BALOCHI POET CLASSIFICATION - MODEL TRAINING")
    print("="*60)
    print(f"\nModel: {MODEL_NAME}")
    print(f"Device: {DEVICE}")
    
    # Load data
    train_df, val_df, test_df = load_splits()
    
    # Load label mapping
    with open(os.path.join(OUTPUT_DIR, 'label_mapping.json'), 'r', encoding='utf-8') as f:
        label_mapping = json.load(f)
    num_labels = len(label_mapping)
    print(f"\nNumber of classes: {num_labels}")
    
    # Load tokenizer and model
    print(f"\nLoading tokenizer and model from {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels
    )
    model.to(DEVICE)
    print("Model loaded successfully!")
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = PoetDataset(
        train_df['Beyts'].values,
        train_df['label'].values,
        tokenizer,
        MAX_LENGTH
    )
    val_dataset = PoetDataset(
        val_df['Beyts'].values,
        val_df['label'].values,
        tokenizer,
        MAX_LENGTH
    )
    
    # Compute class weights
    class_weights = compute_class_weights(train_df)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=MODEL_DIR,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_STEPS,
        eval_strategy=EVALUATION_STRATEGY,  # Changed from evaluation_strategy
        save_strategy=SAVE_STRATEGY,
        save_total_limit=SAVE_TOTAL_LIMIT,
        load_best_model_at_end=True,
        metric_for_best_model=EARLY_STOPPING_METRIC,
        greater_is_better=True,
        logging_dir=os.path.join(OUTPUT_DIR, 'logs'),
        logging_steps=10,
        seed=RANDOM_SEED,
        fp16=torch.cuda.is_available(),  # Mixed precision training if GPU available
        report_to="none",  # Disable wand b/tensorboard
    )
    
    # Initialize trainer
    trainer = WeightedTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)]
    )
    
    # Train model
    print("\n" + "="*60)
    print("STARTING TRAINING...")
    print("="*60)
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Max epochs: {NUM_EPOCHS}")
    print(f"Early stopping patience: {EARLY_STOPPING_PATIENCE}")
    print("="*60 + "\n")
    
    try:
        train_result = trainer.train()
        
        # Save final model
        print("\nSaving final model...")
        trainer.save_model(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)
        
        # Save training metrics
        metrics_path = os.path.join(RESULTS_DIR, 'training_metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(train_result.metrics, f, indent=2)
        
        print(f"\n{'='*60}")
        print("TRAINING COMPLETED SUCCESSFULLY!")
        print(f"{'='*60}")
        print(f"Model saved to: {MODEL_DIR}")
        print(f"Training metrics saved to: {metrics_path}")
        
        # Final evaluation on validation set
        print("\nFinal validation results:")
        val_results = trainer.evaluate()
        for key, value in val_results.items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
        
        return trainer, model, tokenizer
        
    except Exception as e:
        print(f"\nError during training: {str(e)}")
        raise

if __name__ == "__main__":
    main()
