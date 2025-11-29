"""
Model Evaluation for Balochi Poet Classification
Evaluates trained model on test set with comprehensive metrics
"""
import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score, 
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os
from tqdm import tqdm
from config import *

def load_test_data():
    """Load test dataset"""
    print("Loading test data...")
    test_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'test.csv'))
    print(f"Test set size: {len(test_df)}")
    return test_df

def load_model_and_tokenizer():
    """Load trained model and tokenizer"""
    print(f"Loading model from {MODEL_DIR}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(DEVICE)
    model.eval()
    print("Model loaded successfully!")
    return model, tokenizer

def predict(texts, model, tokenizer, batch_size=32):
    """Generate predictions for texts"""
    predictions = []
    confidences = []
    
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
            batch_texts = texts[i:i+batch_size]
            
            encodings = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors='pt'
            )
            
            input_ids = encodings['input_ids'].to(DEVICE)
            attention_mask = encodings['attention_mask'].to(DEVICE)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            
            batch_preds = torch.argmax(logits, dim=-1).cpu().numpy()
            batch_confs = torch.max(probs, dim=-1).values.cpu().numpy()
            
            predictions.extend(batch_preds)
            confidences.extend(batch_confs)
    
    return np.array(predictions), np.array(confidences)

def plot_confusion_matrix(y_true, y_pred, label_mapping):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=[label_mapping[str(i)] for i in range(len(label_mapping))],
        yticklabels=[label_mapping[str(i)] for i in range(len(label_mapping))],
        cbar_kws={'label': 'Count'}
    )
    plt.title('Confusion Matrix - Balochi Poet Classification', fontsize=16, fontweight='bold')
    plt.ylabel('True Poet', fontsize=12)
    plt.xlabel('Predicted Poet', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    cm_path = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: {cm_path}")
    plt.close()

def plot_per_class_metrics(report_dict, label_mapping):
    """Plot per-class performance metrics"""
    poets = [label_mapping[str(i)] for i in range(len(label_mapping))]
    metrics = ['precision', 'recall', 'f1-score']
    
    data = {metric: [] for metric in metrics}
    for i in range(len(label_mapping)):
        for metric in metrics:
            data[metric].append(report_dict[str(i)][metric])
    
    x = np.arange(len(poets))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    for i, metric in enumerate(metrics):
        offset = width * (i - 1)
        bars = ax.bar(x + offset, data[metric], width, label=metric.capitalize())
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}',
                   ha='center', va='bottom', fontsize=9)
    
    ax.set_xlabel('Poet', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Per-Poet Performance Metrics', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(poets, rotation=45, ha='right')
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    metrics_path = os.path.join(RESULTS_DIR, 'per_class_metrics.png')
    plt.savefig(metrics_path, dpi=300, bbox_inches='tight')
    print(f"Per-class metrics plot saved to: {metrics_path}")
    plt.close()

def main():
    """Main evaluation pipeline"""
    print("="*60)
    print("BALOCHI POET CLASSIFICATION - MODEL EVALUATION")
    print("="*60)
    
    # Load label mapping
    with open(os.path.join(OUTPUT_DIR, 'label_mapping.json'), 'r', encoding='utf-8') as f:
        label_mapping = json.load(f)
    
    # Load test data
    test_df = load_test_data()
    
    # Load model
    model, tokenizer = load_model_and_tokenizer()
    
    # Generate predictions
    print("\nGenerating predictions on test set...")
    predictions, confidences = predict(
        test_df['Beyts'].tolist(),
        model,
        tokenizer
    )
    
    # Calculate metrics
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    y_true = test_df['label'].values
    y_pred = predictions
    
    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    print(f"\nOverall Metrics:")
    print(f"  Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    
    # Per-class metrics
    print(f"\n{'='*60}")
    print("DETAILED CLASSIFICATION REPORT")
    print("="*60)
    target_names = [label_mapping[str(i)] for i in range(len(label_mapping))]
    report = classification_report(
        y_true, y_pred,
        target_names=target_names,
        zero_division=0,
        digits=4
    )
    print(report)
    
    # Save report
    report_dict = classification_report(
        y_true, y_pred,
        target_names=target_names,
        output_dict=True,
        zero_division=0
    )
    report_path = os.path.join(RESULTS_DIR, 'classification_report.json')
    with open(report_path, 'w') as f:
        json.dump(report_dict, f, indent=2)
    print(f"\nClassification report saved to: {report_path}")
    
    # Plot confusion matrix
    print("\nGenerating visualizations...")
    plot_confusion_matrix(y_true, y_pred, label_mapping)
    
    # Plot per-class metrics
    plot_per_class_metrics(report_dict, label_mapping)
    
    # Analyze misclassifications
    print(f"\n{'='*60}")
    print("MISCLASSIFICATION ANALYSIS")
    print("="*60)
    
    misclassified = test_df[y_true != y_pred].copy()
    misclassified['predicted_label'] = y_pred[y_true != y_pred]
    misclassified['confidence'] = confidences[y_true != y_pred]
    
    print(f"\nTotal misclassifications: {len(misclassified)} / {len(test_df)} ({len(misclassified)/len(test_df)*100:.2f}%)")
    
    if len(misclassified) > 0:
        print("\nSample misclassifications:")
        for i, row in misclassified.head(5).iterrows():
            true_poet = label_mapping[str(row['label'])]
            pred_poet = label_mapping[str(row['predicted_label'])]
            print(f"\n  Verse: {row['Beyts'][:80]}...")
            print(f"  True: {true_poet} | Predicted: {pred_poet} | Confidence: {row['confidence']:.3f}")
        
        # Save misclassifications
        misc_path = os.path.join(RESULTS_DIR, 'misclassifications.csv')
        misclassified.to_csv(misc_path, index=False, encoding='utf-8')
        print(f"\nAll misclassifications saved to: {misc_path}")
    
    # Save summary
    summary = {
        'test_size': len(test_df),
        'accuracy': float(accuracy),
        'weighted_precision': float(precision),
        'weighted_recall': float(recall),
        'weighted_f1': float(f1),
        'misclassifications': len(misclassified),
        'misclassification_rate': float(len(misclassified) / len(test_df))
    }
    
    summary_path = os.path.join(RESULTS_DIR, 'evaluation_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"\n{'='*60}")
    print("EVALUATION COMPLETED SUCCESSFULLY!")
    print("="*60)
    print(f"Results saved to: {RESULTS_DIR}")
    
    return summary

if __name__ == "__main__":
    main()
