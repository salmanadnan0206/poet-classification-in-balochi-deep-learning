"""
Data Preprocessing for Balochi Poet Classification
Handles data loading, cleaning, splitting, and analysis
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import json
import os
from config import *

def load_data():
    """Load the CSV data with proper encoding"""
    print("Loading data...")
    try:
        # Try UTF-8 first (most common for Urdu/Arabic script)
        df = pd.read_csv(DATA_PATH, encoding='utf-8')
    except UnicodeDecodeError:
        # Fallback to other encodings
        try:
            df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')
        except:
            df = pd.read_csv(DATA_PATH, encoding='latin-1')
    
    print(f"Data loaded successfully. Shape: {df.shape}")
    return df

def clean_data(df):
    """Clean and preprocess the data"""
    print("\nCleaning data...")
    
    # Remove rows with missing values
    initial_count = len(df)
    df = df.dropna()
    print(f"Removed {initial_count - len(df)} rows with missing values")
    
    # Strip whitespace from text and labels
    df['Beyts'] = df['Beyts'].str.strip()
    df['Poet Name'] = df['Poet Name'].str.strip()
    
    # Remove empty strings
    df = df[df['Beyts'].str.len() > 0]
    
    print(f"Final dataset size: {len(df)} verses")
    return df

def analyze_data(df):
    """Analyze and visualize dataset statistics"""
    print("\n" + "="*50)
    print("DATASET ANALYSIS")
    print("="*50)
    
    # Basic statistics
    print(f"\nTotal verses: {len(df)}")
    print(f"Unique poets: {df['Poet Name'].nunique()}")
    
    # Poet distribution
    print("\nPoet Distribution:")
    poet_counts = df['Poet Name'].value_counts()
    for poet, count in poet_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {poet}: {count} verses ({percentage:.1f}%)")
    
    # Text length statistics
    df['text_length'] = df['Beyts'].str.len()
    print(f"\nText Length Statistics:")
    print(f"  Mean: {df['text_length'].mean():.1f} characters")
    print(f"  Min: {df['text_length'].min()} characters")
    print(f"  Max: {df['text_length'].max()} characters")
    print(f"  Median: {df['text_length'].median():.1f} characters")
    
    # Create visualizations
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Poet distribution bar plot
    poet_counts.plot(kind='bar', ax=axes[0], color='skyblue', edgecolor='black')
    axes[0].set_title('Distribution of Verses per Poet', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Poet Name', fontsize=12)
    axes[0].set_ylabel('Number of Verses', fontsize=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].grid(axis='y', alpha=0.3)
    
    # Add count labels on bars
    for i, v in enumerate(poet_counts.values):
        axes[0].text(i, v + 10, str(v), ha='center', va='bottom', fontweight='bold')
    
    # Text length distribution
    axes[1].hist(df['text_length'], bins=30, color='lightcoral', edgecolor='black', alpha=0.7)
    axes[1].set_title('Distribution of Verse Length (Characters)', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Number of Characters', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    viz_path = os.path.join(RESULTS_DIR, 'data_analysis.png')
    plt.savefig(viz_path, dpi=300, bbox_inches='tight')
    print(f"\nVisualization saved to: {viz_path}")
    plt.close()
    
    return df

def encode_labels(df):
    """Encode poet names to numerical labels"""
    print("\nEncoding labels...")
    
    label_encoder = LabelEncoder()
    df['label'] = label_encoder.fit_transform(df['Poet Name'])
    
    # Create label mapping
    label_mapping = {idx: name for idx, name in enumerate(label_encoder.classes_)}
    
    print("Label mapping:")
    for idx, name in label_mapping.items():
        print(f"  {idx}: {name}")
    
    # Save label mapping
    mapping_path = os.path.join(OUTPUT_DIR, 'label_mapping.json')
    with open(mapping_path, 'w', encoding='utf-8') as f:
        json.dump(label_mapping, f, ensure_ascii=False, indent=2)
    print(f"Label mapping saved to: {mapping_path}")
    
    return df, label_encoder, label_mapping

def split_data(df):
    """Split data into train, validation, and test sets with stratification"""
    print(f"\nSplitting data (Train: {TRAIN_RATIO*100:.0f}%, Val: {VAL_RATIO*100:.0f}%, Test: {TEST_RATIO*100:.0f}%)...")
    
    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        df,
        test_size=TEST_RATIO,
        random_state=RANDOM_SEED,
        stratify=df['label']
    )
    
    # Second split: train vs val
    val_ratio_adjusted = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio_adjusted,
        random_state=RANDOM_SEED,
        stratify=train_val_df['label']
    )
    
    print(f"Train set: {len(train_df)} verses")
    print(f"Validation set: {len(val_df)} verses")
    print(f"Test set: {len(test_df)} verses")
    
    # Verify stratification
    print("\nClass distribution in each split:")
    for split_name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
        print(f"\n{split_name}:")
        for poet in df['Poet Name'].unique():
            count = len(split_df[split_df['Poet Name'] == poet])
            percentage = (count / len(split_df)) * 100
            print(f"  {poet}: {count} ({percentage:.1f}%)")
    
    # Save splits
    train_path = os.path.join(OUTPUT_DIR, 'train.csv')
    val_path = os.path.join(OUTPUT_DIR, 'val.csv')
    test_path = os.path.join(OUTPUT_DIR, 'test.csv')
    
    train_df.to_csv(train_path, index=False, encoding='utf-8')
    val_df.to_csv(val_path, index=False, encoding='utf-8')
    test_df.to_csv(test_path, index=False, encoding='utf-8')
    
    print(f"\nSplits saved to:")
    print(f"  Train: {train_path}")
    print(f"  Val: {val_path}")
    print(f"  Test: {test_path}")
    
    return train_df, val_df, test_df

def main():
    """Main preprocessing pipeline"""
    print("="*50)
    print("BALOCHI POET CLASSIFICATION - DATA PREPROCESSING")
    print("="*50)
    
    # Load data
    df = load_data()
    
    # Clean data
    df = clean_data(df)
    
    # Analyze data
    df = analyze_data(df)
    
    # Encode labels
    df, label_encoder, label_mapping = encode_labels(df)
    
    # Split data
    train_df, val_df, test_df = split_data(df)
    
    print("\n" + "="*50)
    print("PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("="*50)
    
    return train_df, val_df, test_df, label_mapping

if __name__ == "__main__":
    main()
