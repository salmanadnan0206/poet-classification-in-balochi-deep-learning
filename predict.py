"""
Prediction Script for Balochi Poet Classification
Use trained model to predict poet for new verses
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import json
import os
from config import *

class PoetPredictor:
    """Class for making predictions on new verses"""
    
    def __init__(self, model_dir=MODEL_DIR):
        """Initialize predictor with trained model"""
        print(f"Loading model from {model_dir}...")
        
        # Load label mapping
        label_path = os.path.join(OUTPUT_DIR, 'label_mapping.json')
        with open(label_path, 'r', encoding='utf-8') as f:
            self.label_mapping = json.load(f)
        
        # Load model and tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(DEVICE)
        self.model.eval()
        
        print("Model loaded successfully!")
        print(f"Available poets: {list(self.label_mapping.values())}")
    
    def predict(self, text, return_probabilities=False):
        """
        Predict poet for a single verse
        
        Args:
            text: Balochi verse/couplet
            return_probabilities: If True, return probabilities for all poets
        
        Returns:
            If return_probabilities=False: (poet_name, confidence)
            If return_probabilities=True: (poet_name, confidence, all_probabilities)
        """
        # Tokenize
        encoding = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].to(DEVICE)
        attention_mask = encoding['attention_mask'].to(DEVICE)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)[0]
        
        # Get prediction
        predicted_class = torch.argmax(probs).item()
        confidence = probs[predicted_class].item()
        poet_name = self.label_mapping[str(predicted_class)]
        
        if return_probabilities:
            all_probs = {
                self.label_mapping[str(i)]: float(probs[i].item())
                for i in range(len(self.label_mapping))
            }
            return poet_name, confidence, all_probs
        
        return poet_name, confidence
    
    def predict_batch(self, texts):
        """
        Predict poets for multiple verses
        
        Args:
            texts: List of Balochi verses/couplets
        
        Returns:
            List of tuples (poet_name, confidence)
        """
        results = []
        
        # Tokenize batch
        encodings = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors='pt'
        )
        
        input_ids = encodings['input_ids'].to(DEVICE)
        attention_mask = encodings['attention_mask'].to(DEVICE)
        
        # Predict
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
        
        # Process predictions
        for i in range(len(texts)):
            predicted_class = torch.argmax(probs[i]).item()
            confidence = probs[i][predicted_class].item()
            poet_name = self.label_mapping[str(predicted_class)]
            results.append((poet_name, confidence))
        
        return results

def test_with_samples():
    """Test predictor with sample verses from each poet"""
    print("\n" + "="*60)
    print("TESTING WITH SAMPLE VERSES")
    print("="*60)
    
    # Load test data
    import pandas as pd
    test_df = pd.read_csv(os.path.join(OUTPUT_DIR, 'test.csv'))
    
    # Get label mapping
    with open(os.path.join(OUTPUT_DIR, 'label_mapping.json'), 'r', encoding='utf-8') as f:
        label_mapping = json.load(f)
    
    # Initialize predictor
    predictor = PoetPredictor()
    
    # Test with one sample from each poet
    print("\nTesting predictions:\n")
    for poet_name in set(test_df['Poet Name']):
        # Get a sample verse from this poet
        sample = test_df[test_df['Poet Name'] == poet_name].iloc[0]
        verse = sample['Beyts']
        
        # Predict
        predicted_poet, confidence, all_probs = predictor.predict(
            verse,
            return_probabilities=True
        )
        
        # Display results
        print(f"Verse: {verse[:100]}...")
        print(f"True Poet: {poet_name}")
        print(f"Predicted Poet: {predicted_poet}")
        print(f"Confidence: {confidence:.4f}")
        print(f"All Probabilities:")
        for poet, prob in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
            print(f"  {poet}: {prob:.4f}")
        print(f"Match: {'✓ CORRECT' if predicted_poet == poet_name else '✗ INCORRECT'}")
        print("-" * 60)

def interactive_mode():
    """Interactive mode for manual testing"""
    print("\n" + "="*60)
    print("INTERACTIVE PREDICTION MODE")
    print("="*60)
    print("Enter Balochi verses to predict the poet.")
    print("Type 'quit' or 'exit' to stop.\n")
    
    predictor = PoetPredictor()
    
    while True:
        verse = input("\nEnter verse: ").strip()
        
        if verse.lower() in ['quit', 'exit', 'q']:
            print("Exiting...")
            break
        
        if not verse:
            print("Please enter a verse.")
            continue
        
        try:
            poet, confidence, all_probs = predictor.predict(
                verse,
                return_probabilities=True
            )
            
            print(f"\nPredicted Poet: {poet}")
            print(f"Confidence: {confidence:.4f} ({confidence*100:.2f}%)")
            print("\nAll Probabilities:")
            for p, prob in sorted(all_probs.items(), key=lambda x: x[1], reverse=True):
                bar = '█' * int(prob * 30)
                print(f"  {p:20s} {prob:.4f} {bar}")
        
        except Exception as e:
            print(f"Error during prediction: {str(e)}")

def main():
    """Main function"""
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == '--test-samples':
            test_with_samples()
        elif sys.argv[1] == '--interactive':
            interactive_mode()
        else:
            print(f"Unknown argument: {sys.argv[1]}")
            print("Usage:")
            print("  python predict.py --test-samples    # Test with sample verses")
            print("  python predict.py --interactive     # Interactive prediction mode")
    else:
        # Default: run test samples
        test_with_samples()

if __name__ == "__main__":
    main()
