#!/bin/bash
# Run script to execute the entire pipeline with proper Python configuration

export PYTHONDONTWRITEBYTECODE=1

echo "=================================="
echo "BALOCHI POET CLASSIFICATION"
echo "Complete Training Pipeline"
echo "=================================="

# Step 1: Data Preprocessing
echo -e "\n[1/3] Running Data Preprocessing..."
python3 preprocessing.py
if [ $? -ne 0 ]; then
    echo "Error in preprocessing. Exiting."
    exit 1
fi

# Step 2: Model Training
echo -e "\n[2/3] Running Model Training..."
python3 train_model.py
if [ $? -ne 0 ]; then
    echo "Error in training. Exiting."
    exit 1
fi

# Step 3: Model Evaluation
echo -e "\n[3/3] Running Model Evaluation..."
python3 evaluate_model.py
if [ $? -ne 0 ]; then
    echo "Error in evaluation. Exiting."
    exit 1
fi

echo -e "\n=================================="
echo "PIPELINE COMPLETED SUCCESSFULLY!"
echo"=================================="
echo -e "\nResults saved to: output/results/"
echo "Model saved to: output/model/"

# Optional: Test predictions
read -p "Do you want to test predictions with sample verses? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    python3 predict.py --test-samples
fi
