#!/bin/bash

# This script is updated for the new dataset workflow.
# It ONLY runs the training script ('train.py').
# 'train.py' now loads data from 'data.py', which
# processes the audio folders directly.
#
# We no longer run:
# - cleandata.py (used old CSV)
# - prepare_csv.py (used old CSV)
# - getresult.py (this is for a final test set, not training)

echo "STEP 1: Starting model training..."
echo "This will use the audio folders in 'dataset/audiodataset/'"
echo "and pair them with label-matched images from 'dataset/imagedataset/'"
echo "This will take a while..."

# Run the training script
python3 train.py

# Check if the training script failed
if [ $? -ne 0 ]; then
    echo "Error during training. Exiting."
    exit 1
fi

echo "---------------------------------"
echo "TRAINING COMPLETE!"
echo "Your model is saved to 'best_model.pth'"
echo "Your training history is saved to 'report.csv'"
