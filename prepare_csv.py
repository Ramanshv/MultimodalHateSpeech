import os
import pandas as pd
from itertools import cycle

# --- Configuration ---
IMG_DIR = 'dataset/imagedataset/subTaskA/'
AUDIO_DIR = 'dataset/audiodataset/'
OUTPUT_CSV = 'stA_test.csv'
# --- End Configuration ---

def find_files(directory, extensions):
    """Finds all files in a directory with given extensions."""
    files_list = []
    if not os.path.exists(directory):
        print(f"Warning: Directory not found: {directory}")
        return files_list
        
    for root, _, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(tuple(extensions)):
                # We only want the filename, not the full path
                files_list.append(file)
    return files_list

print("Starting to prepare test CSV...")

# 1. Find all image files
img_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
image_files = find_files(IMG_DIR, img_extensions)
if not image_files:
    print(f"FATAL ERROR: No images found in {IMG_DIR}. Cannot create test CSV.")
    exit()
print(f"Found {len(image_files)} image files.")

# 2. Find all audio files
audio_extensions = ['.wav', '.mp3', '.flac', '.m4a']
audio_files = find_files(AUDIO_DIR, audio_extensions)
if not audio_files:
    print(f"FATAL ERROR: No audio files found in {AUDIO_DIR}. Cannot create test CSV.")
    exit()
print(f"Found {len(audio_files)} audio files.")

# 3. Create DataFrame
df = pd.DataFrame()
df['filename'] = image_files # This is the 'filename' column for images

# 4. Pair audio files with images
# Use itertools.cycle to loop back to the beginning of the audio list if we run out
audio_cycler = cycle(audio_files)
# Assign an audio file to every image
df['audio_filename'] = [next(audio_cycler) for _ in image_files]

# 5. Add placeholder text column
# IMPORTANT: You must replace this placeholder text with your real text data.
df['text'] = "PLACEHOLDER - YOU MUST EDIT THIS"

# 6. Save to CSV
try:
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Successfully created '{OUTPUT_CSV}' with {len(df)} entries.")
    print("IMPORTANT: You must now manually edit this CSV to add your 'text' data.")
except Exception as e:
    print(f"Error saving CSV file: {e}")

