import os
import pandas as pd

# --- Configuration ---
IMG_DIR = 'dataset/imagedataset/subTaskA/'
AUDIO_DIR = 'dataset/audiodataset/'
OUTPUT_CSV = 'stA_test.csv'
# --- End Configuration ---

def create_test_csv():
    # 1. Scan image directory and create a list of image files
    print(f"Scanning image directory: {IMG_DIR}")
    if not os.path.exists(IMG_DIR):
        print(f"Error: Image directory not found at {IMG_DIR}")
        return

    image_list = []
    try:
        for img_file in sorted(os.listdir(IMG_DIR)): # Use sorted for consistent order
            if os.path.isfile(os.path.join(IMG_DIR, img_file)):
                image_list.append(img_file)
    except Exception as e:
        print(f"Error scanning image directory: {e}")
        return
        
    if not image_list:
        print(f"Error: No images found in {IMG_DIR}")
        return
    print(f"Found {len(image_list)} images.")

    # 2. Scan audio directory and create a list of audio files
    print(f"Scanning audio directory: {AUDIO_DIR}")
    if not os.path.exists(AUDIO_DIR):
        print(f"Error: Audio directory not found at {AUDIO_DIR}")
        return

    audio_list = []
    try:
        for audio_file in sorted(os.listdir(AUDIO_DIR)): # Use sorted for consistent order
            if os.path.isfile(os.path.join(AUDIO_DIR, audio_file)):
                audio_list.append(audio_file)
    except Exception as e:
        print(f"Error scanning audio directory: {e}")
        return

    if not audio_list:
        print(f"Error: No audio files found in {AUDIO_DIR}")
        return
    print(f"Found {len(audio_list)} audio files.")


    # 3. Pair images with audio files (sequentially, looping audio if needed)
    data_rows = []
    num_images = len(image_list)
    num_audio = len(audio_list)
    
    print(f"Pairing {num_images} images with {num_audio} audio files (looping audio list)...")
    
    for i in range(num_images):
        image_file = image_list[i]
        
        # Use the modulo operator (%) to loop back to the start of the audio list
        # if the image list is longer.
        audio_file = audio_list[i % num_audio] 
        
        # Create the row for the CSV
        data_rows.append({
            'text': 'PLACEHOLDER - YOU MUST EDIT THIS', # IMPORTANT!
            'filename': image_file,
            'audio_filename': audio_file
        })

    print(f"Successfully created {len(data_rows)} pairs.")

    # 4. Create and save the DataFrame
    df = pd.DataFrame(data_rows, columns=['text', 'filename', 'audio_filename'])
    df.to_csv(OUTPUT_CSV, index=False)

    print("\n" + "="*50)
    print(f"SUCCESS: Created '{OUTPUT_CSV}' with {len(df)} entries.")
    print("IMPORTANT: You must now manually open this CSV file and")
    print("replace the placeholder text in the 'text' column")
    print("with your actual test data text.")
    print("="*50)

if __name__ == "__main__":
    create_test_csv()

