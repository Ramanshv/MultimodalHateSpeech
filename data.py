import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
import transformers
from transformers import AutoTokenizer, BertModel, XLNetModel, Wav2Vec2Model
from transformers import BertTokenizerFast as BertTokenizer
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
from tqdm import tqdm
import cv2
import warnings

# --- AUDIO ADDITIONS ---
import torchaudio
import torchaudio.pipelines
import torchaudio.transforms as T
# --- End Audio ---

# --- FIX: IMPORT ALBUMENTATIONS ---
import albumentations as A
from albumentations.pytorch import ToTensorV2
# --- END FIX ---

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# --- Constants for Data Loading ---
BATCH_SIZE = 8
NUM_WORKERS = 4 # Adjust based on your CPU cores (e.g., 2, 4, 8)
IMAGE_SIZE = 299 # For InceptionV3
AUDIO_SAMPLE_RATE = 16000
AUDIO_MAX_LENGTH_SECONDS = 5
AUDIO_MAX_SAMPLES = AUDIO_SAMPLE_RATE * AUDIO_MAX_LENGTH_SECONDS

# --- Tokenizers ---
bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
xlnet_tokenizer = AutoTokenizer.from_pretrained('xlnet-base-cased')

# --- Data Indexing ---
def create_dataset_index(root_dir="dataset"):
    audio_dir = os.path.join(root_dir, "audiodataset")
    image_base_dir = os.path.join(root_dir, "imagedataset", "subTaskA")
    
    # Check if directories exist
    if not os.path.exists(audio_dir):
        print(f"Error: Audio dataset directory not found at {audio_dir}")
        return None, None
    if not os.path.exists(image_base_dir):
        print(f"Error: Image dataset directory not found at {image_base_dir}")
        return None, None

    audio_files_with_labels = []
    
    # Audio Label Mapping
    emotion_to_label = {
        'Angry': 1, 'Sad': 1, 'Disgusted': 1, 'Fearful': 1, # Hateful
        'Happy': 0, 'Neutral': 0, 'Suprised': 0             # Not Hateful
    }

    print("Indexing audio files...")
    for emotion_folder, label in emotion_to_label.items():
        folder_path = os.path.join(audio_dir, emotion_folder)
        if os.path.exists(folder_path):
            for fname in os.listdir(folder_path):
                # Ensure we only grab supported audio files
                if fname.lower().endswith(('.wav', '.mp3', '.flac')):
                    audio_files_with_labels.append({
                        'audio_path': os.path.join(folder_path, fname),
                        'label': label
                    })
        else:
            warnings.warn(f"Warning: Emotion folder '{emotion_folder}' not found at '{folder_path}'. Skipping.")
    print(f"Found {len(audio_files_with_labels)} audio files.")

    # Image Paths
    hate_images_path = os.path.join(image_base_dir, 'Hate Speech')
    no_hate_images_path = os.path.join(image_base_dir, 'No Hate Speech')
    
    if not os.path.exists(hate_images_path):
        print(f"Error: 'Hate Speech' image directory not found at {hate_images_path}")
        return None, None
    if not os.path.exists(no_hate_images_path):
        print(f"Error: 'No Hate Speech' image directory not found at {no_hate_images_path}")
        return None, None
        
    hate_images = [os.path.join(hate_images_path, f) 
                   for f in os.listdir(hate_images_path) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    no_hate_images = [os.path.join(no_hate_images_path, f) 
                      for f in os.listdir(no_hate_images_path) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

    print(f"Found {len(hate_images)} 'Hate Speech' images and {len(no_hate_images)} 'No Hate Speech' images.")

    # Smart Pairing Logic
    paired_data = []
    
    if not hate_images or not no_hate_images:
        print("Error: Not enough images in 'Hate Speech' or 'No Hate Speech' folders for pairing.")
        return None, None
    
    print("Pairing audio with images...")
    for audio_sample in audio_files_with_labels:
        audio_label = audio_sample['label']
        image_to_use = None
        
        if audio_label == 1: # Hateful audio
            image_to_use = np.random.choice(hate_images)
        else: # Not Hateful audio
            image_to_use = np.random.choice(no_hate_images)
            
        paired_data.append({
            'audio_path': audio_sample['audio_path'], 
            'image_path': image_to_use, 
            'label': audio_label, 
            'text': "audio recording"
        })
            
    print(f"Created {len(paired_data)} paired samples.")
    return paired_data, emotion_to_label

# --- Dataset Class ---
class CustomTextDataset(Dataset):
    def __init__(self, data, bert_tokenizer, xlnet_tokenizer, transform=None):
        self.data = data
        self.bert_tokenizer = bert_tokenizer
        self.xlnet_tokenizer = xlnet_tokenizer
        self.transform = transform
        
        self.image_normalize = A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=1.0)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sample = self.data[idx]

        try:
            # Text Processing (Placeholder)
            text = sample['text']
            bert_encoding = self.bert_tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=512,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_tensors='pt'
            )
            xlnet_encoding = self.xlnet_tokenizer.encode_plus(
                text,
                add_special_tokens=True,
                max_length=512,
                padding='max_length',
                truncation=True,
                return_attention_mask=True,
                return_tensors='pt'
            )

            # Image Processing
            image_path = sample['image_path']
            image = cv2.imread(image_path)
            if image is None:
                warnings.warn(f"Warning: Could not load image from {image_path}. Skipping sample.")
                return None

            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE))
            
            image = image.astype(np.float32) / 255.0 

            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']
            else: 
                augmented = self.image_normalize(image=image)
                image = augmented['image']
                image = torch.from_numpy(image).permute(2, 0, 1)

            # Audio Processing
            audio_path = sample['audio_path']
            
            # We explicitly tell torchaudio.load to use 'soundfile'
            waveform, sample_rate = torchaudio.load(audio_path, backend="soundfile")

            if sample_rate != AUDIO_SAMPLE_RATE:
                resampler = T.Resample(orig_freq=sample_rate, new_freq=AUDIO_SAMPLE_RATE)
                waveform = resampler(waveform)

            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            
            if waveform.shape[1] < AUDIO_MAX_SAMPLES:
                padding_needed = AUDIO_MAX_SAMPLES - waveform.shape[1]
                waveform = F.pad(waveform, (0, padding_needed))
            elif waveform.shape[1] > AUDIO_MAX_SAMPLES:
                waveform = waveform[:, :AUDIO_MAX_SAMPLES]
            
            waveform = waveform.squeeze(0)

            labels = torch.tensor(sample['label'], dtype=torch.long)

            return (bert_encoding['input_ids'].squeeze(), bert_encoding['attention_mask'].squeeze(),
                    xlnet_encoding['input_ids'].squeeze(), xlnet_encoding['attention_mask'].squeeze(),
                    image, waveform, labels)

        except Exception as e:
            # Catch any other errors (e.g., corrupt audio file)
            warnings.warn(f"Error processing item at index {idx} (Audio: {sample.get('audio_path')}): {e}. Skipping.")
            return None # Skip this sample

# --- Collate Function ---
def collate_fn(batch):
    # Filter out None items (from skipped samples)
    batch = [b for b in batch if b is not None]
    if not batch:
        # Return empty tensors if the whole batch failed
        return (torch.tensor([]), torch.tensor([]), torch.tensor([]), 
                torch.tensor([]), torch.tensor([]), torch.tensor([]), torch.tensor([]))

    # Unzip the batch
    ids0, mask0, ids1, mask1, images, waveforms, labels = zip(*batch)

    # Stack the tensors
    ids0 = torch.stack(ids0)
    mask0 = torch.stack(mask0)
    ids1 = torch.stack(ids1)
    mask1 = torch.stack(mask1)
    images = torch.stack(images)
    waveforms = torch.stack(waveforms)
    labels = torch.stack(labels)

    return ids0, mask0, ids1, mask1, images, waveforms, labels

# --- Initialize Datasets and DataLoaders ---
all_data, _ = create_dataset_index()

train_dataloader = None
valid_dataloader = None

if all_data:
    train_data, valid_data = train_test_split(all_data, test_size=0.2, random_state=42, stratify=[s['label'] for s in all_data])

    train_transform = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=1.0),
        ToTensorV2()
    ])

    valid_transform = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), max_pixel_value=1.0),
        ToTensorV2()
    ])

    train_dataset = CustomTextDataset(train_data, bert_tokenizer, xlnet_tokenizer, train_transform)
    valid_dataset = CustomTextDataset(valid_data, bert_tokenizer, xlnet_tokenizer, valid_transform)

    train_dataloader = DataLoader(train_dataset, 
                                  batch_size=BATCH_SIZE, 
                                  shuffle=True, 
                                  num_workers=NUM_WORKERS, 
                                  pin_memory=True,
                                  collate_fn=collate_fn) # Use custom collate_fn
    valid_dataloader = DataLoader(valid_dataset, 
                                  batch_size=BATCH_SIZE, 
                                  shuffle=False, 
                                  num_workers=NUM_WORKERS, 
                                  pin_memory=True,
                                  collate_fn=collate_fn) # Use custom collate_fn
else:
    print("Failed to load data, DataLoaders will be None.")