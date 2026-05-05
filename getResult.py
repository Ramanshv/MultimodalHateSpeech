import matplotlib.pyplot as plt
import pandas as pd
from imports import *
# Import all model components and tokenizers from model.py
from model import ReBert, bert, xlnet, wav2vec2, bert_tokenizer, xlnet_tokenizer
import json

# --- Define paths and constants (must match data.py) ---
try:
    df = pd.read_csv('stA_test.csv')
except FileNotFoundError:
    print("FATAL ERROR: 'stA_test.csv' not found.")
    print("Please run 'prepare_csv.py' first to create it.")
    exit()

# ASSUMPTION: 'stA_test.csv' has columns 'text', 'filename' (for image), and 'audio_filename'
df['text'] = df['text'].fillna('')

X_text = df['text'].tolist()
X_img_filename = df['filename'].tolist()
try:
    X_audio_filename = df['audio_filename'].tolist() # --- NEW AUDIO ADDITION ---
except KeyError:
    print("FATAL ERROR: Column 'audio_filename' not found in 'stA_test.csv'.")
    print("Please ensure 'prepare_csv.py' ran correctly and created this column.")
    exit()
    
# This 'filenames' list is used for the output JSON keys
# We strip the extension to get the ID, e.g., "12345.jpg" -> "12345"
json_filenames = [os.path.splitext(f)[0] for f in X_img_filename]

imgSrcPath = 'imagedataset/subTaskA/'
audioSrcPath = 'audiodataset/subTaskA/' # --- NEW AUDIO ADDITION ---
TARGET_SAMPLE_RATE = 16000
MAX_AUDIO_LEN = 80000
# --- End definitions ---

# --- This Dataset class is now consistent with data.py, but for testing (no labels) ---
class CustomTestDataset(Dataset):
    def __init__(self, X_text, X_image_paths, X_audio_paths, file_ids, tokenizer0, tokenizer1, max_token_len=512):
        self.X = X_text
        self.images = X_image_paths
        self.audios = X_audio_paths
        self.file_ids = file_ids
        self.tokenizer0 = tokenizer0
        self.tokenizer1 = tokenizer1
        self.max_token_len = max_token_len

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        try:
            extracted_text = str(self.X[idx])
            file_id = str(self.file_ids[idx])

            # --- Image Processing ---
            img_path = os.path.join(imgSrcPath, str(self.images[idx]))
            image = cv2.imread(img_path)
            if image is None:
                warnings.warn(f"Failed to read image {img_path}, skipping sample.")
                return None
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, (299, 299))
            image = image.astype(np.float32) / 255.0
            image_tensor = torch.tensor(image).permute(2,0,1)

            # --- Audio Processing ---
            audio_path = os.path.join(audioSrcPath, str(self.audios[idx]))
            waveform, sample_rate = torchaudio.load(audio_path)
            if sample_rate != TARGET_SAMPLE_RATE:
                resampler = T.Resample(orig_freq=sample_rate, new_freq=TARGET_SAMPLE_RATE)
                waveform = resampler(waveform)
            if waveform.shape[0] > 1:
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            if waveform.shape[1] < MAX_AUDIO_LEN:
                pad_len = MAX_AUDIO_LEN - waveform.shape[1]
                waveform = F.pad(waveform, (0, pad_len))
            else:
                waveform = waveform[:, :MAX_AUDIO_LEN]
            audio_tensor = waveform.squeeze(0)

            # --- BERT encoding ---
            enc0 = self.tokenizer0.encode_plus(
                text=extracted_text, add_special_tokens=True, max_length=self.max_token_len,
                padding='max_length', truncation=True, return_attention_mask=True, return_tensors='pt'
            )

            # --- XLNet encoding ---
            enc1 = self.tokenizer1.encode_plus(
                text=extracted_text, add_special_tokens=True, max_length=self.max_token_len,
                padding='max_length', truncation=True, return_attention_mask=True, return_tensors='pt'
            )

            return dict(
                input_ids0=enc0['input_ids'].flatten(),
                attention_mask0=enc0['attention_mask'].flatten(),
                input_ids1=enc1['input_ids'].flatten(),
                attention_mask1=enc1['attention_mask'].flatten(),
                image=image_tensor,
                waveform=audio_tensor,
                file_id=file_id
            )
        except Exception as e:
            warnings.warn(f"Error processing item at index {idx} ({self.file_ids[idx]}): {e}")
            return None

def test_collate_fn(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        # Return None to indicate an empty batch
        return None

    images = torch.stack([b['image'] for b in batch]).float()
    ids0 = torch.stack([b['input_ids0'] for b in batch])
    mask0 = torch.stack([b['attention_mask0'] for b in batch])
    ids1 = torch.stack([b['input_ids1'] for b in batch])
    mask1 = torch.stack([b['attention_mask1'] for b in batch])
    waveforms = torch.stack([b['waveform'] for b in batch])
    file_ids = [b['file_id'] for b in batch]
    
    return ids0, mask0, ids1, mask1, images, waveforms, file_ids

# --- Create Test Loader ---
print("Loading test data...")
testset = CustomTestDataset(
    X_text, X_img_filename, X_audio_filename, json_filenames,
    bert_tokenizer, xlnet_tokenizer
)
test_dataloader = DataLoader(testset, batch_size=16, shuffle=False, collate_fn=test_collate_fn, num_workers=2)
print("Test DataLoader created.")


def test_model(model, dataloader):
    model = model.to(device)
    
    # --- Load the correct model state ---
    try:
        model.load_state_dict(torch.load('best_model.pth', map_location=device))
        print("Loaded 'best_model.pth' successfully.")
    except FileNotFoundError:
        print("FATAL ERROR: 'best_model.pth' not found.")
        print("Please run 'train.py' first to train the model.")
        exit()

    fileid_list, prediction_list = [], []
    model.eval()
    with torch.no_grad():
        loop = tqdm(dataloader, total=len(dataloader), desc='Test')
        
        for batch_data in loop:
            if batch_data is None:
                continue
                
            ids0, mask0, ids1, mask1, images, waveforms, file_ids = batch_data

            # Move to device
            ids0, mask0, ids1, mask1, images, waveforms = \
                ids0.to(device), mask0.to(device), ids1.to(device), \
                mask1.to(device), images.to(device), waveforms.to(device)

            # --- Correct model call ---
            out = model(ids0, mask0, ids1, mask1, images, waveforms)

            # Get probabilities and append
            probs = F.softmax(out, 1).cpu().detach().numpy()
            prediction_list.extend(probs)
            fileid_list.extend(file_ids)

    predictions_array = np.array(prediction_list)
    predicted_labels = predictions_array.argmax(1)
    predicted_labels = [int(x) for x in predicted_labels]

    # Create JSON file
    result = dict(zip(fileid_list, predicted_labels))
    with open('resultSubmission.json', 'w') as f:
        json.dump(result, f, indent=4)
    
    print("Inference complete. Results saved to resultSubmission.json")


# --- Instantiate the full model ---
print("Instantiating model...")
model = ReBert(bert, xlnet, wav2vec2).to(device)

# --- Run Inference ---
test_model(model, test_dataloader)

