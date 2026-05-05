from imports import *
import transformers
from torchvision.models import inception_v3, Inception_V3_Weights

BERT_MODEL_NAME = 'bert-base-uncased'
XLNET_MODEL_NAME = 'xlnet-base-cased'

bert_tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_NAME)
xlnet_tokenizer = transformers.XLNetTokenizer.from_pretrained(XLNET_MODEL_NAME, do_lower_case=True)

bert = BertModel.from_pretrained(BERT_MODEL_NAME, return_dict=True)
xlnet = transformers.XLNetModel.from_pretrained(XLNET_MODEL_NAME)

# --- NEW AUDIO ADDITION ---
# Load Wav2Vec2 model
wav2vec2_bundle = torchaudio.pipelines.WAV2VEC2_BASE
wav2vec2 = wav2vec2_bundle.get_model()
# --- END NEW AUDIO ADDITION ---


# Freeze transformer parameters
for param in bert.parameters():
    param.requires_grad = False
for param in xlnet.parameters():
    param.requires_grad = False
# --- NEW AUDIO ADDITION ---
for param in wav2vec2.parameters():
    param.requires_grad = False
# --- END NEW AUDIO ADDITION ---

class ReBert(nn.Module):
    # --- UPDATED __init__ ---
    def __init__(self, bert, xlnet, wav2vec2):
        super(ReBert, self).__init__()
        self.bert = bert
        self.xlnet = xlnet
        self.wav2vec2 = wav2vec2 # --- NEW AUDIO ADDITION ---

        # Load Inception V3 pretrained weights correctly
        weights = Inception_V3_Weights.DEFAULT
        self.inception = inception_v3(weights=weights)
        self.inception.aux_logits = False
        self.inception.fc = nn.Linear(2048, 512)

        self.dropout = nn.Dropout(0.1)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(768, 512)  # XLNet (base hidden size is 768)
        self.fc0 = nn.Linear(768, 512)  # BERT (base hidden size is 768)
        self.fc_audio = nn.Linear(768, 512) # --- NEW AUDIO ADDITION --- (Wav2Vec2 base hidden size is 768)
        
        self.fc2 = nn.Linear(512*4, 128) # --- UPDATED: 512*3 (Text+Img) + 512 (Audio)
        self.fc3 = nn.Linear(128, 2)  # binary output

    # --- UPDATED forward ---
    def forward(self, ids0, mask0, ids1, mask1, image, waveform):
        # XLNet
        x1 = self.xlnet(ids1, attention_mask=mask1)[0]
        x1 = torch.mean(x1, dim=1) # Mean pooling
        x1 = self.relu(self.fc1(x1))

        # BERT
        x0 = self.bert(ids0, attention_mask=mask0).pooler_output
        x0 = self.relu(self.fc0(x0))

        # Image
        if image.shape[-1] != 299 or image.shape[-2] != 299:
            image = F.interpolate(image, size=(299, 299), mode='bilinear', align_corners=False)
        x2 = self.inception(image)
        # x2 is already (batch_size, 512) from our modified inception.fc
        
        # --- NEW AUDIO ADDITION ---
        # Wav2Vec2
        # wav2vec2 returns tuple, [0] is the hidden states
        x3 = self.wav2vec2(waveform)[0] 
        x3 = torch.mean(x3, dim=1) # Mean pooling
        x3 = self.relu(self.fc_audio(x3))
        # --- END NEW AUDIO ADDITION ---

        # Concatenate features
        x = torch.cat((x0, x1, x2, x3), dim=1) # --- UPDATED ---
        
        x = self.relu(self.fc2(x))
        x = self.fc3(x)  # do NOT apply ReLU at the output
        return x

