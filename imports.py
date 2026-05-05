import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import transformers
from transformers import AutoModel, BertTokenizerFast
from transformers import BertTokenizerFast as BertTokenizer, BertModel
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
from tqdm import tqdm
import torch.optim as optim
from unidecode import unidecode
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torchvision import models
import cv2
import warnings

# --- AUDIO ADDITIONS ---
import torchaudio
import torchaudio.pipelines
import torchaudio.transforms as T

# --- NEW METRICS ADDITION ---
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score, confusion_matrix
# --- END NEW METRICS ADDITION ---

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.environ["TOKENIZERS_PARALLELISM"] = "false"