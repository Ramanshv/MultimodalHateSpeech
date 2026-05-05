import pandas as pd
import re

def clean_text(text):
    """Cleans text by lowercasing, removing URLs, non-alphanumeric chars, and extra whitespace."""
    text = str(text).lower()  
    text = re.sub(r'http\S+|www\.\S+', '', text)  # remove URLs
    text = re.sub(r'[^a-zA-Z.!? ]', ' ', text)  # remove non-alphabetic characters except .!?
    text = re.sub(r'\s+', ' ', text)  # remove extra whitespace
    text = text.strip()
    return text

try:
    df = pd.read_csv('multiModalTrainingSetA.csv')
    df['text'] = df['text'].fillna('').apply(clean_text)
    df.to_csv('multiModalTrainingSetA_clean.csv', index=False)
    print("Successfully cleaned 'multiModalTrainingSetA.csv' and saved to 'multiModalTrainingSetA_clean.csv'")
except FileNotFoundError:
    print("Error: 'multiModalTrainingSetA.csv' not found. Please make sure it's in the correct directory.")
except Exception as e:
    print(f"An error occurred: {e}")

