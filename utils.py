from imports import *
import pytesseract
from PIL import Image

def extract_text(path):
  image_path=path
  extractedInformation = pytesseract.image_to_string(Image.open(image_path))
  return unidecode(extractedInformation)

