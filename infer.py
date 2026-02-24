import argparse
import os
import torch
from PIL import Image
from config import Config
from model.crnn import CRNN
from utils.label_encoder import LabelEncoder
from utils.ctc_decoder import CTCDecoder
from dataset.transforms import ResizeAndPad

def inference(img_path):
    device = torch.device(Config.DEVICE)
    encoder = LabelEncoder(Config.CHARACTERS)
    decoder = CTCDecoder(encoder)
    
    model = CRNN(len(encoder), Config.HIDDEN_SIZE).to(device)
    if os.path.exists(Config.BEST_MODEL_PATH):
        model.load_state_dict(torch.load(Config.BEST_MODEL_PATH, map_location=device))
        print(f"Loaded model from {Config.BEST_MODEL_PATH}")
    else:
        print("Warning: No trained model found. Using random weights.")
    
    model.eval()
    
    transform = ResizeAndPad(Config.IMAGE_H)
    try:
        img = Image.open(img_path).convert('L')
    except Exception as e:
        print(f"Error opening image {img_path}: {e}")
        return

    img_tensor = transform(img).unsqueeze(0).to(device) # (1, 1, 32, W)
    
    with torch.no_grad():
        preds = model(img_tensor) # (T, 1, C)
        
    decoded = decoder.greedy_decode(preds)
    print(f"Predicted: {decoded[0]}")
    return decoded[0]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', type=str, required=True, help='Path to image')
    args = parser.parse_args()
    
    inference(args.image)