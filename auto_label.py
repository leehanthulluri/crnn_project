import os
import torch
import csv
from PIL import Image
from tqdm import tqdm
from config import Config
from model.crnn import CRNN
from utils.label_encoder import LabelEncoder
from utils.ctc_decoder import CTCDecoder
from dataset.transforms import ResizeAndPad

def auto_label(image_dir, save_path):
    device = torch.device(Config.DEVICE)
    encoder = LabelEncoder(Config.CHARACTERS)
    decoder = CTCDecoder(encoder)
    
    # Load Model
    model = CRNN(len(encoder), Config.HIDDEN_SIZE).to(device)
    if os.path.exists(Config.BEST_MODEL_PATH):
        model.load_state_dict(torch.load(Config.BEST_MODEL_PATH, map_location=device))
        print(f"Loaded model from {Config.BEST_MODEL_PATH}")
    else:
        print("Error: No checkpoint found. Cannot auto-label without a trained model.")
        return

    model.eval()
    transform = ResizeAndPad(Config.IMAGE_H)
    
    results = []
    
    # Get all images
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"Found {len(image_files)} images to label.")
    
    with torch.no_grad():
        for filename in tqdm(image_files, desc="Labeling"):
            img_path = os.path.join(image_dir, filename)
            try:
                img = Image.open(img_path).convert('L')
                img_tensor = transform(img).unsqueeze(0).to(device)
                
                preds = model(img_tensor)
                decoded = decoder.greedy_decode(preds)
                pred_text = decoded[0]
                
                results.append((filename, pred_text))
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                
    # Save to CSV
    with open(save_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['filename', 'label'])
        writer.writerows(results)
        
    print(f"Saved {len(results)} labels to {save_path}")

if __name__ == "__main__":
    save_file = os.path.join(os.path.dirname(Config.TEST_DIR), 'test_labels.csv')
    print(f"Starting auto-labeling for directory: {Config.TEST_DIR}")
    auto_label(Config.TEST_DIR, save_file)
