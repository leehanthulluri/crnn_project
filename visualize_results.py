import torch
import os
import random
import matplotlib.pyplot as plt
from PIL import Image
from config import Config
from model.crnn import CRNN
from utils.label_encoder import LabelEncoder
from utils.ctc_decoder import CTCDecoder
from dataset.transforms import ResizeAndPad

def visualize(image_dir, num_samples=5):
    device = torch.device(Config.DEVICE)
    encoder = LabelEncoder(Config.CHARACTERS)
    decoder = CTCDecoder(encoder)
    
    # Load Model
    model = CRNN(len(encoder), Config.HIDDEN_SIZE).to(device)
    if os.path.exists(Config.BEST_MODEL_PATH):
        model.load_state_dict(torch.load(Config.BEST_MODEL_PATH, map_location=device))
        print(f"Loaded model from {Config.BEST_MODEL_PATH}")
    else:
        print("Warning: No model found. Using random weights.")
    
    model.eval()
    transform = ResizeAndPad(Config.IMAGE_H)
    
    # Get images
    image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.jpg', '.png'))]
    if not image_files:
        print("No images found.")
        return
        
    samples = random.sample(image_files, min(num_samples, len(image_files)))
    
    plt.figure(figsize=(15, 6))
    
    for i, filename in enumerate(samples):
        img_path = os.path.join(image_dir, filename)
        img = Image.open(img_path).convert('L')
        
        # Inference
        img_tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            preds = model(img_tensor)
            decoded = decoder.greedy_decode(preds)
            prediction = decoded[0]
            
        # Plot
        ax = plt.subplot(1, num_samples, i + 1)
        ax.imshow(img, cmap='gray')
        ax.set_title(f"Pred: {prediction}")
        ax.axis('off')
        
    plt.tight_layout()
    save_path = os.path.join(Config.PROJECT_ROOT, 'visualization.png')
    plt.savefig(save_path)
    print(f"Visualization saved to {save_path}")

if __name__ == "__main__":
    if hasattr(Config, 'TEST_DIR'):
        visualize(Config.TEST_DIR)
    else:
        print("Config.TEST_DIR not set.")
