import argparse
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn import CTCLoss

from config import Config
from dataset.iam_loader import IAMDataset
from dataset.custom_loader import CustomDataset
from dataset.transforms import ResizeAndPad
from model.crnn import CRNN
from utils.label_encoder import LabelEncoder
from utils.ctc_decoder import CTCDecoder
from utils.metrics import compute_cer

import matplotlib.pyplot as plt

def collate_fn(batch):
    imgs, labels = zip(*batch)
    # Pad images to max width in batch
    max_w = max(img.shape[2] for img in imgs)
    
    padded_imgs = []
    for img in imgs:
        # img: (1, 32, W)
        c, h, w = img.shape
        pad_w = max_w - w
        if pad_w > 0:
            # Pad right
            padding = torch.zeros((c, h, pad_w))
            img = torch.cat((img, padding), dim=2)
        padded_imgs.append(img)
        
    imgs = torch.stack(padded_imgs)
    return imgs, labels

def train():
    os.makedirs(Config.CHECKPOINT_DIR, exist_ok=True)
    encoder = LabelEncoder(Config.CHARACTERS)
    
    transform = ResizeAndPad(Config.IMAGE_H)
    transform = ResizeAndPad(Config.IMAGE_H)
    
    # Use the new dataset if configured, otherwise fall back to IAM
    if hasattr(Config, 'TEST_DIR') and os.path.exists(Config.TEST_DIR):
        print(f"Using CustomDataset from {Config.TEST_DIR}")
        dataset = CustomDataset(Config.TEST_DIR, Config.TEST_LABELS, transform=transform)
    else:
        print("Using IAMDataset")
        dataset = IAMDataset(Config.IAM_WORDS_DIR, Config.IAM_WORDS_GT, transform=transform)
    
    if len(dataset) == 0:
        print("Dataset empty. Please check paths in config.py.")
        return
    
    loader = DataLoader(dataset, batch_size=Config.BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    
    device = torch.device(Config.DEVICE)
    model = CRNN(len(encoder), Config.HIDDEN_SIZE).to(device)
    
    criterion = CTCLoss(blank=0, zero_infinity=True)
    optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY)
    
    losses = []
    best_loss = float('inf')
    
    print(f"Starting training on {device}...")
    
    for epoch in range(Config.EPOCHS):
        model.train()
        epoch_loss = 0.0
        
        for i, (imgs, texts) in enumerate(loader):
            imgs = imgs.to(device)
            
            targets = []
            target_lengths = []
            for t in texts:
                target_tensor = encoder.encode(t)
                targets.append(target_tensor)
                target_lengths.append(len(target_tensor))
            
            targets = torch.cat(targets).to(device)
            target_lengths = torch.tensor(target_lengths).to(device)
            
            preds = model(imgs) # (T, N, C)
            
            input_lengths = torch.full(size=(imgs.size(0),), fill_value=preds.size(0), dtype=torch.long).to(device)
            
            loss = criterion(preds, targets, input_lengths, target_lengths)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), Config.CLIP_NORM)
            optimizer.step()
            
            epoch_loss += loss.item()
            
            if i % 10 == 0:
                print(f"Epoch [{epoch+1}/{Config.EPOCHS}], Step [{i}/{len(loader)}], Loss: {loss.item():.4f}")
        
        if len(loader) > 0:
            avg_loss = epoch_loss / len(loader)
            losses.append(avg_loss)
            print(f"Epoch [{epoch+1}/{Config.EPOCHS}] Average Loss: {avg_loss:.4f}")
            
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(model.state_dict(), Config.BEST_MODEL_PATH)
                print("Model saved.")
        else:
            print("No data loaded, skipping loop.")
            break
            
    if losses:
        plt.plot(losses)
        plt.title("Training Loss")
        plt.xlabel("Epoch")
        plt.ylabel("CTC Loss")
        plt.savefig(os.path.join(Config.PROJECT_ROOT, "training_loss.png"))
    print("Training finished.")

if __name__ == "__main__":
    train()