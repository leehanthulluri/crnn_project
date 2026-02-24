import os
import torch

class Config:
    # Paths
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
    DATASET_DIR = os.path.join(PROJECT_ROOT, 'data')
    IAM_WORDS_DIR = os.path.join(DATASET_DIR, 'IAM', 'words')
    IAM_WORDS_GT = os.path.join(DATASET_DIR, 'IAM', 'words.txt')
    
    TEST_DIR = r"C:\Users\leeha\Downloads\archive (1)\test_v2\test"
    TEST_LABELS = r"C:\Users\leeha\Downloads\archive (1)\test_v2\test_labels.csv"

    CHECKPOINT_DIR = os.path.join(PROJECT_ROOT, 'checkpoints')
    BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, 'best_model.pth')
    
    # Image Params
    IMAGE_H = 32
    IMAGE_W = 128  # Resize width or Pad limit
    MIN_W = 32     # Minimum width

    # Training Params
    BATCH_SIZE = 32
    EPOCHS = 50
    LEARNING_RATE = 0.0005
    WEIGHT_DECAY = 1e-4
    CLIP_NORM = 5.0
    
    # Model Params
    HIDDEN_SIZE = 256
    NUM_LAYERS = 2
    DROPOUT = 0.1
    
    # Device
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Characters (Simple ASCII for English)
    # 0 is reserved for CTC blank
    CHARACTERS = " !\"#&'()*+,-./0123456789:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"