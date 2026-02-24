from config import Config
from dataset.custom_loader import CustomDataset
import os

def verify():
    print(f"Testing loader with labels: {Config.TEST_LABELS}")
    print(f"Image root: {Config.TEST_DIR}")
    
    ds = CustomDataset(Config.TEST_DIR, Config.TEST_LABELS, transform=None)
    print(f"Dataset length: {len(ds)}")
    
    if len(ds) == 0:
        print("Error: Dataset is empty.")
        return

    # test first 5
    for i in range(5):
        img, label = ds[i]
        print(f"Sample {i}: Label='{label}', Image Size={img.size}")
        
    print("Verification Successful!")

if __name__ == "__main__":
    verify()
