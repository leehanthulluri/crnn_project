import os
from torch.utils.data import Dataset
from PIL import Image

class CustomDataset(Dataset):
    def __init__(self, root_dir, labels_file, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        if os.path.exists(labels_file):
            if labels_file.lower().endswith('.csv'):
                import csv
                with open(labels_file, 'r', encoding='utf-8') as f:
                    reader = csv.reader(f)
                    next(reader, None) # Skip header if present
                    for row in reader:
                        if len(row) >= 2:
                            self.samples.append((row[0], row[1]))
            else:
                with open(labels_file, 'r') as f:
                    for line in f:
                        # Format: filename.png text_label
                        parts = line.strip().split(' ', 1)
                        if len(parts) == 2:
                            self.samples.append((parts[0], parts[1]))
        else:
            print(f"Warning: Labels file {labels_file} not found.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        filename, label = self.samples[idx]
        img_path = os.path.join(self.root_dir, filename)
        
        img = Image.open(img_path).convert('L')
        
        if self.transform:
            img = self.transform(img)
            
        return img, label