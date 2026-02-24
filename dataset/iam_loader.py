import os
import torch
from torch.utils.data import Dataset
from PIL import Image
from .transforms import ResizeAndPad

class IAMDataset(Dataset):
    def __init__(self, root_dir, words_file, transform=None):
        """
        root_dir: path to 'words' folder containing subfolders
        words_file: path to 'words.txt'
        """
        self.root_dir = root_dir
        self.transform = transform
        self.samples = self._parse_words_file(words_file)

    def _parse_words_file(self, words_file):
        samples = []
        if not os.path.exists(words_file):
            print(f"Warning: Words file {words_file} not found.")
            return []
            
        with open(words_file, 'r') as f:
            for line in f:
                if line.startswith('#') or line.strip() == '':
                    continue
                
                parts = line.strip().split(' ')
                # Format: a01-000u-00-00 ok 154 408 768 27 57 AT A
                # status is parts[1]. 'ok' or 'err'
                status = parts[1]
                if status == 'err':
                    continue
                    
                word_id = parts[0]
                # word_id structure: a01-000u-00-00
                # path: a01/a01-000u/a01-000u-00-00.png
                
                main_folder = word_id.split('-')[0]
                sub_folder = f"{main_folder}-{word_id.split('-')[1]}"
                
                img_path = os.path.join(self.root_dir, main_folder, sub_folder, f"{word_id}.png")
                
                # Label is the last part(s).
                if len(parts) > 8:
                    label = parts[-1] 
                else: 
                     continue
                     
                samples.append((img_path, label))
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            img = Image.open(img_path).convert('L') # Grayscale
        except Exception:
            # Return dummy or skip
            img = Image.new('L', (100, 32))
            
        if self.transform:
            img = self.transform(img)
            
        return img, label