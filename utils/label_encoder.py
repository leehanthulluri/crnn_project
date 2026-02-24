import torch
from config import Config

class LabelEncoder:
    def __init__(self, characters=Config.CHARACTERS):
        self.r_char = characters # raw characters
        self.char2idx = {char: idx + 1 for idx, char in enumerate(characters)}
        self.idx2char = {idx + 1: char for idx, char in enumerate(characters)}
        # 0 is reserved for blank
        self.blank_idx = 0

    def encode(self, text):
        """Converts string directly to tensor of indices."""
        try:
            return torch.LongTensor([self.char2idx[char] for char in text])
        except KeyError as e:
            # Handle unknown chars gracefully (ignore or replace)
            filtered = [self.char2idx[char] for char in text if char in self.char2idx]
            return torch.LongTensor(filtered)

    def decode(self, indices):
        """Converts indices back to string (ignoring blank)."""
        res = []
        for idx in indices:
            idx = idx.item()
            if idx != self.blank_idx and idx in self.idx2char:
                res.append(self.idx2char[idx])
        return "".join(res)
        
    def __len__(self):
        return len(self.r_char) + 1