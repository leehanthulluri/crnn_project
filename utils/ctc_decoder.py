import torch
from .label_encoder import LabelEncoder

class CTCDecoder:
    def __init__(self, label_encoder):
        self.encoder = label_encoder

    def greedy_decode(self, log_probs):
        """
        Greedy decoding of CTC predictions.
        Args:
            log_probs: (Time, Batch, NumClasses) or (Batch, Time, NumClasses)
        Returns:
            List of decoded strings
        """
        # Ensure (Batch, Time, Classes)
        # We expect (Batch, Time, Class) here? 
        # Pytorch CTC loss expects (T, N, C).
        # Our model outputs (T, N, C).
        
        # If input is (T, N, C), permute to (N, T, C) for easier iteration
        if log_probs.shape[0] != 1 and log_probs.shape[1] == 1: 
             pass
        
        # Check dimensions. If dim 0 is Time (usually larger than batch or distinct), permute.
        # But we can just assume standard T, N, C from our model.
        # Let's permute to (Batch, Time, Class)
        log_probs = log_probs.transpose(0, 1) # (Batch, Time, Class)
        
        preds = torch.argmax(log_probs, dim=2) # (Batch, Time)
        
        decoded_strings = []
        for i in range(preds.size(0)):
            pred_indices = preds[i]
            decoded_sequence = []
            prev_idx = -1
            
            for idx in pred_indices:
                idx = idx.item()
                if idx != self.encoder.blank_idx and idx != prev_idx:
                    decoded_sequence.append(idx)
                prev_idx = idx
                
            decoded_strings.append(self.encoder.decode(torch.LongTensor(decoded_sequence)))
            
        return decoded_strings