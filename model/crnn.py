import torch
import torch.nn as nn
from .cnn import CNNBackend
from .rnn import BidirectionalLSTM

class CRNN(nn.Module):
    def __init__(self, n_classes, hidden_size=256):
        super(CRNN, self).__init__()
        self.cnn = CNNBackend()
        # CNN output channels is 512
        self.rnn = BidirectionalLSTM(512, hidden_size, n_classes)

    def forward(self, x):
        # x: (B, 1, 32, W)
        conv = self.cnn(x) 
        # conv: (B, 512, 1, W')
        
        # Squeeze Height
        conf = conv.squeeze(2) # (B, 512, W')
        
        # Permute for RNN: (W', B, 512) -> Time, Batch, Feature
        conf = conf.permute(2, 0, 1)
        
        output = self.rnn(conf) 
        # Output: (Time, Batch, nClasses)
        
        # LogSoftmax for CTC
        output = output.log_softmax(2)
        
        return output