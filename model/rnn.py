import torch.nn as nn

class BidirectionalLSTM(nn.Module):
    def __init__(self, nIn, nHidden, nOut, num_layers=2):
        super(BidirectionalLSTM, self).__init__()
        
        self.rnn = nn.LSTM(nIn, nHidden, num_layers=num_layers, bidirectional=True, batch_first=False)
        self.embedding = nn.Linear(nHidden * 2, nOut)

    def forward(self, input):
        # input: (Time, Batch, nIn)
        recurrent, _ = self.rnn(input)
        T, b, h = recurrent.size()
        t_rec = recurrent.view(T * b, h)
        output = self.embedding(t_rec)  # [T * b, nOut]
        output = output.view(T, b, -1)
        return output