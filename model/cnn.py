import torch.nn as nn

class CNNBackend(nn.Module):
    def __init__(self):
        super(CNNBackend, self).__init__()
        
        # Based on Prompt:
        # Conv(64) -> ReLU -> MaxPool
        # Conv(128) -> ReLU -> MaxPool
        # Conv(256) -> ReLU
        # Conv(256) -> ReLU -> MaxPool
        # Conv(512) -> BN -> ReLU
        # Conv(512) -> BN -> ReLU -> MaxPool
        # Conv(512) kernel 2x2
        
        ks = [3, 3, 3, 3, 3, 3, 2]
        ps = [1, 1, 1, 1, 1, 1, 0]
        ss = [1, 1, 1, 1, 1, 1, 1]
        nm = [64, 128, 256, 256, 512, 512, 512]
        
        self.layer1 = nn.Sequential(nn.Conv2d(1, nm[0], ks[0], ss[0], ps[0]), nn.ReLU(True), nn.MaxPool2d(2, 2))
        self.layer2 = nn.Sequential(nn.Conv2d(nm[0], nm[1], ks[1], ss[1], ps[1]), nn.ReLU(True), nn.MaxPool2d(2, 2))
        self.layer3 = nn.Sequential(nn.Conv2d(nm[1], nm[2], ks[2], ss[2], ps[2]), nn.ReLU(True))
        self.layer4 = nn.Sequential(nn.Conv2d(nm[2], nm[3], ks[3], ss[3], ps[3]), nn.ReLU(True), nn.MaxPool2d(2, 2)) 
        self.layer5 = nn.Sequential(nn.Conv2d(nm[3], nm[4], ks[4], ss[4], ps[4]), nn.BatchNorm2d(nm[4]), nn.ReLU(True))
        self.layer6 = nn.Sequential(nn.Conv2d(nm[4], nm[5], ks[5], ss[5], ps[5]), nn.BatchNorm2d(nm[5]), nn.ReLU(True), nn.MaxPool2d(2, 2)) 
        self.layer7 = nn.Sequential(nn.Conv2d(nm[5], nm[6], ks[6], ss[6], ps[6])) # 2x2 kernel
        
    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = self.layer6(x)
        x = self.layer7(x) # (B, 512, 1, W')
        return x