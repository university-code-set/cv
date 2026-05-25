import torch.nn as nn

class SRCNN(nn.Module):
    def __init__(self):
        super(SRCNN, self).__init__()
        self.net = nn.Sequential(
            # Layer 1: Feature extraction
            nn.Conv2d(in_channels=1, out_channels=64, kernel_size=9, padding=4),
            nn.ReLU(),

            # Layer 2: Non-linear mapping
            nn.Conv2d(in_channels=64, out_channels=32, kernel_size=1, padding=0),
            nn.ReLU(),

            # Layer 3: Reconstruction
            nn.Conv2d(in_channels=32, out_channels=1, kernel_size=5, padding=10)
        )

    def forward(self, x):
        return self.net(x)
