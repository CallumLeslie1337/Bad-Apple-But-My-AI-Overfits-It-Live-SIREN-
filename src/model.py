import numpy as np
import torch
import torch.nn as nn

class SineLayer(nn.Module): #Single layer of a SIREN network, which applies a linear transformation followed by a sine activation function. The weights are initialized to prevent vanishing or exploding gradients during training
    def __init__(self, in_dim: int, out_dim: int, first: bool = False, omega: float = 30.0): 
        super().__init__()
        self.omega, self.first, self.in_dim = omega, first, in_dim
        self.fc = nn.Linear(in_dim, out_dim)
        self._init_weights()
    def _init_weights(self): #Adjusts the weight initialization with different bounds for the first layer and subsequent layers, based on the input dimension and omega parameter
        with torch.no_grad(): #Prevents vanishing/exploding sine grads
            bound = (1.0 / self.in_dim) if self.first else (np.sqrt(6.0 / self.in_dim) / self.omega)
            self.fc.weight.uniform_(-bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor: 
        return torch.sin(self.omega * self.fc(x))

class SirenNet(nn.Module): #Here is the full SIREN network, which consists of multiple SineLayer instances followed by a linear output layer returning raw logits for numerical stability with BCEWithLogitsLoss
    def __init__(self, hidden_dim: int = 256, n_layers: int = 4, omega: float = 30.0):
        super().__init__()
        net = [SineLayer(3, hidden_dim, first=True, omega=omega)]
        for _ in range(n_layers - 1):
            net.append(SineLayer(hidden_dim, hidden_dim, omega=omega)) #The hidden layers all have the same dimension and use the same omega parameter for the sine activation
        out_fc = nn.Linear(hidden_dim, 1)
        with torch.no_grad():
            bound = np.sqrt(6.0 / hidden_dim) / omega
            out_fc.weight.uniform_(-bound, bound)

        net.append(out_fc) #Output raw logits instead of sigmoid so BCEWithLogitsLoss avoids saturation
        self.net = nn.Sequential(*net)

    def forward(self, pts: torch.Tensor) -> torch.Tensor:
        return self.net(pts)