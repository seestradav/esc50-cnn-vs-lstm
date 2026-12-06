"""Arquitecturas: CNN desde cero, CNN con transfer learning, LSTM/GRU sobre MFCC."""
import torch, torch.nn as nn


def conv_block(cin, cout, p_drop=0.0):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2), nn.Dropout2d(p_drop))


class CNN(nn.Module):
    """CNN sobre log-mel (B,1,128,216): 4 bloques (2 conv 3x3 + BN + ReLU + MaxPool), pooling global, FC.

    width: canales del primer bloque (se duplican en cada bloque).  ~1.2 M parámetros con width=32.
    """
    def __init__(self, n_classes=50, width=32, p_drop=0.3):
        super().__init__()
        w = width
        self.features = nn.Sequential(conv_block(1, w), conv_block(w, 2*w), conv_block(2*w, 4*w), conv_block(4*w, 8*w))
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(8*w*2, n_classes))

    def forward(self, x):
        h = self.features(x)                          # (B, C, F', T')
        h = h.mean(2)                                 # promedio en frecuencia -> (B, C, T')
        h = torch.cat([h.mean(2), h.amax(2)], dim=1)  # media + máximo en el tiempo -> (B, 2C)
        return self.head(h)
