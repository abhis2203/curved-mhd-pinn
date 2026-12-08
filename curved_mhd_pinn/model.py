import torch
import torch.nn as nn


class CurvedMHDPINN(nn.Module):
    """Multi-output MLP predicting [f(chi), theta(chi), phi(chi)]."""

    def __init__(self, layers=(1, 64, 64, 64, 64, 3)):
        super().__init__()
        net = []
        for i in range(len(layers) - 2):
            net.append(nn.Linear(layers[i], layers[i + 1]))
            net.append(nn.Tanh())
        net.append(nn.Linear(layers[-2], layers[-1]))
        self.net = nn.Sequential(*net)
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, chi):
        out = self.net(chi)
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]


def grad(outputs, inputs):
    """Automatic differentiation helper retaining graph for higher-order ODEs."""
    return torch.autograd.grad(
        outputs,
        inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True,
        retain_graph=True,
    )[0]
