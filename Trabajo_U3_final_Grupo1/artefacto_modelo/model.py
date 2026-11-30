"""Red neuronal (MLP) para predicción de diabetes. La usan el entrenamiento y predict.py."""
import torch
import torch.nn as nn

ACTIVACIONES = {"relu": nn.ReLU, "tanh": nn.Tanh}


class MLP(nn.Module):
    def __init__(self, n_in, hidden=(8,), activation="tanh", dropout=0.0, batchnorm=False):
        super().__init__()
        self.config = dict(n_in=n_in, hidden=list(hidden), activation=activation,
                           dropout=dropout, batchnorm=batchnorm)
        capas, prev = [], n_in
        for h in hidden:
            capas.append(nn.Linear(prev, h))
            if batchnorm:
                capas.append(nn.BatchNorm1d(h))          # normaliza la pre-activación en cada lote
            capas.append(ACTIVACIONES[activation]())
            if dropout > 0:
                capas.append(nn.Dropout(dropout))        # apaga neuronas al azar (solo al entrenar)
            prev = h
        capas.append(nn.Linear(prev, 1))                 # logit de salida
        self.net = nn.Sequential(*capas)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if activation == "relu":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")   # He
                else:
                    nn.init.xavier_normal_(m.weight)                          # Glorot
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)

    def _pesos(self):
        return [m.weight for m in self.modules() if isinstance(m, nn.Linear)]   # sin sesgos ni BatchNorm

    def penalizacion_l2(self):
        return sum((w ** 2).sum() for w in self._pesos())

    def penalizacion_l1(self):
        return sum(w.abs().sum() for w in self._pesos())

    @torch.no_grad()
    def predict_proba(self, x):
        self.eval()
        return torch.sigmoid(self.forward(x))
