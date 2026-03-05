import torch
import torch.nn as nn


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.temperature = nn.Parameter(torch.ones(1))

    def fit(self, logits, labels, lr=0.01, max_iter=50):
        logits = torch.tensor(logits)
        labels = torch.tensor(labels)

        optimizer = torch.optim.LBFGS([self.temperature], lr=lr)
        criterion = nn.CrossEntropyLoss()

        def closure():
            optimizer.zero_grad()
            loss = criterion(logits / self.temperature, labels)
            loss.backward()
            return loss

        optimizer.step(closure)

    def scale(self, logits):
        return logits / self.temperature.detach().item()