import torch
import torch.nn as nn
import torch.nn.functional as F


class EarlyExitMLP(nn.Module):
    """
    MLP with 2 exits:
    - Exit 1: after first hidden layer
    - Exit 2: final output
    """

    def __init__(self, input_dim=784, hidden_dim=256, num_classes=10):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        # exit heads
        self.exit1 = nn.Linear(hidden_dim, num_classes)
        self.exit2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        """
        Return logits for all exits
        """
        x = x.view(x.size(0), -1)

        h1 = F.relu(self.fc1(x))
        logits_exit1 = self.exit1(h1)

        h2 = F.relu(self.fc2(h1))
        logits_exit2 = self.exit2(h2)

        return {
            "exit1": logits_exit1,
            "exit2": logits_exit2
        }