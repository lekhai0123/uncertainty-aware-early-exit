import torch
import numpy as np


@torch.no_grad()
def extract_logits(model, loader, device="cpu"):
    model.eval()
    model.to(device)

    all_logits = {"exit1": [], "exit2": []}
    all_labels = []

    for x, y in loader:
        x = x.to(device)
        logits = model(x)

        for k in logits:
            all_logits[k].append(logits[k].cpu().numpy())

        all_labels.append(y.numpy())

    for k in all_logits:
        all_logits[k] = np.concatenate(all_logits[k], axis=0)

    labels = np.concatenate(all_labels, axis=0)

    return all_logits, labels