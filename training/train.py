import torch
import torch.nn as nn
from tqdm import tqdm


def train(model, train_loader, epochs=2, lr=1e-3, device="cpu"):
    model.to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        for x, y in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
            x, y = x.to(device), y.to(device)

            logits = model(x)

            # loss = sum of exits (deep supervision)
            loss = (
                criterion(logits["exit1"], y) +
                criterion(logits["exit2"], y)
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()