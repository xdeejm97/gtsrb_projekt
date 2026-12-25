"""Trening: python train.py cnn lub python train.py resnet18."""
import sys

import torch
from torch import nn

from data import get_loaders
from model import MODELS


def accuracy(model, loader, device):
    """Oblicza dokładność modelu na wszystkich próbkach z loadera."""
    model.eval()
    good = total = 0
    with torch.no_grad():
        for x, y in loader:
            good += (model(x.to(device)).argmax(1).cpu() == y).sum().item()
            total += len(y)
    return good / total


def main(name, epochs=10):
    """Trenuje wskazany model i zapisuje stan o najwyższej dokładności walidacji."""
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl, val_dl, _ = get_loaders()
    model = MODELS[name]().to(device)
    loss_fn = nn.CrossEntropyLoss()
    lr = 1e-3 if name == "cnn" else 1e-4
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best = 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        val_acc = accuracy(model, val_dl, device)
        print(f"epoka {epoch}: loss={total_loss / len(train_dl):.4f} val_acc={val_acc:.4f}")
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), f"{name}.pt")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "cnn")
