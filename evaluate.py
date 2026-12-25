"""Ocena na zbiorze testowym: python evaluate.py cnn."""
import sys

import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from data import get_loaders
from model import MODELS

name = sys.argv[1] if len(sys.argv) > 1 else "cnn"


def main():
    """Ocenia model na zbiorze testowym i zapisuje macierz pomyłek."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, test_dl = get_loaders()
    model = MODELS[name]().to(device)
    model.load_state_dict(torch.load(f"{name}.pt", map_location=device))
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for x, y in test_dl:
            y_true += y.tolist()
            y_pred += model(x.to(device)).argmax(1).cpu().tolist()

    print(classification_report(y_true, y_pred, digits=4))
    fig, ax = plt.subplots(figsize=(16, 16))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, ax=ax, include_values=False)
    fig.savefig(f"macierz_{name}.png", dpi=150)


if __name__ == "__main__":
    main()
