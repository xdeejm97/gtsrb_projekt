"""Pobieranie, przetwarzanie i podział zbioru GTSRB."""
import random
from pathlib import Path

from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

# Augmentacja tylko dla treningu (bez odbić lustrzanych!)
train_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.ToTensor(),
    NORM,
])
eval_tf = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    NORM,
])


def track_id(path):
    """Zwraca identyfikator klasy i serii zdjęć dla ścieżki obrazu.

    Na przykład 00014/00003_00021.ppm daje ('00014', '00003').
    """
    p = Path(path)
    return p.parent.name, p.stem.split("_")[0]


def get_loaders(root="data", batch_size=64, val_part=0.15, seed=42):
    """Tworzy treningowy, walidacyjny i testowy DataLoader dla zbioru GTSRB.

    Podział walidacyjny jest grupowany według serii zdjęć, aby obrazy z jednej
    serii nie znalazły się jednocześnie w treningu i walidacji.
    """
    train_aug = datasets.GTSRB(root, split="train", transform=train_tf, download=True)
    train_clean = datasets.GTSRB(root, split="train", transform=eval_tf, download=True)
    test = datasets.GTSRB(root, split="test", transform=eval_tf, download=True)

    # Całe serie zdjęć trafiają do treningu ALBO walidacji (osobno w każdej klasie)
    paths = [path for path, _ in train_aug._samples]
    tracks = {}
    for cls, track in sorted({track_id(p) for p in paths}):
        tracks.setdefault(cls, []).append(track)

    rng = random.Random(seed)
    val_tracks = set()
    for cls, items in tracks.items():
        n = max(1, round(len(items) * val_part))
        val_tracks.update((cls, t) for t in rng.sample(items, n))

    train_idx = [i for i, p in enumerate(paths) if track_id(p) not in val_tracks]
    val_idx = [i for i, p in enumerate(paths) if track_id(p) in val_tracks]

    return (
        DataLoader(Subset(train_aug, train_idx), batch_size, shuffle=True, num_workers=2),
        DataLoader(Subset(train_clean, val_idx), batch_size, num_workers=2),
        DataLoader(test, batch_size, num_workers=2),
    )
