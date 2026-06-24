# src/dataset.py
# Dataset class, class mappings, and DataLoader factory.
#
# Subclass design:
#   Only Elliptical and Spiral have meaningful subclasses.
#   Lenticular = always "S0" (one type, angle varies but not a subclass)
#   Irregular  = always "Irr" (no standard subdivision at this scale)
#   The model predicts subclass only when it's meaningful.

import os
import csv
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# ── Main class mapping ────────────────────────────────────────────────────────
MAIN_CLASSES = {
    "elliptical": 0,
    "lenticular": 1,
    "spiral":     2,
    "irregular":  3,
}
IDX_TO_MAIN = {v: k for k, v in MAIN_CLASSES.items()}
NUM_MAIN_CLASSES = len(MAIN_CLASSES)

# ── Subclass mapping ──────────────────────────────────────────────────────────
# Only elliptical and spiral have real subclasses.
# Lenticular and Irregular use sentinel values that the prediction layer
# converts to "S0" and "Irr" respectively — never shown as a predicted subclass.

ELLIPTICAL_SUBS = {"E0": 0, "E1": 1, "E2": 2, "E3": 3, "E4": 4, "E5": 5, "E6": 6, "E7": 7}
SPIRAL_SUBS     = {"Sa": 0, "Sb": 1, "Sc": 2, "Sd": 3, "SBa": 4, "SBb": 5, "SBc": 6, "SBd": 7}

# For the unified subclass head we keep a global index but split during inference
ALL_SUBCLASSES = {
    # Elliptical subclasses (indices 0–7)
    "E0": 0, "E1": 1, "E2": 2, "E3": 3, "E4": 4, "E5": 5, "E6": 6, "E7": 7,
    # Spiral subclasses (indices 8–15)
    "Sa": 8, "Sb": 9, "Sc": 10, "Sd": 11,
    "SBa": 12, "SBb": 13, "SBc": 14, "SBd": 15,
    # Fixed labels (not really predicted — model ignores these heads)
    "S0":  16,   # Lenticular
    "Irr": 17,   # Irregular
    "unknown": 18,
}
IDX_TO_SUB = {v: k for k, v in ALL_SUBCLASSES.items()}
NUM_SUBCLASSES = len(ALL_SUBCLASSES)

# Which subclass indices are valid for each main class
VALID_SUB_INDICES = {
    "elliptical": list(range(0, 8)),    # E0–E7
    "lenticular": [16],                 # S0 only
    "spiral":     list(range(8, 16)),   # Sa–SBd
    "irregular":  [17],                 # Irr only
}

# Fixed subclass for classes that don't have real subclasses
FIXED_SUBCLASS = {
    "lenticular": ("S0",  1.0),   # Always S0, always 100% confidence
    "irregular":  ("Irr", 1.0),
}


def resolve_subclass_prediction(main_class: str,
                                 sub_probs: list,
                                 idx_to_sub: dict = None) -> tuple:
    """
    Given the main class and the raw subclass probability vector,
    return (subclass_name, confidence) using only the valid indices
    for that main class.

    For lenticular and irregular, bypass the subclass head entirely
    and return the fixed known value.
    """
    if idx_to_sub is None:
        idx_to_sub = IDX_TO_SUB

    # Classes with no real subclasses — return fixed value
    if main_class in FIXED_SUBCLASS:
        return FIXED_SUBCLASS[main_class]

    # For elliptical and spiral: mask to valid indices only
    valid_indices = VALID_SUB_INDICES.get(main_class, [])
    if not valid_indices:
        return ("unknown", 0.0)

    # Extract only the valid slice of the probability vector
    valid_probs = np.array([sub_probs[i] for i in valid_indices])

    # Re-normalise within valid subclasses
    total = valid_probs.sum()
    if total > 0:
        valid_probs = valid_probs / total

    best_local_idx = int(np.argmax(valid_probs))
    best_global_idx = valid_indices[best_local_idx]
    confidence = float(valid_probs[best_local_idx])

    return (idx_to_sub[best_global_idx], confidence)


# ── Transforms ────────────────────────────────────────────────────────────────
def get_transforms(split: str):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    if split == "train":
        return T.Compose([
            T.Resize((224, 224)),
            T.Grayscale(num_output_channels=3),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.5),
            T.RandomRotation(degrees=180),
            T.ColorJitter(brightness=0.3, contrast=0.3),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])
    else:
        return T.Compose([
            T.Resize((224, 224)),
            T.Grayscale(num_output_channels=3),
            T.ToTensor(),
            T.Normalize(mean=mean, std=std),
        ])


# ── Dataset ───────────────────────────────────────────────────────────────────
class GalaxyDataset(Dataset):
    def __init__(self, labels_csv: str, split: str):
        self.split     = split
        self.transform = get_transforms(split)
        self.samples   = []

        with open(labels_csv, newline="") as f:
            for row in csv.DictReader(f):
                if row["split"] != split:
                    continue
                main_idx = MAIN_CLASSES.get(row["class"], -1)
                sub_idx  = ALL_SUBCLASSES.get(row["subclass"], ALL_SUBCLASSES["unknown"])
                if main_idx == -1:
                    continue
                self.samples.append((row["path"], main_idx, sub_idx))

        print(f"  [{split}] {len(self.samples)} images")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, main_idx, sub_idx = self.samples[idx]
        img = Image.open(path)
        if img.mode not in ('RGB', 'L'):
            arr = np.array(img, dtype=np.float32)
            arr = (arr / 65535.0 * 255.0).astype(np.uint8)
            img = Image.fromarray(arr, mode='L')
        img = self.transform(img)
        return (
            img,
            torch.tensor(main_idx, dtype=torch.long),
            torch.tensor(sub_idx,  dtype=torch.long),
        )


def get_dataloaders(labels_csv: str, batch_size: int = 8):
    loaders = {}
    for split in ("train", "val", "test"):
        ds = GalaxyDataset(labels_csv, split)
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=0,
            pin_memory=True,
        )
    return loaders
