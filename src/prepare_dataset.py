# src/prepare_dataset.py
# Step 3: Split the converted TIFFs into train / val / test folders.
#
# Why a split matters:
#   - Train set: the model learns from these
#   - Val set:   used during training to check whether the model is improving
#                or starting to memorise the train set (overfitting)
#   - Test set:  held out entirely until the very end — never touched during training.
#                This is the set your evaluation metrics (ECE, F1, etc.) are computed on.
#
# Split ratios for a small dataset (your situation):
#   70% train / 15% val / 15% test
#   With ~10 images per class this means ~7 train / 1-2 val / 1-2 test per class.
#   That is very small — the prototype's evaluation will show uncertainty, which is correct.
#
# Subclass labelling:
#   The subclass is encoded in the filename (e.g. M87_E0_r.tiff).
#   This script extracts it and writes a labels.csv that maps:
#     filename → main_class → subclass
#   That CSV is what your Dataset class reads later.

import os
import shutil
import random
import csv
import re
from collections import defaultdict

TIFF_ROOT   = os.path.join("data", "raw", "tiff")
OUTPUT_ROOT = os.path.join("data", "processed")
LABELS_CSV  = os.path.join("data", "labels.csv")

SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
RANDOM_SEED  = 42   # Fixed seed = reproducible split every time you run this

# Valid subclass tags we know to look for in filenames
# The regex below will extract whatever is between the galaxy name and '_r.tiff'
KNOWN_SUBCLASSES = {
    "elliptical": ["E0","E1","E2","E3","E4","E5","E6","E7"],
    "lenticular": ["S0"],
    "spiral":     ["Sa","Sb","Sc","Sd","SBa","SBb","SBc","SBd"],
    "irregular":  ["Irr","Irr/Pec"],
}

CLASSES = list(KNOWN_SUBCLASSES.keys())


def extract_subclass(filename, main_class):
    """
    Pull the subclass label out of the filename.
    Filename format: GalaxyName_SubClass_r.tiff  (e.g. NGC_1300_SBb_r.tiff)
    """
    valid = KNOWN_SUBCLASSES.get(main_class, [])
    # Try to match any known subclass tag in the filename
    for sub in sorted(valid, key=len, reverse=True):  # longest first to avoid partial matches
        if f"_{sub}_" in filename or filename.endswith(f"_{sub}.tiff"):
            return sub
    return "unknown"


def main():
    random.seed(RANDOM_SEED)

    print("=" * 60)
    print("Dataset Splitter")
    print(f"Source: {TIFF_ROOT}")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Split:  {SPLIT_RATIOS}")
    print("=" * 60)

    # Create all output folders
    for split in SPLIT_RATIOS:
        for cls in CLASSES:
            os.makedirs(os.path.join(OUTPUT_ROOT, split, cls), exist_ok=True)

    all_records = []   # Will become labels.csv

    for cls in CLASSES:
        src_dir = os.path.join(TIFF_ROOT, cls)
        if not os.path.isdir(src_dir):
            print(f"  WARNING: No folder found for class '{cls}' in {TIFF_ROOT}. Skipping.")
            continue

        files = [f for f in os.listdir(src_dir) if f.endswith('.tiff')]

        if len(files) == 0:
            print(f"  WARNING: No TIFF files found in {src_dir}. Skipping.")
            continue

        # Shuffle with fixed seed so the split is reproducible
        random.shuffle(files)

        n = len(files)
        n_train = max(1, round(n * SPLIT_RATIOS["train"]))
        n_val   = max(1, round(n * SPLIT_RATIOS["val"]))
        # Test gets the remainder
        splits_map = {
            "train": files[:n_train],
            "val":   files[n_train:n_train + n_val],
            "test":  files[n_train + n_val:],
        }
        # If test is empty (very small dataset), steal one from train
        if not splits_map["test"] and len(splits_map["train"]) > 1:
            splits_map["test"].append(splits_map["train"].pop())

        print(f"\n  {cls.upper()}: {n} files → "
              f"train={len(splits_map['train'])} "
              f"val={len(splits_map['val'])} "
              f"test={len(splits_map['test'])}")

        for split, split_files in splits_map.items():
            for fname in split_files:
                src  = os.path.join(src_dir, fname)
                dest = os.path.join(OUTPUT_ROOT, split, cls, fname)
                shutil.copy2(src, dest)

                subclass = extract_subclass(fname, cls)
                all_records.append({
                    "filename": fname,
                    "path":     dest,
                    "split":    split,
                    "class":    cls,
                    "subclass": subclass,
                })

    # Write labels CSV
    with open(LABELS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filename","path","split","class","subclass"])
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\n  Labels saved: {LABELS_CSV}")
    print(f"  Total records: {len(all_records)}")
    print("\nNext step: python src/train.py")


if __name__ == "__main__":
    main()
