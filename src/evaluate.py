# src/evaluate.py
# Step 5: Full quantitative evaluation on the test set.
#
# Produces every metric defined in Project Vision Section 7:
#   Classification:  per-class F1, confusion matrix, macro-F1
#   Calibration:     ECE, MCE, Brier score, reliability diagram
#   Uncertainty:     predictive entropy, epistemic MI, aleatoric entropy,
#                    uncertainty-error correlation, rejection curve
#
# All outputs are saved to outputs/ as PNG files and a summary CSV.

import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import (
    f1_score, confusion_matrix, classification_report, brier_score_loss
)
from scipy.stats import spearmanr
import torch

from dataset import get_dataloaders, IDX_TO_MAIN, IDX_TO_SUB, MAIN_CLASSES
from model import GalaxyClassifier
from uncertainty import mc_predict, MC_SAMPLES

# ─── Config ───────────────────────────────────────────────────────────────────
LABELS_CSV  = os.path.join("data", "labels.csv")
CHECKPOINT  = os.path.join("models", "best_model.pt")
OUTPUT_DIR  = "outputs"
N_ECE_BINS  = 10     # Number of confidence bins for ECE/reliability diagram

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAIN_CLASS_NAMES = list(MAIN_CLASSES.keys())


def load_model():
    model = GalaxyClassifier().to(DEVICE)
    ckpt  = torch.load(CHECKPOINT, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded checkpoint from epoch {ckpt['epoch']} (val_loss={ckpt['val_loss']:.4f})")
    return model


def run_mc_inference(model, loader):
    """
    Run MC Dropout inference on every image in the loader.
    Returns lists of results for all metrics.
    """
    all_true_main   = []
    all_pred_main   = []
    all_confidence  = []   # max softmax of mean predictive distribution
    all_entropy     = []   # predictive entropy H[y|x]
    all_aleatoric   = []
    all_epistemic   = []
    all_main_probs  = []   # full mean softmax vector (needed for ECE + Brier)

    print(f"Running MC inference ({MC_SAMPLES} passes per image)...")

    for images, main_labels, sub_labels in loader:
        for i in range(images.size(0)):
            img    = images[i].unsqueeze(0)   # (1, 3, 224, 224)
            result = mc_predict(model, img, DEVICE)

            all_true_main.append(main_labels[i].item())
            all_pred_main.append(result.main_class_idx)
            all_confidence.append(result.main_confidence)
            all_entropy.append(result.predictive_entropy)
            all_aleatoric.append(result.aleatoric_entropy)
            all_epistemic.append(result.epistemic_mi)
            all_main_probs.append(result.main_probs)

    return {
        "true":       np.array(all_true_main),
        "pred":       np.array(all_pred_main),
        "confidence": np.array(all_confidence),
        "entropy":    np.array(all_entropy),
        "aleatoric":  np.array(all_aleatoric),
        "epistemic":  np.array(all_epistemic),
        "probs":      np.array(all_main_probs),
    }


# ─── Classification metrics ───────────────────────────────────────────────────

def compute_classification_metrics(r):
    print("\n── Classification Metrics ──────────────────────────────────")
    print(classification_report(r["true"], r["pred"],
                                 target_names=MAIN_CLASS_NAMES,
                                 zero_division=0))

    macro_f1 = f1_score(r["true"], r["pred"], average="macro", zero_division=0)
    print(f"Macro-averaged F1: {macro_f1:.4f}")

    # Confusion matrix
    cm = confusion_matrix(r["true"], r["pred"])
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(MAIN_CLASS_NAMES)))
    ax.set_yticks(range(len(MAIN_CLASS_NAMES)))
    ax.set_xticklabels(MAIN_CLASS_NAMES, rotation=30, ha="right")
    ax.set_yticklabels(MAIN_CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")
    plt.colorbar(im, ax=ax)
    for i in range(len(MAIN_CLASS_NAMES)):
        for j in range(len(MAIN_CLASS_NAMES)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")
    return macro_f1


# ─── Calibration metrics ─────────────────────────────────────────────────────

def compute_ece(confidences, corrects, n_bins=N_ECE_BINS):
    """
    Expected Calibration Error.
    ECE = Σ_m (|B_m| / N) * |acc(B_m) - conf(B_m)|
    """
    bins = np.linspace(0, 1, n_bins + 1)
    ece, mce = 0.0, 0.0
    bin_data = []

    for i in range(n_bins):
        lo, hi  = bins[i], bins[i + 1]
        mask    = (confidences >= lo) & (confidences < hi)
        n_bin   = mask.sum()
        if n_bin == 0:
            bin_data.append({"conf": (lo + hi) / 2, "acc": 0, "n": 0})
            continue

        acc_bin  = corrects[mask].mean()
        conf_bin = confidences[mask].mean()
        gap      = abs(acc_bin - conf_bin)

        ece += (n_bin / len(confidences)) * gap
        mce  = max(mce, gap)
        bin_data.append({"conf": conf_bin, "acc": acc_bin, "n": n_bin})

    return ece, mce, bin_data


def compute_calibration_metrics(r):
    print("\n── Calibration Metrics ─────────────────────────────────────")
    corrects = (r["pred"] == r["true"]).astype(float)
    ece, mce, bin_data = compute_ece(r["confidence"], corrects)

    # Brier score (one-vs-all, averaged across classes)
    brier = 0.0
    for c in range(len(MAIN_CLASS_NAMES)):
        true_binary = (r["true"] == c).astype(float)
        pred_prob_c = r["probs"][:, c]
        brier      += brier_score_loss(true_binary, pred_prob_c)
    brier /= len(MAIN_CLASS_NAMES)

    print(f"  ECE:         {ece:.4f}  (0 = perfect, 1 = worst)")
    print(f"  MCE:         {mce:.4f}  (worst single bin)")
    print(f"  Brier score: {brier:.4f} (0 = perfect, 1 = worst)")

    # Reliability diagram
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    confs = [b["conf"] for b in bin_data if b["n"] > 0]
    accs  = [b["acc"]  for b in bin_data if b["n"] > 0]
    ax.bar(confs, accs, width=1.0/N_ECE_BINS, align="center",
           color="steelblue", alpha=0.6, label="Model")
    ax.set_xlabel("Mean confidence in bin")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(f"Reliability Diagram\nECE={ece:.4f}  MCE={mce:.4f}  Brier={brier:.4f}")
    ax.legend()
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "reliability_diagram.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

    return ece, mce, brier


# ─── Uncertainty-specific metrics ────────────────────────────────────────────

def compute_uncertainty_metrics(r):
    print("\n── Uncertainty Metrics ─────────────────────────────────────")
    is_wrong = (r["pred"] != r["true"]).astype(float)

    # Spearman correlation: does higher entropy predict errors?
    rho, pval = spearmanr(r["entropy"], is_wrong)
    print(f"  Uncertainty–error Spearman ρ = {rho:.4f}  (p={pval:.4f})")
    print(f"  (Positive ρ = higher uncertainty on wrong predictions — desired)")
    print(f"  Mean entropy (correct):   {r['entropy'][is_wrong==0].mean():.4f}")
    print(f"  Mean entropy (incorrect): {r['entropy'][is_wrong==1].mean():.4f}")
    print(f"  Mean aleatoric:  {r['aleatoric'].mean():.4f}")
    print(f"  Mean epistemic:  {r['epistemic'].mean():.4f}")

    # Rejection curve: sort by entropy, exclude most uncertain, measure accuracy
    order     = np.argsort(r["entropy"])   # ascending: most confident first
    thresholds = np.linspace(0, 0.9, 19)  # exclude 0% to 90%
    retained_accs = []
    retained_fracs = []

    for frac in thresholds:
        n_keep = max(1, int(len(order) * (1 - frac)))
        kept   = order[:n_keep]
        acc    = (r["pred"][kept] == r["true"][kept]).mean()
        retained_accs.append(acc)
        retained_fracs.append(1 - frac)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: rejection curve
    axes[0].plot(retained_fracs, retained_accs, "o-", color="steelblue")
    axes[0].set_xlabel("Fraction of test set retained (most confident first)")
    axes[0].set_ylabel("Accuracy on retained subset")
    axes[0].set_title("Rejection Curve\n(Should rise as uncertain examples excluded)")
    axes[0].set_xlim(0, 1); axes[0].set_ylim(0, 1)

    # Right: entropy by correct/incorrect
    axes[1].hist(r["entropy"][is_wrong==0], bins=15, alpha=0.6, label="Correct", color="green")
    axes[1].hist(r["entropy"][is_wrong==1], bins=15, alpha=0.6, label="Incorrect", color="red")
    axes[1].set_xlabel("Predictive entropy H[y|x]")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"Entropy Distribution\nSpearman ρ={rho:.3f} (p={pval:.3f})")
    axes[1].legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "uncertainty_analysis.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Saved: {path}")

    return rho, pval


# ─── Summary CSV ─────────────────────────────────────────────────────────────

def save_summary(macro_f1, ece, mce, brier, rho, pval):
    path = os.path.join(OUTPUT_DIR, "evaluation_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value", "interpretation"])
        w.writerow(["macro_f1",   f"{macro_f1:.4f}", "Classification quality (0–1, higher better)"])
        w.writerow(["ECE",        f"{ece:.4f}",       "Calibration error (0=perfect)"])
        w.writerow(["MCE",        f"{mce:.4f}",       "Worst-case calibration error"])
        w.writerow(["Brier",      f"{brier:.4f}",     "Proper scoring rule (0=perfect)"])
        w.writerow(["entropy_error_spearman_rho", f"{rho:.4f}", "Uncertainty tracks errors (>0 desired)"])
        w.writerow(["entropy_error_spearman_p",   f"{pval:.4f}", "p-value for above correlation"])
    print(f"\n  Summary saved: {path}")


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "reliability_diagrams"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "confusion_matrices"),   exist_ok=True)

    print("=" * 60)
    print("Full Evaluation — Test Set")
    print(f"Device: {DEVICE}")
    print("=" * 60)

    model   = load_model()
    loaders = get_dataloaders(LABELS_CSV, batch_size=1)
    results = run_mc_inference(model, loaders["test"])

    macro_f1        = compute_classification_metrics(results)
    ece, mce, brier = compute_calibration_metrics(results)
    rho, pval       = compute_uncertainty_metrics(results)

    save_summary(macro_f1, ece, mce, brier, rho, pval)

    print("\n" + "=" * 60)
    print("Evaluation complete. Files saved to outputs/")
    print("\nNext step: python src/api.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
