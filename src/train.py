# src/train.py
# Step 4: Train the CNN.
#
# What happens here:
#   For each epoch (one full pass through the training data):
#     1. Feed batches of images through the model → get predictions
#     2. Compute loss: how wrong were the predictions?
#     3. Backpropagate: compute gradients (which direction to nudge each weight)
#     4. Optimiser step: actually nudge the weights
#     5. Evaluate on the val set (no weight updates here — just measuring)
#     6. If val loss improved, save the model checkpoint
#
# Two losses are computed and added together:
#   - main_loss: CrossEntropy for the 4-class main prediction
#   - sub_loss:  CrossEntropy for the 19-class subclass prediction
#   Total loss = main_loss + 0.5 * sub_loss
#   The 0.5 weight means the main class task "leads" and subclass is secondary.
#   This is a hyperparameter you can tune.

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from dataset import get_dataloaders
from model import GalaxyClassifier

# ─── Hyperparameters ──────────────────────────────────────────────────────────
LABELS_CSV     = os.path.join("data", "labels.csv")
MODEL_SAVE_DIR = "models"
CHECKPOINT     = os.path.join(MODEL_SAVE_DIR, "best_model.pt")

EPOCHS         = 50        # Total training epochs. With a tiny dataset, 50 is reasonable.
BATCH_SIZE     = 8         # Safe for RTX 3060 at 224×224. Increase to 16 if no OOM.
LEARNING_RATE  = 1e-4      # Small LR because we're fine-tuning a pretrained backbone.
DROPOUT_P      = 0.5       # Dropout probability — both for regularisation and MC inference.
SUB_LOSS_WEIGHT = 0.5      # Weight of subclass loss relative to main class loss.

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader, criterion, optimiser, device):
    model.train()
    total_loss, correct_main, correct_sub, n = 0.0, 0, 0, 0

    for images, main_labels, sub_labels in tqdm(loader, desc="  Train", leave=False):
        images      = images.to(device)
        main_labels = main_labels.to(device)
        sub_labels  = sub_labels.to(device)

        optimiser.zero_grad()
        main_logits, sub_logits = model(images)

        loss_main = criterion(main_logits, main_labels)
        loss_sub  = criterion(sub_logits,  sub_labels)
        loss      = loss_main + SUB_LOSS_WEIGHT * loss_sub

        loss.backward()
        optimiser.step()

        total_loss   += loss.item() * images.size(0)
        correct_main += (main_logits.argmax(1) == main_labels).sum().item()
        correct_sub  += (sub_logits.argmax(1)  == sub_labels).sum().item()
        n            += images.size(0)

    return total_loss / n, correct_main / n, correct_sub / n


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct_main, correct_sub, n = 0.0, 0, 0, 0

    for images, main_labels, sub_labels in loader:
        images      = images.to(device)
        main_labels = main_labels.to(device)
        sub_labels  = sub_labels.to(device)

        main_logits, sub_logits = model(images)
        loss_main = criterion(main_logits, main_labels)
        loss_sub  = criterion(sub_logits,  sub_labels)
        loss      = loss_main + SUB_LOSS_WEIGHT * loss_sub

        total_loss   += loss.item() * images.size(0)
        correct_main += (main_logits.argmax(1) == main_labels).sum().item()
        correct_sub  += (sub_logits.argmax(1)  == sub_labels).sum().item()
        n            += images.size(0)

    return total_loss / n, correct_main / n, correct_sub / n


def main():
    print("=" * 60)
    print(f"Training on: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

    # Load data
    print("\nLoading dataset...")
    loaders = get_dataloaders(LABELS_CSV, batch_size=BATCH_SIZE)

    # Build model
    model = GalaxyClassifier(dropout_p=DROPOUT_P).to(DEVICE)
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Loss and optimiser
    # CrossEntropyLoss = softmax + negative log likelihood, standard for classification
    criterion = nn.CrossEntropyLoss()

    # AdamW = Adam with proper weight decay (L2 regularisation).
    # Only fine-tune the classifier heads at first; optionally unfreeze backbone later.
    optimiser = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # Cosine annealing: slowly decreases the learning rate to 0 over all epochs.
    # Better than a fixed LR for small datasets — helps the model settle.
    scheduler = CosineAnnealingLR(optimiser, T_max=EPOCHS, eta_min=1e-6)

    best_val_loss = float("inf")
    history = []

    print(f"\nTraining for {EPOCHS} epochs...\n")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc_main, train_acc_sub = train_one_epoch(
            model, loaders["train"], criterion, optimiser, DEVICE)
        val_loss, val_acc_main, val_acc_sub = evaluate(
            model, loaders["val"], criterion, DEVICE)

        scheduler.step()

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            torch.save({
                "epoch":      epoch,
                "model_state": model.state_dict(),
                "val_loss":   val_loss,
                "val_acc_main": val_acc_main,
            }, CHECKPOINT)
            marker = " ← best"
        else:
            marker = ""

        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "val_loss": val_loss,
            "train_acc_main": train_acc_main, "val_acc_main": val_acc_main,
            "train_acc_sub": train_acc_sub, "val_acc_sub": val_acc_sub,
        })

        print(
            f"Epoch {epoch:3d}/{EPOCHS}  "
            f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
            f"main_acc={val_acc_main:.3f}  sub_acc={val_acc_sub:.3f}"
            f"{marker}"
        )

    print(f"\nDone. Best model saved to: {CHECKPOINT}")
    print(f"Best val loss: {best_val_loss:.4f}")
    print("\nNext step: python src/evaluate.py")


if __name__ == "__main__":
    main()
