# src/model.py
# The CNN with MC Dropout for Bayesian uncertainty estimation.
#
# Architecture: Two-stage output
#   Stage 1 — Main class head:    predicts one of 4 classes (E, S0, Spiral, Irr)
#   Stage 2 — Subclass head:      predicts one of 19 subclasses
#
# Both heads share the same CNN backbone (ResNet-18 pretrained on ImageNet).
# This is transfer learning: the backbone already knows how to detect edges,
# textures, and shapes from ImageNet training. We just retrain the final layers
# to recognise galaxy morphology instead of cats and dogs.
#
# MC Dropout:
#   Dropout layers are kept ACTIVE at inference time (model.train() is not called,
#   but dropout is explicitly enabled). Running T forward passes gives T slightly
#   different predictions — the spread across them IS the uncertainty estimate.
#   See src/uncertainty.py for the entropy decomposition.

import torch
import torch.nn as nn
import torchvision.models as models
from dataset import NUM_MAIN_CLASSES, NUM_SUBCLASSES


class GalaxyClassifier(nn.Module):
    """
    ResNet-18 backbone with two classification heads and MC Dropout.

    The backbone's final layer (fc) is replaced with:
      - A shared feature layer with Dropout
      - A main-class head (4 outputs)
      - A subclass head (19 outputs)

    Dropout probability p=0.5 is the standard default.
    This is the same Dropout used during training for regularisation;
    leaving it active at inference gives the MC Dropout uncertainty estimate.
    """

    def __init__(self, dropout_p: float = 0.5):
        super().__init__()

        # ── Backbone ─────────────────────────────────────────────────────────
        # ResNet-18: 18-layer CNN, smallest member of the ResNet family.
        # weights=DEFAULT loads ImageNet pretrained weights.
        # For a small dataset, pretrained weights are far better than random init.
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        # Remove ResNet's original final classifier (outputs 1000 ImageNet classes)
        # We keep everything up to the global average pooling layer.
        # After the backbone, each image is a 512-dimensional feature vector.
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])
        self.feature_dim = 512   # ResNet-18 outputs 512 features before the classifier

        # ── Dropout ───────────────────────────────────────────────────────────
        # This ONE layer is both the regulariser during training AND
        # the source of stochasticity during MC inference.
        self.dropout = nn.Dropout(p=dropout_p)

        # ── Classification heads ─────────────────────────────────────────────
        # Main class head: 512 → 4
        self.main_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),       # Second dropout layer for more uncertainty signal
            nn.Linear(256, NUM_MAIN_CLASSES),
        )

        # Subclass head: 512 → 19
        self.sub_head = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_p),
            nn.Linear(256, NUM_SUBCLASSES),
        )

    def forward(self, x):
        """
        x: image tensor of shape (batch, 3, 224, 224)

        Returns:
            main_logits: (batch, 4)   — raw scores for 4 main classes
            sub_logits:  (batch, 19)  — raw scores for 19 subclasses
        """
        # Extract features: (batch, 512, 1, 1) → flatten → (batch, 512)
        features = self.backbone(x)
        features = torch.flatten(features, 1)
        features = self.dropout(features)

        main_logits = self.main_head(features)
        sub_logits  = self.sub_head(features)

        return main_logits, sub_logits

    def enable_dropout(self):
        """
        Call this before MC inference to ensure Dropout is active even in eval mode.
        PyTorch's model.eval() normally disables Dropout — this overrides that.
        Only the Dropout layers are re-enabled; BatchNorm stays in eval mode (correct).
        """
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.train()
