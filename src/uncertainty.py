# src/uncertainty.py
# MC Dropout inference with proper per-class subclass resolution.
#
# Math summary:
#   T forward passes → T softmax vectors
#   Mean across T    → predictive distribution p̄
#   H[y|x]          = -Σ p̄ log p̄              (total uncertainty)
#   Aleatoric       = (1/T) Σ_t H[y_t]          (avg per-pass entropy)
#   Epistemic MI    = H[y|x] - Aleatoric         (disagreement across passes)

import torch
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass, field
from typing import Optional

from dataset import (
    IDX_TO_MAIN, IDX_TO_SUB, FIXED_SUBCLASS,
    resolve_subclass_prediction
)

MC_SAMPLES = 50


def uncertainty_label(entropy: float, n_classes: int = 4) -> str:
    ratio = entropy / np.log(n_classes)
    if ratio < 0.20:   return "very confident"
    elif ratio < 0.40: return "confident"
    elif ratio < 0.60: return "uncertain"
    elif ratio < 0.80: return "very uncertain"
    else:              return "maximally uncertain"


@dataclass
class UncertaintyResult:
    # Main class
    main_class:           str
    main_class_idx:       int
    main_confidence:      float
    main_probs:           list       # length 4, one per main class

    # Subclass — resolved correctly per main class
    subclass:             str
    subclass_confidence:  float
    subclass_probs:       dict       # only valid subclasses for this main class

    # Uncertainty decomposition
    predictive_entropy:   float      # H[y|x] — total
    aleatoric_entropy:    float      # E[H per pass] — irreducible
    epistemic_mi:         float      # I[y;ω|x] — reducible with more data

    uncertainty_label:    str


def mc_predict(model, image_tensor: torch.Tensor,
               device: torch.device,
               n_samples: int = MC_SAMPLES) -> UncertaintyResult:

    model.eval()
    model.enable_dropout()   # Keep dropout ON for stochastic passes

    image_tensor = image_tensor.to(device)

    main_probs_all = []
    sub_probs_all  = []

    with torch.no_grad():
        for _ in range(n_samples):
            main_logits, sub_logits = model(image_tensor)
            main_probs_all.append(F.softmax(main_logits, dim=1).cpu().numpy())
            sub_probs_all.append(F.softmax(sub_logits,   dim=1).cpu().numpy())

    main_probs_all = np.array(main_probs_all).squeeze(1)   # (T, 4)
    sub_probs_all  = np.array(sub_probs_all).squeeze(1)    # (T, num_subclasses)

    # ── Predictive distributions ───────────────────────────────────────────
    mean_main = main_probs_all.mean(axis=0)   # (4,)
    mean_sub  = sub_probs_all.mean(axis=0)    # (num_subclasses,)

    main_idx   = int(np.argmax(mean_main))
    main_class = IDX_TO_MAIN[main_idx]

    # ── Uncertainty decomposition ──────────────────────────────────────────
    eps = 1e-8
    H_pred      = float(-np.sum(mean_main * np.log(mean_main + eps)))
    per_pass_H  = -np.sum(main_probs_all * np.log(main_probs_all + eps), axis=1)
    H_aleatoric = float(per_pass_H.mean())
    MI_epistemic = max(0.0, H_pred - H_aleatoric)

    # ── Subclass resolution ────────────────────────────────────────────────
    # For lenticular/irregular: always fixed, bypass the sub head
    # For elliptical/spiral:    mask to valid subclass indices only
    subclass_name, sub_conf = resolve_subclass_prediction(
        main_class, mean_sub.tolist()
    )

    # Build a named probability dict for only the valid subclasses
    from dataset import VALID_SUB_INDICES, IDX_TO_SUB as _idx_to_sub
    valid_idxs = VALID_SUB_INDICES.get(main_class, [])
    if valid_idxs:
        valid_probs_raw = np.array([mean_sub[i] for i in valid_idxs])
        total = valid_probs_raw.sum()
        valid_probs_norm = valid_probs_raw / total if total > 0 else valid_probs_raw
        subclass_probs_named = {
            _idx_to_sub[idx]: round(float(p), 4)
            for idx, p in zip(valid_idxs, valid_probs_norm)
        }
    else:
        subclass_probs_named = {subclass_name: 1.0}

    return UncertaintyResult(
        main_class          = main_class,
        main_class_idx      = main_idx,
        main_confidence     = float(mean_main[main_idx]),
        main_probs          = mean_main.tolist(),
        subclass            = subclass_name,
        subclass_confidence = sub_conf,
        subclass_probs      = subclass_probs_named,
        predictive_entropy  = H_pred,
        aleatoric_entropy   = H_aleatoric,
        epistemic_mi        = MI_epistemic,
        uncertainty_label   = uncertainty_label(H_pred),
    )
