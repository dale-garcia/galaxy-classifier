# Galaxy Morphological Classification API

A prototype Bayesian CNN that classifies galaxy images by morphological type
and reports calibrated uncertainty alongside every prediction.

## What it does

Upload a galaxy image → receive:
- **Predicted class**: Elliptical, Lenticular, Spiral, or Irregular
- **Predicted subclass**: E0–E7 for ellipticals, Sa/Sb/Sc/Sd/SBa/SBb/SBc/SBd for spirals
- **Uncertainty decomposition**: total entropy split into aleatoric (image is ambiguous)
  and epistemic (model needs more data) components via MC Dropout

## Architecture decisions (all justified, not defaults)

| Decision | Why |
|---|---|
| CNN over Vision Transformer | ViTs need large datasets to outperform CNNs. At ~50 images per class, CNN's built-in spatial inductive bias wins (Dosovitskiy et al. 2020) |
| MC Dropout for uncertainty | Gal & Ghahramani (2016) proved dropout + weight decay = variational Bayesian inference. One model, free uncertainty estimate |
| TIFF as internal format | 16-bit lossless, preserves faint astronomical detail that JPEG destroys |
| Two-output head | Main class + subclass predicted separately; lenticular/irregular return fixed labels (no meaningful subclasses) |

## Uncertainty math