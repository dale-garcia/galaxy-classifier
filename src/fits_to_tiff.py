# src/fits_to_tiff.py
# Step 2 of the pipeline: convert every FITS file to a calibrated 16-bit TIFF.
#
# Why this step exists:
#   Your CNN cannot read FITS directly — PyTorch works with standard image formats.
#   TIFF is chosen because it supports 16-bit lossless storage, preserving the full
#   dynamic range of the raw telescope data. JPEG would discard faint structure.
#
# What "calibrated" means here:
#   Raw FITS pixel values are arbitrary detector counts (ADU), not brightness.
#   We apply an asinh stretch — the standard astronomical stretch — which compresses
#   bright cores without destroying faint outer structure, unlike log or linear.
#   The stretched values are then scaled to 16-bit (0–65535) and saved as TIFF.
#
# Output: data/raw/tiff/<class>/<galaxy>_<subclass>.tiff  (same folder structure as FITS)

import os
import numpy as np
from astropy.io import fits
from PIL import Image
from tqdm import tqdm

FITS_ROOT = os.path.join("data", "raw", "fits")
TIFF_ROOT = os.path.join("data", "raw", "tiff")

# Target image size fed to the CNN later.
# 224×224 is standard for ResNet/VGG-style CNNs — keeps pretrained weight compatibility.
TARGET_SIZE = (224, 224)


def asinh_stretch(data, a=0.1):
    """
    Asinh stretch: compress dynamic range without destroying faint structure.
    
    The parameter 'a' controls the transition point between linear (faint) and
    logarithmic (bright) behaviour. a=0.1 means the stretch is nearly linear
    below 10% of the data range and logarithmic above it.
    
    Formula: stretched = asinh(data / a) / asinh(1 / a)
    This maps [0, max] → [0, 1] with the faint end preserved nearly linearly.
    """
    # Clip negative values (can occur in sky-subtracted FITS data)
    data = np.clip(data, 0, None)
    
    # Subtract sky background: use the 10th percentile as a robust sky estimate
    sky = np.percentile(data, 10)
    data = data - sky
    data = np.clip(data, 0, None)
    
    # Normalise to [0, 1] before stretching
    vmax = np.percentile(data, 99.5)   # 99.5th percentile avoids saturation spikes
    if vmax == 0:
        return np.zeros_like(data, dtype=np.float32)
    
    data_norm = data / vmax
    
    # Apply asinh stretch
    stretched = np.arcsinh(data_norm / a) / np.arcsinh(1.0 / a)
    
    # Clip to [0, 1]
    return np.clip(stretched, 0, 1).astype(np.float32)


def fits_to_tiff(fits_path, tiff_path):
    """
    Load one FITS file, stretch it, resize to TARGET_SIZE, save as 16-bit TIFF.
    
    FITS files often contain multiple HDUs (Header/Data Units).
    The primary image is usually HDU 0; if that's empty we try HDU 1.
    """
    with fits.open(fits_path) as hdul:
        # Find the first HDU with 2D image data
        data = None
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim >= 2:
                data = hdu.data.astype(np.float32)
                break
        
        if data is None:
            raise ValueError(f"No image data found in {fits_path}")
        
        # If 3D (e.g. multiple exposures stacked), take first slice
        if data.ndim == 3:
            data = data[0]
    
    # Apply astronomical stretch
    stretched = asinh_stretch(data)
    
    # Scale to 16-bit integer range
    img_16bit = (stretched * 65535).astype(np.uint16)
    
    # Convert to PIL Image and resize
    # PIL doesn't natively handle uint16 arrays — we use mode 'I;16'
    pil_img = Image.fromarray(img_16bit, mode='I;16')
    pil_img = pil_img.resize(TARGET_SIZE, Image.LANCZOS)
    
    # Save as TIFF (lossless by default in PIL)
    os.makedirs(os.path.dirname(tiff_path), exist_ok=True)
    pil_img.save(tiff_path, format='TIFF')


def main():
    print("=" * 60)
    print("FITS → TIFF Converter")
    print(f"Input:  {FITS_ROOT}")
    print(f"Output: {TIFF_ROOT}")
    print(f"Target size: {TARGET_SIZE[0]}×{TARGET_SIZE[1]} pixels")
    print("=" * 60)

    # Collect all FITS files
    fits_files = []
    for class_name in os.listdir(FITS_ROOT):
        class_dir = os.path.join(FITS_ROOT, class_name)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.endswith('.fits') or fname.endswith('.fit'):
                fits_files.append((
                    os.path.join(class_dir, fname),
                    class_name,
                    fname
                ))

    if not fits_files:
        print("No FITS files found. Run download_fits.py first.")
        return

    ok, errors = 0, []

    for fits_path, class_name, fname in tqdm(fits_files, desc="Converting", unit="file"):
        # Build matching TIFF path (same subfolder, new extension)
        tiff_name = os.path.splitext(fname)[0] + '.tiff'
        tiff_path = os.path.join(TIFF_ROOT, class_name, tiff_name)

        if os.path.exists(tiff_path):
            ok += 1
            continue

        try:
            fits_to_tiff(fits_path, tiff_path)
            ok += 1
        except Exception as e:
            print(f"\n  ERROR converting {fname}: {e}")
            errors.append(fname)

    print(f"\nConverted: {ok} / {len(fits_files)}")
    if errors:
        print(f"Errors on: {errors}")
    print("\nNext step: python src/prepare_dataset.py")


if __name__ == "__main__":
    main()
