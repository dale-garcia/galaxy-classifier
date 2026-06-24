# src/download_fits.py
# Downloads FITS files from SDSS for a curated list of 100+ galaxies.
# Run from your project root: python src/download_fits.py
#
# Galaxies outside SDSS coverage will print WARNING and be skipped.
# For those, see the MANUAL DOWNLOAD section printed at the end.

import os
from astroquery.simbad import Simbad
from astroquery.sdss import SDSS
from astropy import coordinates as coords
from astropy import units as u
from tqdm import tqdm

# ─────────────────────────────────────────────────────────────────────────────
# GALAXY LIST  —  ("SIMBAD name", "class", "subclass", "difficulty")
# difficulty: "clear" = good training example / "hard" = good test example
# ─────────────────────────────────────────────────────────────────────────────
GALAXIES = [

    # ═══════════════════════════════════════════════════════════════
    # ELLIPTICAL  (target: ~25 galaxies, E0–E7 spread)
    # ═══════════════════════════════════════════════════════════════

    # E0 — nearly round
    ("M87",       "elliptical", "E0", "clear"),   # Famous jet, Virgo cluster
    ("M89",       "elliptical", "E0", "clear"),   # Very round, clean
    ("NGC 4552",  "elliptical", "E0", "clear"),   # Virgo, no rotation
    ("NGC 4621",  "elliptical", "E0", "clear"),   # M59, well-studied
    ("NGC 1399",  "elliptical", "E0", "clear"),   # Fornax cluster centre

    # E1–E2
    ("NGC 3379",  "elliptical", "E1", "clear"),   # M105, very bright
    ("NGC 4649",  "elliptical", "E2", "clear"),   # M60, large Virgo elliptical
    ("NGC 4472",  "elliptical", "E2", "clear"),   # M49, brightest in Virgo
    ("NGC 1404",  "elliptical", "E2", "clear"),   # Fornax, close pair with 1399
    ("NGC 4636",  "elliptical", "E2", "clear"),   # X-ray bright elliptical

    # E3–E4
    ("NGC 4365",  "elliptical", "E3", "clear"),   # Mid elongation
    ("NGC 1052",  "elliptical", "E4", "clear"),   # LINER nucleus, well-studied
    ("NGC 4564",  "elliptical", "E4", "clear"),   # Clearly flattened
    ("NGC 3608",  "elliptical", "E3", "clear"),   # Leo group
    ("NGC 4387",  "elliptical", "E3", "clear"),   # Virgo dwarf elliptical

    # E5–E6
    ("M59",       "elliptical", "E5", "clear"),   # Good contrast vs E0s
    ("NGC 4660",  "elliptical", "E5", "clear"),   # Virgo, fast rotator
    ("NGC 3193",  "elliptical", "E5", "clear"),   # Leo triplet neighbour
    ("NGC 4478",  "elliptical", "E5", "clear"),   # Near M87, smaller

    # E7 — very flattened, approaches lenticular (hard boundary)
    ("NGC 3377",  "elliptical", "E6", "clear"),
    ("NGC 4564",  "elliptical", "E6", "hard"),    # Borderline E/S0
    ("NGC 2768",  "elliptical", "E6", "hard"),    # Sometimes classified S0
    ("NGC 4660",  "elliptical", "E5", "hard"),    # Fast rotating — ambiguous
    ("NGC 1700",  "elliptical", "E4", "clear"),
    ("NGC 0821",  "elliptical", "E6", "hard"),    # Isolated, relic?

    # ═══════════════════════════════════════════════════════════════
    # LENTICULAR / S0  (target: ~15 galaxies)
    # Hardest class — borders both elliptical and spiral
    # ═══════════════════════════════════════════════════════════════

    ("NGC 5866",  "lenticular", "S0", "clear"),   # THE textbook edge-on S0
    ("NGC 4111",  "lenticular", "S0", "clear"),   # Edge-on, no arms, clear disk
    ("NGC 3115",  "lenticular", "S0", "clear"),   # Spindle galaxy, classic
    ("NGC 2787",  "lenticular", "S0", "clear"),   # Barred lenticular
    ("NGC 4150",  "lenticular", "S0", "clear"),   # Small, well-resolved
    ("NGC 4262",  "lenticular", "S0", "clear"),   # Virgo, ring feature
    ("NGC 4459",  "lenticular", "S0", "clear"),   # Virgo, dust ring
    ("NGC 2985",  "lenticular", "S0", "clear"),
    ("NGC 4526",  "lenticular", "S0", "hard"),    # Sometimes classed as Sa
    ("NGC 5422",  "lenticular", "S0", "hard"),    # Edge-on, hard vs E7
    ("NGC 4339",  "lenticular", "S0", "hard"),    # Low-luminosity, featureless
    ("NGC 4660",  "lenticular", "S0", "hard"),    # Disputed E/S0
    ("NGC 4550",  "lenticular", "S0", "hard"),    # Counter-rotating disk — very unusual
    ("NGC 3032",  "lenticular", "S0", "clear"),
    ("NGC 4203",  "lenticular", "S0", "clear"),   # LINER nucleus

    # ═══════════════════════════════════════════════════════════════
    # SPIRAL — UNBARRED  (target: ~25 galaxies, Sa/Sb/Sc/Sd spread)
    # ═══════════════════════════════════════════════════════════════

    # Sa — tight arms, large bulge
    ("M81",       "spiral", "Sa", "clear"),       # Iconic grand-design spiral
    ("M104",      "spiral", "Sa", "hard"),         # Sombrero — disputed Sa/S0
    ("NGC 4594",  "spiral", "Sa", "hard"),         # = M104, alt name
    ("NGC 2841",  "spiral", "Sa", "clear"),        # Flocculent, tight arms
    ("NGC 4594",  "spiral", "Sa", "clear"),
    ("NGC 7814",  "spiral", "Sa", "clear"),        # Edge-on, large bulge

    # Sb — intermediate
    ("M31",       "spiral", "Sb", "clear"),        # Andromeda — very large
    ("M51",       "spiral", "Sb", "clear"),        # Whirlpool + companion
    ("M63",       "spiral", "Sb", "clear"),        # Sunflower galaxy, flocculent
    ("NGC 2903",  "spiral", "Sb", "clear"),        # Bright field spiral
    ("NGC 4321",  "spiral", "Sb", "clear"),        # M100, grand design
    ("NGC 3031",  "spiral", "Sb", "clear"),        # = M81 alt name
    ("NGC 5194",  "spiral", "Sb", "clear"),        # = M51 alt name
    ("M90",       "spiral", "Sb", "hard"),         # Blueshifted — approaching us

    # Sc — loose arms, small bulge
    ("M101",      "spiral", "Sc", "clear"),        # Pinwheel — very open
    ("M33",       "spiral", "Sc", "clear"),        # Triangulum — loose, small bulge
    ("NGC 6946",  "spiral", "Sc", "clear"),        # Fireworks galaxy
    ("NGC 2997",  "spiral", "Sc", "clear"),        # Southern sky but SDSS may cover
    ("M74",       "spiral", "Sc", "clear"),        # Face-on, very open
    ("NGC 5457",  "spiral", "Sc", "clear"),        # = M101 alt name
    ("NGC 3184",  "spiral", "Sc", "clear"),        # Face-on, low surface brightness

    # Sd — very loose, almost irregular (hard boundary)
    ("NGC 4236",  "spiral", "Sd", "hard"),         # Very loose — borders irregular
    ("NGC 7793",  "spiral", "Sd", "hard"),
    ("NGC 4395",  "spiral", "Sd", "hard"),         # Extremely low surface brightness

    # ═══════════════════════════════════════════════════════════════
    # SPIRAL — BARRED  (target: ~20 galaxies, SBa/SBb/SBc spread)
    # ═══════════════════════════════════════════════════════════════

    # SBa — tight + bar
    ("NGC 1433",  "spiral", "SBa", "clear"),
    ("NGC 4725",  "spiral", "SBa", "clear"),       # One-armed barred
    ("NGC 1291",  "spiral", "SBa", "clear"),
    ("NGC 2217",  "spiral", "SBa", "clear"),

    # SBb — intermediate + bar (most recognisable)
    ("NGC 1300",  "spiral", "SBb", "clear"),       # THE textbook barred spiral
    ("NGC 1365",  "spiral", "SBb", "clear"),       # Strong prominent bar
    ("NGC 7479",  "spiral", "SBb", "hard"),        # Asymmetric arms
    ("NGC 1097",  "spiral", "SBb", "clear"),       # Seyfert nucleus
    ("NGC 1672",  "spiral", "SBb", "clear"),
    ("NGC 3351",  "spiral", "SBb", "clear"),       # M95
    ("NGC 3627",  "spiral", "SBb", "clear"),       # M66, Leo triplet
    ("NGC 4303",  "spiral", "SBb", "clear"),       # M61

    # SBc — loose + bar
    ("NGC 1073",  "spiral", "SBc", "clear"),
    ("NGC 2903",  "spiral", "SBc", "hard"),        # Sometimes classed SBb
    ("NGC 4123",  "spiral", "SBc", "clear"),
    ("NGC 3198",  "spiral", "SBc", "clear"),       # Dark matter rotation curve galaxy
    ("NGC 7741",  "spiral", "SBc", "clear"),
    ("NGC 4027",  "spiral", "SBc", "hard"),        # One arm — disturbed

    # SBd — very loose bar (borders irregular)
    ("NGC 4236",  "spiral", "SBd", "hard"),
    ("NGC 1313",  "spiral", "SBd", "hard"),        # Starburst, asymmetric

    # ═══════════════════════════════════════════════════════════════
    # IRREGULAR  (target: ~15 galaxies)
    # ═══════════════════════════════════════════════════════════════

    ("NGC 1427A", "irregular", "Irr",  "clear"),   # Clean irregular, no symmetry
    ("NGC 4038",  "irregular", "Irr",  "clear"),   # Antennae merger
    ("NGC 4449",  "irregular", "Irr",  "clear"),   # Magellanic-type, well-imaged
    ("NGC 1569",  "irregular", "Irr",  "clear"),   # Starburst dwarf
    ("NGC 3077",  "irregular", "Irr",  "clear"),   # Disrupted by M81 group
    ("NGC 4485",  "irregular", "Irr",  "clear"),   # Interacting with NGC 4490
    ("NGC 4490",  "irregular", "Irr",  "hard"),    # = "Cocoon" — mid-merger
    ("IC 10",     "irregular", "Irr",  "clear"),   # Local Group starburst
    ("NGC 1705",  "irregular", "Irr",  "clear"),   # Blue compact dwarf
    ("NGC 5253",  "irregular", "Irr",  "clear"),   # Blue compact, starburst
    ("NGC 4618",  "irregular", "Irr",  "hard"),    # One-armed — borders SBc
    ("NGC 3239",  "irregular", "Irr",  "hard"),    # Disrupted, hard to classify
    ("NGC 4395",  "irregular", "Irr",  "hard"),    # Also listed as Sd — ambiguous
    ("Arp 220",   "irregular", "Irr",  "hard"),    # ULIRG merger — extreme case
    ("NGC 520",   "irregular", "Irr",  "hard"),    # Mid-merger, very disturbed
]

BANDS      = ['r']
OUTPUT_DIR = os.path.join("data", "raw", "fits")


def resolve_coords(name):
    result = Simbad.query_object(name)
    if result is None:
        return None
    return coords.SkyCoord(
        ra=result['ra'][0], dec=result['dec'][0],
        unit=(u.deg, u.deg), frame='icrs'
    )


def download_one(name, label, subclass, difficulty):
    save_dir  = os.path.join(OUTPUT_DIR, label)
    os.makedirs(save_dir, exist_ok=True)

    safe_name = name.replace(" ", "_").replace("/", "-")
    out_path  = os.path.join(save_dir, f"{safe_name}_{subclass}_{difficulty}_r.fits")

    if os.path.exists(out_path):
        print(f"  Already exists: {safe_name}")
        return "skip"

    sky = resolve_coords(name)
    if sky is None:
        print(f"  WARNING: SIMBAD could not resolve '{name}'")
        return "fail"

    xid = SDSS.query_region(sky, spectro=False, radius=0.02 * u.deg)
    if xid is None:
        print(f"  WARNING: '{name}' outside SDSS coverage → add to manual list")
        return "manual"

    images = SDSS.get_images(
        run=xid['run'][0], rerun=xid['rerun'][0],
        camcol=xid['camcol'][0], field=xid['field'][0],
        band=BANDS
    )
    if not images:
        print(f"  WARNING: SDSS returned no image for '{name}'")
        return "fail"

    images[0].writeto(out_path, overwrite=True)
    print(f"  ✓ {out_path}")
    return "ok"


def main():
    print("=" * 65)
    print(f"Galaxy FITS Downloader  —  {len(GALAXIES)} galaxies")
    print("=" * 65)

    counts  = {"ok": 0, "skip": 0, "manual": [], "fail": []}

    for name, label, subclass, difficulty in tqdm(GALAXIES, unit="galaxy"):
        print(f"\n[{label.upper()} / {subclass} / {difficulty}]  {name}")
        try:
            result = download_one(name, label, subclass, difficulty)
            if result == "ok":
                counts["ok"] += 1
            elif result == "skip":
                counts["skip"] += 1
            elif result == "manual":
                counts["manual"].append((name, label, subclass))
            else:
                counts["fail"].append(name)
        except Exception as e:
            print(f"  ERROR: {e}")
            counts["fail"].append(name)

    print("\n" + "=" * 65)
    print(f"Downloaded : {counts['ok']}")
    print(f"Skipped    : {counts['skip']}  (already on disk)")
    if counts["manual"]:
        print(f"\nNeeds manual download from NED ({len(counts['manual'])} galaxies):")
        print("  → Go to https://ned.ipac.caltech.edu")
        print("  → Search galaxy name → Images tab → download FITS")
        print(f"  → Save to data/raw/fits/<class>/<name>_<sub>_<diff>_r.fits\n")
        for n, l, s in counts["manual"]:
            print(f"     data/raw/fits/{l}/  ←  {n}  ({s})")
    if counts["fail"]:
        print(f"\nFailed: {counts['fail']}")
    print("\nNext: python src/fits_to_tiff.py")
    print("=" * 65)


if __name__ == "__main__":
    main()
