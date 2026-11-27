"""
Jena Carotid Bifurcation Database (Zenodo 10.5281/zenodo.10695923) Extractor
===========================================================================

Unpacks `carotid_bifurcation_database.zip` into `extension_paper_2/data/jena/`
and inventories all patient-specific CTA lumen/plaque geometries & centerline
files so they can be paired with `carotid_inverse.py`.
"""

from pathlib import Path
import zipfile
import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ZIP_PATH = DATA_DIR / "carotid_bifurcation_database.zip"
EXTRACT_DIR = DATA_DIR / "jena_bifurcation"


def main() -> None:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Missing {ZIP_PATH}. Wait for Zenodo download to complete.")

    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)

    all_files = sorted(p for p in EXTRACT_DIR.rglob("*") if p.is_file())
    ext_counts = pd.Series([p.suffix.lower() for p in all_files]).value_counts()
    print(f"Extracted {len(all_files)} files to {EXTRACT_DIR}")
    print("File extensions:\n", ext_counts.to_string())

    inventory = pd.DataFrame(
        {
            "relative_path": [str(p.relative_to(EXTRACT_DIR)) for p in all_files],
            "extension": [p.suffix.lower() for p in all_files],
            "size_bytes": [p.stat().st_size for p in all_files],
        }
    )
    inv_path = DATA_DIR / "jena_inventory.csv"
    inventory.to_csv(inv_path, index=False)
    print(f"Saved inventory to {inv_path}")


if __name__ == "__main__":
    main()
