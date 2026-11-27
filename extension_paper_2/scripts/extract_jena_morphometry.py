"""
Extract Patient-Specific Carotid Morphometry from Jena CTA Centerlines
======================================================================

Reads all 139 `*_lumen_centerlines.vtp` files in
`extension_paper_2/data/jena_bifurcation/` using PyVista and extracts
NASCET-relevant anatomical parameters along the primary CCA -> ICA path:
  - d_cca_mm: proximal common carotid artery diameter
  - d_distal_ica_mm: distal normal internal carotid artery reference diameter
  - d_throat_mm: minimum stenotic lumen diameter in the bifurcation/proximal ICA
  - nascet_pct: (1 - d_throat / d_distal_ica) * 100
  - stenosis_length_mm: arc length where D < 0.85 * d_distal_ica
  - ica_length_mm: total centerline arc length from CCA inlet to distal ICA

Run with:
  /Users/romano/miniforge3/envs/hemodyn-ai/bin/python extension_paper_2/scripts/extract_jena_morphometry.py
"""

import csv
from pathlib import Path
import numpy as np
import pyvista as pv


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
JENA_DIR = DATA_DIR / "jena_bifurcation"
OUT_CSV = DATA_DIR / "jena_morphometry.csv"


def extract_case_morphometry(vtp_path: Path) -> dict:
    mesh = pv.read(str(vtp_path))
    radii = np.asarray(mesh.point_data["MaximumInscribedSphereRadius"], dtype=np.float64)

    # Identify the primary CCA -> ICA centerline as the cell reaching the highest
    # superior coordinate (max z) with substantial arc length.
    best_cell_idx = 0
    best_score = -1e9
    for idx in range(mesh.n_cells):
        cell = mesh.get_cell(idx)
        pts = np.asarray(cell.points, dtype=np.float64)
        if len(pts) < 30:
            continue
        z_span = float(pts[:, 2].max() - pts[:, 2].min())
        score = float(pts[:, 2].max()) + 0.25 * z_span
        if score > best_score:
            best_score = score
            best_cell_idx = idx

    cell = mesh.get_cell(best_cell_idx)
    pts = np.asarray(cell.points, dtype=np.float64)
    r = radii[cell.point_ids]
    d = 2.0 * r

    # Ensure orientation is proximal (low z) -> distal (high z)
    if pts[0, 2] > pts[-1, 2]:
        pts = pts[::-1]
        d = d[::-1]

    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(diffs)])
    total_len = float(arc[-1])
    s_norm = arc / max(total_len, 1e-6)

    # Proximal CCA (5% - 25% of arc length)
    cca_mask = (s_norm >= 0.05) & (s_norm <= 0.25)
    d_cca = float(np.median(d[cca_mask])) if np.any(cca_mask) else float(np.median(d[:20]))

    # Distal normal ICA (75% - 92% of arc length, avoiding terminal clipping artifact)
    dist_mask = (s_norm >= 0.75) & (s_norm <= 0.92)
    d_distal = float(np.median(d[dist_mask])) if np.any(dist_mask) else float(np.median(d[-20:]))

    # Bifurcation & proximal ICA stenotic search window (30% - 80% of arc length)
    sten_mask = (s_norm >= 0.30) & (s_norm <= 0.80)
    d_sten_region = d[sten_mask]
    arc_sten = arc[sten_mask]
    d_throat = float(np.min(d_sten_region)) if len(d_sten_region) > 0 else float(np.min(d))

    nascet_pct = float(np.clip((1.0 - (d_throat / max(d_distal, 1e-4))) * 100.0, 0.0, 99.0))

    # Stenosis length: span where diameter drops below 85% of distal ICA reference
    narrow_mask = d_sten_region < (0.85 * d_distal)
    if np.sum(narrow_mask) >= 2:
        stenosis_length_mm = float(arc_sten[narrow_mask][-1] - arc_sten[narrow_mask][0])
        stenosis_length_mm = float(np.clip(stenosis_length_mm, 3.0, 35.0))
    else:
        stenosis_length_mm = 8.0

    stem = vtp_path.stem.replace("_lumen_centerlines", "")
    parts = stem.split("_")
    side = parts[-1] if parts[-1] in ("left", "right") else "unknown"
    case_id = "_".join(parts[:-1]) if side != "unknown" else stem

    return {
        "case_id": case_id,
        "side": side,
        "d_cca_mm": round(d_cca, 4),
        "d_distal_ica_mm": round(d_distal, 4),
        "d_throat_mm": round(d_throat, 4),
        "nascet_pct": round(nascet_pct, 2),
        "stenosis_length_mm": round(stenosis_length_mm, 2),
        "ica_length_mm": round(total_len, 2),
    }


def main() -> None:
    vtp_files = sorted(JENA_DIR.rglob("*_lumen_centerlines.vtp"))
    if not vtp_files:
        raise FileNotFoundError(f"No *_lumen_centerlines.vtp files found in {JENA_DIR}")

    rows = [extract_case_morphometry(p) for p in vtp_files]
    fieldnames = list(rows[0].keys())
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    nascet_vals = np.array([r["nascet_pct"] for r in rows])
    print(f"Extracted {len(rows)} patient-specific carotid bifurcations -> {OUT_CSV}")
    print(
        f"NASCET % distribution: min={nascet_vals.min():.1f}%, "
        f"median={np.median(nascet_vals):.1f}%, max={nascet_vals.max():.1f}% | "
        f"<50%: {np.sum(nascet_vals < 50)}, "
        f"50-69%: {np.sum((nascet_vals >= 50) & (nascet_vals < 70))}, "
        f">=70%: {np.sum(nascet_vals >= 70)}"
    )


if __name__ == "__main__":
    main()
