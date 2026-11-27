"""
Jena Carotid Flow Database (Zenodo 10.5281/zenodo.10695923) Extractor
====================================================================

Unpacks `carotid_flow_database.zip` into `extension_paper_2/data/jena_flow/`
and extracts true systolic and diastolic CFD ground-truth metrics (peak
velocity, transstenotic pressure drop, and peak surface WSS) for each case.

Run with:
  /Users/romano/miniforge3/envs/hemodyn-ai/bin/python extension_paper_2/scripts/extract_jena_flow.py
"""

import csv
from pathlib import Path
import zipfile
import numpy as np
import pyvista as pv


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
FLOW_ZIP = DATA_DIR / "carotid_flow_database.zip"
FLOW_DIR = DATA_DIR / "jena_flow"
OUT_CSV = DATA_DIR / "jena_flow_ground_truth.csv"


def _find_array(mesh: pv.DataSet, candidates: tuple[str, ...]) -> str | None:
    for name in list(mesh.point_data.keys()) + list(mesh.cell_data.keys()):
        low = name.lower()
        if any(c in low for c in candidates):
            return name
    return None


def main() -> None:
    if not FLOW_ZIP.exists():
        raise FileNotFoundError(f"Missing {FLOW_ZIP}. Wait for Zenodo download to finish.")

    FLOW_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(FLOW_ZIP, "r") as zf:
        zf.extractall(FLOW_DIR)

    vtu_files = sorted(FLOW_DIR.rglob("*.vt*"))
    print(f"Extracted {len(vtu_files)} VTK flow/surface files into {FLOW_DIR}")

    rows = []
    for fpath in vtu_files:
        try:
            mesh = pv.read(str(fpath))
        except Exception as exc:
            print(f"Skipping {fpath.name}: {exc}")
            continue

        vel_name = _find_array(mesh, ("velocity", "vel", "u"))
        pres_name = _find_array(mesh, ("pressure", "pres", "p"))
        wss_name = _find_array(mesh, ("wss", "shear"))

        vel_max = float("nan")
        if vel_name and vel_name in mesh.point_data:
            v = np.asarray(mesh.point_data[vel_name])
            vel_max = float(np.linalg.norm(v, axis=-1).max()) if v.ndim == 2 else float(np.max(np.abs(v)))

        dp_pa = float("nan")
        if pres_name and pres_name in mesh.point_data:
            p = np.asarray(mesh.point_data[pres_name])
            dp_pa = float(np.max(p) - np.min(p))

        wss_max = float("nan")
        if wss_name and wss_name in mesh.point_data:
            w = np.asarray(mesh.point_data[wss_name])
            wss_max = float(np.linalg.norm(w, axis=-1).max()) if w.ndim == 2 else float(np.max(np.abs(w)))

        rows.append(
            {
                "filename": fpath.name,
                "n_points": mesh.n_points,
                "vel_max": round(vel_max, 4) if np.isfinite(vel_max) else "",
                "dp_pa": round(dp_pa, 4) if np.isfinite(dp_pa) else "",
                "wss_max": round(wss_max, 4) if np.isfinite(wss_max) else "",
            }
        )

    if rows:
        with open(OUT_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved {len(rows)} CFD flow summaries -> {OUT_CSV}")


if __name__ == "__main__":
    main()
