"""
Publication Figure 4: CFD-Derived Wall Shear Stress (2x2 Shared Log Scale)
==========================================================================

Independently re-renders Poster Figure 4 directly from the original
SimVascular / svMultiPhysics simulation outputs in:
  /Users/romano/Documents/HemoDyn-Ai/HemoDyn_CFD/MultiPhysics/

Panel layout (consistent parallel-projection camera, white background,
shared logarithmic WSS magnitude scale 0.05-30.0 Pa):
  Panel A: Healthy — NS 500
  Panel B: 30% stenosis — NS 500
  Panel C: 50% stenosis — NS 500
  Panel D: 70% stenosis — NS 600 (preliminary, downstream unsteady)

Exports:
  - publication_figures/exports/figure_04.png  (high-res, 600 DPI metadata)
  - publication_figures/exports/figure_04.tiff (LZW compression, 600 DPI metadata)
"""

from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import pyvista as pv
from scipy.spatial import cKDTree


HERE = Path(__file__).resolve().parent
EXPORTS = HERE.parent / "exports"
EXPORTS.mkdir(parents=True, exist_ok=True)

DEFAULT_CFD_ROOT = Path("/Users/romano/Documents/HemoDyn-Ai/HemoDyn_CFD/MultiPhysics")

WSS_LOG_MIN = 0.05
WSS_LOG_MAX = 30.0


def resolve_case_paths(cfd_root: Path, case_key: str) -> tuple[Path, Path, int]:
    if case_key == "Healthy":
        job = cfd_root / "hemodyn_healthy_steady_fine"
        wall = job / "artery_00_mesh_fine-mesh-complete/mesh-surfaces/wall.vtp"
        step = 500
    elif case_key == "30%":
        job = cfd_root / "hemodyn_stenosis_30_fine"
        wall = job / "artery_30pct_mesh_remeshed_test-mesh-complete/mesh-surfaces/wall.vtp"
        step = 500
    elif case_key == "50%":
        job = cfd_root / "hemodyn_stenosis_50_fine"
        wall = job / "artery_50pct_mesh_retry_045_capfixed-mesh-complete/mesh-surfaces/wall.vtp"
        step = 500
    elif case_key == "70%":
        job = cfd_root / "hemodyn_stenosis_70_fine/restart_from_500_to_600"
        xml_path = job / "hemodyn_70_stage600.xml"
        if not xml_path.is_file():
            raise FileNotFoundError(f"Missing 70% solver XML: {xml_path}")
        root = ET.parse(xml_path).getroot()
        faces = [f for f in root.findall(".//Add_mesh/Add_face") if f.get("name") == "wall"]
        if len(faces) != 1:
            raise RuntimeError(f"Expected 1 wall face in {xml_path}, found {len(faces)}")
        wall = job / faces[0].findtext("Face_file_path").strip()
        step = 600
    else:
        raise ValueError(f"Unknown case: {case_key}")

    vtu_matches = sorted((job / "1-procs").glob(f"*_{step}.vtu"))
    if len(vtu_matches) != 1:
        raise FileNotFoundError(f"{case_key}: expected 1 step-{step} VTU in {job/'1-procs'}, found {vtu_matches}")
    if not wall.is_file():
        raise FileNotFoundError(f"{case_key}: missing wall surface {wall}")
    return vtu_matches[0], wall, step


def load_cropped_wall_wss(cfd_root: Path, case_key: str) -> tuple[pv.PolyData, int, dict]:
    vtu_path, wall_path, step = resolve_case_paths(cfd_root, case_key)
    volume = pv.read(vtu_path)
    wall = pv.read(wall_path).triangulate()

    if "WSS" not in volume.point_data:
        raise RuntimeError(f"{case_key}: 'WSS' array missing in {vtu_path}")

    distances, ids = cKDTree(volume.points).query(wall.points)
    max_dist = float(np.max(distances))
    if max_dist >= 0.001:
        raise RuntimeError(f"{case_key}: wall/VTU coordinate mismatch ({max_dist:.6f} mm)")

    raw = np.asarray(volume.point_data["WSS"])[ids]
    wss_pa = np.linalg.norm(raw, axis=1) if raw.ndim == 2 else np.abs(raw)
    if not np.isfinite(wss_pa).all():
        raise RuntimeError(f"{case_key}: non-finite WSS values detected")

    wall.point_data["WSS_Pa"] = wss_pa

    # Planar axial crop to z in [45, 75] mm around stenosis centered at z=60 mm
    clipped = wall.clip(normal="z", origin=(0.0, 0.0, 45.0), invert=False)
    clipped = clipped.clip(normal="z", origin=(0.0, 0.0, 75.0), invert=True)
    clipped = clipped.extract_surface(algorithm="dataset_surface").triangulate()

    w_crop = np.asarray(clipped.point_data["WSS_Pa"])
    n_below_floor = int(np.sum(w_crop < WSS_LOG_MIN))
    n_above_ceil = int(np.sum(w_crop > WSS_LOG_MAX))

    # Display-only logarithmic clamping; underlying WSS_Pa remains unmodified
    clipped.point_data["WSS_display_Pa"] = np.clip(w_crop, WSS_LOG_MIN, WSS_LOG_MAX)

    stats = {
        "case": case_key,
        "step": step,
        "vtu_path": str(vtu_path),
        "wall_path": str(wall_path),
        "vtu_points": int(volume.n_points),
        "wall_points_cropped": int(clipped.n_points),
        "max_vertex_match_mm": max_dist,
        "wss_full_wall_max_pa": float(wss_pa.max()),
        "wss_crop_min_pa": float(w_crop.min()),
        "wss_crop_max_pa": float(w_crop.max()),
        "n_clipped_below_0_05": n_below_floor,
        "n_clipped_above_30_0": n_above_ceil,
    }
    return clipped, step, stats


def configure_camera(pl: pv.Plotter, parallel_scale: float = 11.4) -> None:
    # Viewing from +y with up=(1,0,0) maps +z to the right: physiological Flow L -> R
    pl.camera_position = [(5.0, 60.0, 63.5), (0.0, 0.0, 63.5), (1.0, 0.0, 0.0)]
    pl.camera.parallel_projection = True
    pl.camera.parallel_scale = parallel_scale


def render_figure_04(cfd_root: Path) -> list[dict]:
    pv.set_plot_theme("document")
    panels = [
        ("Healthy", "A   Healthy — NS 500"),
        ("30%", "B   30% stenosis — NS 500"),
        ("50%", "C   50% stenosis — NS 500"),
        ("70%", "D   70% stenosis — NS 600 (preliminary, downstream unsteady)"),
    ]

    all_stats = []
    pl = pv.Plotter(shape=(2, 2), off_screen=True, window_size=(2900, 1500), border=False)

    for idx, (key, label) in enumerate(panels):
        surface, _, stats = load_cropped_wall_wss(cfd_root, key)
        all_stats.append(stats)

        pl.subplot(idx // 2, idx % 2)
        pl.set_background("white")
        pl.add_mesh(
            surface,
            scalars="WSS_display_Pa",
            cmap="turbo",
            clim=(WSS_LOG_MIN, WSS_LOG_MAX),
            log_scale=True,
            smooth_shading=True,
            specular=0.10,
            show_scalar_bar=(idx == 3),
            scalar_bar_args={
                "title": "Wall shear stress (Pa)\nShared log scale",
                "vertical": True,
                "position_x": 0.87,
                "position_y": 0.16,
                "height": 0.64,
                "width": 0.050,
                "title_font_size": 15,
                "label_font_size": 13,
                "color": "black",
                "fmt": "%.2g",
            },
        )
        pl.add_text(label, position="upper_left", font_size=14, color="black")
        peak_note = f"Peak WSS: {stats['wss_crop_max_pa']:.2f} Pa   |   Flow -> (z = 45 to 75 mm)"
        pl.add_text(peak_note, position=(0.015, 0.12), viewport=True, font_size=11, color="#4b5563")
        configure_camera(pl, parallel_scale=11.4)

    png_path = EXPORTS / "figure_04.png"
    pl.show(screenshot=str(png_path))
    pl.close()

    # Stamp 600 DPI metadata and save LZW-compressed archival TIFF
    tiff_path = EXPORTS / "figure_04.tiff"
    with Image.open(png_path) as im:
        im.save(png_path, dpi=(600, 600))
        im.save(tiff_path, compression="tiff_lzw", dpi=(600, 600))

    return all_stats


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfd-root", type=Path, default=DEFAULT_CFD_ROOT)
    args = parser.parse_args()

    if not args.cfd_root.is_dir():
        raise FileNotFoundError(
            f"Original SimVascular MultiPhysics directory not found: {args.cfd_root}"
        )

    stats = render_figure_04(args.cfd_root)
    for s in stats:
        print(
            f"{s['case']:8s} | NS {s['step']} | crop pts={s['wall_points_cropped']:4d} | "
            f"WSS=[{s['wss_crop_min_pa']:.5f}, {s['wss_crop_max_pa']:.4f}] Pa | "
            f"below 0.05={s['n_clipped_below_0_05']}"
        )
    print("Exported Figure 4 PNG + TIFF to:", EXPORTS)


if __name__ == "__main__":
    main()
