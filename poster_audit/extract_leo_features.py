from pathlib import Path
import csv
import numpy as np

root = Path.cwd()
source = root / "results/data/hemodyn_training_data.npz"
output = root / "poster_audit/leo_feature_matrix_rows.csv"
summary = root / "poster_audit/leo_dataset_summary.txt"

with np.load(source, allow_pickle=False) as data:
    if "X" not in data.files:
        raise SystemExit(
            "Expected feature matrix X not found. "
            f"Available keys: {data.files}"
        )
    X = np.asarray(data["X"], dtype=float)

if X.ndim != 2 or X.shape[1] != 7:
    raise SystemExit(f"Unexpected feature shape: {X.shape}")

labels = [
    ("Healthy — training", 0.0),
    ("30% stenosis — training", 0.30),
    ("50% stenosis — held out", 0.50),
]

headers = [
    "geometry",
    "x_mm", "y_mm", "z_mm",
    "stenosis_fraction",
    "R_z_mm", "r_over_R",
    "u_physics_mm_s",
]

rows = []
notes = [f"Feature matrix shape: {X.shape}"]

severity = X[:, 3]
valid = np.isfinite(X).all(axis=1)

for label, fraction in labels:
    mask = valid & np.isclose(
        severity, fraction, atol=0.001
    )

    if not np.any(mask):
        mask = valid & np.isclose(
            severity, fraction * 100, atol=0.001
        )

    indices = np.flatnonzero(mask)

    if len(indices) == 0:
        notes.append(f"{label}: NOT FOUND")
        continue

    notes.append(f"{label}: {len(indices)} points")

    # Select an actual observation near the throat,
    # with intermediate normalized radial position.
    candidates = X[indices]
    score = (
        abs(candidates[:, 2] - 60.0) / 5.0
        + abs(candidates[:, 5] - 0.5)
    )

    index = indices[np.argmin(score)]
    values = X[index]

    rows.append(
        [label] + [f"{v:.6f}" for v in values]
    )

with output.open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(headers)
    writer.writerows(rows)

summary.write_text("\n".join(notes) + "\n")

print("\nACTUAL FEATURE MATRIX ROWS")
print(output.read_text())
print("DATASET SUMMARY")
print(summary.read_text())
print("Saved to:", output)
