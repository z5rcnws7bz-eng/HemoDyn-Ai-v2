# Figure Provenance & Reproducibility Record

**Project:** HemoDyn-AI (`HemoDyn-Ai-v2`)  
**Author:** Jace E. Roman (Temple University College of Public Health)  
**Environment:** Python (`hemodyn-ai`), `matplotlib==3.11.2`, `pyvista==0.49.1`, `vtk==9.7.1`, `numpy==2.4.6`, `scipy==1.17.1`, `pillow==12.3.0`  
**External Generative / Licensed Artwork Used:** None (0 BioRender assets, 0 AI image generators).

---

## Figure 1 — Physics-Guided Residual Learning (`figure_01.*`)

- **Script:** [`scripts/figure_01_workflow.py`](scripts/figure_01_workflow.py)
- **Type:** Methodological architectural diagram (native Matplotlib vector primitives; `svg.fonttype='none'`, `pdf.fonttype=42`).
- **Source Verification:** All workflow claims, equations, hyperparameters, and metrics were verified directly against:
  - [`src/hemodyn/physics.py`](../src/hemodyn/physics.py) (`calculate_poiseuille_velocity`, $Q = 1244.07\text{ mm}^3/\text{s}$)
  - [`src/hemodyn/surrogate.py`](../src/hemodyn/surrogate.py) (`PhysicsGuidedSurrogate`: $\Delta u = u_{\text{CFD}} - u_P$)
  - `HemoDyn-Ai/scripts/test_hemodyn_geometry_holdout.py` (`HistGradientBoostingRegressor`, `max_iter=160`, `learning_rate=0.07`, `max_leaf_nodes=31`, `min_samples_leaf=40`, `l2_regularization=1.0`; train = Healthy + 30%, held-out test = 50% with `43,804` nodes)
  - [`poster_figures_clean/export_poster_figures.py`](../poster_figures_clean/export_poster_figures.py) (Physics baseline RMSE `23.30 mm/s`, Geometry-only ML `29.21 mm/s`, Physics-guided ML `17.31 mm/s`, `-25.7%` RMSE reduction; `0/218` reverse-flow nodes captured).
- **Exports:** `figure_01.svg`, `figure_01.pdf`, `figure_01.png` (`600 DPI`), `figure_01.tiff` (`600 DPI`, LZW).

---

## Figure 4 — CFD-Derived Wall Shear Stress (`figure_04.*`)

- **Script:** [`scripts/figure_04_wss.py`](scripts/figure_04_wss.py)
- **Type:** 3D numerical simulation surface rendering (`PyVista` / `VTK`), `2 x 2` subplot grid, white background, consistent parallel-projection orthographic camera (`position=(5.0, 60.0, 63.5)`, `focal=(0.0, 0.0, 63.5)`, `up=(1.0, 0.0, 0.0)`, `parallel_scale=11.4`, physiological left-to-right flow orientation `z = 45 -> 75 mm`).
- **Original Simulation Source Files (`HemoDyn-Ai/HemoDyn_CFD/MultiPhysics/`):**
  - **Panel A (`Healthy — NS 500`):** `hemodyn_healthy_steady_fine/1-procs/hemodyn_healthy_fine_500.vtu` (`44,097` points) + `artery_00_mesh_fine-mesh-complete/mesh-surfaces/wall.vtp` (`2,689` cropped wall vertices) → Peak wall WSS = **`0.6789 Pa`** (`min = 0.61278 Pa` in $z \in [45, 75]\text{ mm}$, `0` vertices `< 0.05 Pa`).
  - **Panel B (`30% stenosis — NS 500`):** `hemodyn_stenosis_30_fine/1-procs/hemodyn_stenosis_30_fine_500.vtu` (`44,839` points) + `artery_30pct_mesh_remeshed_test-mesh-complete/mesh-surfaces/wall.vtp` (`3,041` cropped wall vertices) → Peak wall WSS = **`2.2468 Pa`** (`min = 0.34480 Pa` in $z \in [45, 75]\text{ mm}$, `0` vertices `< 0.05 Pa`).
  - **Panel C (`50% stenosis — NS 500`):** `hemodyn_stenosis_50_fine/1-procs/hemodyn_stenosis_30_fine_500.vtu` (`43,804` points) + `artery_50pct_mesh_retry_045_capfixed-mesh-complete/mesh-surfaces/wall.vtp` (`2,835` cropped wall vertices) → Peak wall WSS = **`5.7348 Pa`** (`min = 0.00283 Pa` in $z \in [45, 75]\text{ mm}$, `130` vertices `< 0.05 Pa`).
  - **Panel D (`70% stenosis — NS 600, preliminary, downstream unsteady`):** `hemodyn_stenosis_70_fine/restart_from_500_to_600/1-procs/hemodyn_70_stage90_600.vtu` (`230,056` points) + `artery_70pct_mesh_fine-mesh-complete/mesh-surfaces/wall.vtp` (`7,702` cropped wall vertices, verified via `hemodyn_70_stage600.xml`) → Peak wall WSS = **`27.6782 Pa`** (`min = 0.01457 Pa` in $z \in [45, 75]\text{ mm}$, `8` vertices `< 0.05 Pa`).
- **Processing & Logarithmic Display Normalization:**
  1. Vertex-to-volume `WSS` vector field matched via `scipy.spatial.cKDTree` with maximum coordinate discrepancy **`0.00e+00 mm`** across all four geometries; Euclidean magnitude $\|\mathbf{WSS}\|_2$ computed in **Pascals (`Pa`)**.
  2. Planar axial clipping applied strictly to $z \in [45, 75]\text{ mm}$ around the $z = 60\text{ mm}$ throat center.
  3. **Logarithmic Scale Handling:** For shared logarithmic color mapping across **`0.05–30.0 Pa`** (`turbo` colormap), a display-only floor clamp (`np.clip(WSS_Pa, 0.05, 30.0)`) was applied to `WSS_display_Pa` (`130` post-stenotic separation nodes in `50%`, `8` nodes in `70%`). The underlying `WSS_Pa` values and reported peak metrics are completely unaltered.
  4. **Preserved Limitations:** Panel D (`70% stenosis`) is explicitly labeled **`NS 600 (preliminary, downstream unsteady)`** because downstream steady-state convergence was not demonstrated despite extending the solver from 500 to 600 steps.
- **Exports:** `figure_04.png` (`2800 x 1450` px, `600 DPI` metadata), `figure_04.tiff` (LZW, `600 DPI` metadata).

---

## AI-Assisted Code Disclosure (For Author Review)

The figure-generation scripts (`figure_01_workflow.py` and `figure_04_wss.py`) were refactored with AI coding assistance (`Antigravity`) directly from the author's original `HemoDyn-Ai` visualization scripts and solver outputs. All equations, numerical values, and mesh surfaces derive exclusively from the author's original `svMultiPhysics` simulations and Python codebase and should be reviewed by the author prior to TUScholarShare or journal submission.
