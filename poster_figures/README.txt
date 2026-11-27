RESEARCH SYMPOSIUM — POSTER FIGURE FILES

vector_svg/
  01_arterial_diameter_profiles.svg — Materials & Methods (true vector)
  05_ml_50pct_regional_rmse.svg — ML Results (true vector)
  06_reverse_flow_error_summary.svg — ML Limitations (true vector, summarized from manuscript metrics)
  07_ml_holdout_rmse_summary.svg — ML Results (true vector, summarized from manuscript metrics)

print_png_600dpi/
  Matching 600 DPI high-resolution raster exports for the four regenerated graphs above.

original_png/
  All seven supplied original images, preserved without alteration.
  02_velocity_slices_absolute.png — Results: CFD
  03_velocity_slices_normalized.png — Results: CFD, optional
  04_four_case_wss_3d_shared_scale.png — Results: WSS
  06_ml_reverse_flow_diagnostic(1).png — Limitations: includes original spatial scatter
  07_hemodyn_ml_poster_panel.png — ML Results: original composite panel

IMPORTANT
The SVG files are recreated using the recorded analytical geometry and summary numerical
metrics. They are actual vector plots, not raster PNGs embedded in SVG containers.

To improve CFD maps (02–04) and spatial ML maps (in 06–07), re-run the ORIGINAL
CFD/plot scripts with the original array/VTK field data at the target poster size.
These files were preserved, not artificially upscaled to imply recovered detail.
Some original PNG headings still say HemoDyn AI; regenerated charts have neutral titles.

Scientific note: 70% CFD case is preliminary (NS step 600), with no demonstrated
downstream steady-state convergence. The ML model predicts axial velocity only,
not WSS or pressure.
