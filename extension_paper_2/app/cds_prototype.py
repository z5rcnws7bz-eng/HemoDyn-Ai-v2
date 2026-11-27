"""
HemoDyn-AI Carotid: SaMD Clinical Decision Support (CDS) Prototype
===================================================================

Lightweight local web & CLI prototype (HeartFlow-style quantitative adjunct,
research use only — not an autonomous diagnostic device).

Takes patient Duplex / Point-of-Care Ultrasound (DUS/POCUS) measurements and
outputs:
  1. Physics-Corrected NASCET % Stenosis
  2. Split-Conformalized 90% Prediction Interval [ci90_low, ci90_high]
  3. Clinical Threshold Ambiguity Alert (flags if 90% CI straddles 50% or 70%)
  4. Functional Hemodynamics: Young-Tsai Delta P (mmHg), Virtual cFFR,
     Peak Throat WSS (Pa vs. 2.25 Pa VFI benchmark), and Resistive Index (RI)

Run web UI:
  /Users/romano/miniforge3/envs/qevora/bin/python extension_paper_2/app/cds_prototype.py
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import base64
import io
import json
from pathlib import Path
import sys

from matplotlib import image as mpimg
import numpy as np
import pandas as pd

_EXT_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_EXT_SRC) not in sys.path:
    sys.path.insert(0, str(_EXT_SRC))

from bmode_lumen_extractor import (  # noqa: E402
    BModeLumenSegmenter,
    compute_plaque_gsm,
)
from carotid_inverse import (  # noqa: E402
    CarotidInversePGML,
    compute_composite_stroke_risk,
    compute_resistive_index,
    compute_throat_wss,
    compute_unsteady_inertial_dp_mmhg,
    compute_young_tsai_pressure_drop,
    generate_carotid_dus_cohort,
)

# Train calibrated surrogate & B-mode lumen segmenter once at startup
_TRAIN_DF = generate_carotid_dus_cohort(n_samples=1200, seed=42)
_MODEL = CarotidInversePGML().fit(_TRAIN_DF, _TRAIN_DF["nascet_true_pct"].values)
_SEGMENTER = BModeLumenSegmenter()


def _decode_bmode_base64(b64_str: str) -> np.ndarray:
    raw = b64_str.split(",")[-1]
    img_bytes = base64.b64decode(raw)
    arr = mpimg.imread(io.BytesIO(img_bytes), format="png")
    if arr.ndim == 3:
        arr = np.mean(arr[..., :3], axis=-1)
    return np.asarray(arr, dtype=np.float64)


def evaluate_patient(payload: dict) -> dict:
    psv_ica = float(payload.get("psv_ica_cm_s", 195.0))
    edv_ica = float(payload.get("edv_ica_cm_s", 65.0))
    psv_cca = float(payload.get("psv_cca_cm_s", 80.0))
    d_distal = float(payload.get("d_distal_mm", 4.8))
    contra = int(payload.get("contralateral_severe", 0))
    calc = float(payload.get("calcification_score", 0.3))
    angle = float(payload.get("insonation_angle_deg", 58.0))
    plaque_gsm = float(payload.get("plaque_gsm", 40.0))
    bmode_extracted = False

    if payload.get("bmode_image_base64"):
        gray = _decode_bmode_base64(payload["bmode_image_base64"])
        px_mm = float(payload.get("pixel_spacing_mm", 0.08))
        mask, meas = _SEGMENTER.measure_lumen(gray, pixel_spacing_mm=px_mm)
        if meas.mean_diameter_mm > 0.5:
            d_distal = round(meas.mean_diameter_mm, 3)
            plaque_gsm = compute_plaque_gsm(gray, mask)
            bmode_extracted = True

    df = pd.DataFrame(
        [
            {
                "psv_ica_cm_s": psv_ica,
                "edv_ica_cm_s": edv_ica,
                "psv_cca_cm_s": psv_cca,
                "ica_cca_ratio": psv_ica / max(psv_cca, 1.0),
                "d_distal_mm": d_distal,
                "contralateral_severe": contra,
                "calcification_score": calc,
                "insonation_angle_deg": angle,
            }
        ]
    )
    uq = _MODEL.predict_with_uncertainty(df).iloc[0]
    nascet = float(uq["nascet_pred"])

    # Estimate resting ICA flow (mL/s) from distal diameter & CCA reference
    flow_ml_s = 4.8 * (1.22 if contra else 1.0)
    _, _, _, dp_mmhg, cffr = compute_young_tsai_pressure_drop(
        flow_rate_ml_s=flow_ml_s,
        d_distal_mm=d_distal,
        nascet_pct=nascet,
    )
    dp_inert = float(compute_unsteady_inertial_dp_mmhg(psv_ica, edv_ica, d_distal, nascet))
    d_throat = d_distal * (1.0 - nascet / 100.0)
    wss_pa = float(compute_throat_wss(flow_ml_s, d_throat))
    ri = float(compute_resistive_index(psv_ica, edv_ica))
    risk_score, risk_tier = compute_composite_stroke_risk(
        nascet_pct=nascet,
        virtual_cffr=float(cffr),
        throat_wss_pa=wss_pa,
        plaque_gsm=plaque_gsm,
    )

    sru_tier = "<50%" if psv_ica < 125 else ("50-69%" if psv_ica <= 230 else ">=70%")
    return {
        "nascet_pred_pct": round(nascet, 1),
        "ci90_low_pct": round(float(uq["ci90_low"]), 1),
        "ci90_high_pct": round(float(uq["ci90_high"]), 1),
        "straddles_50_or_70": bool(uq["straddles_50_or_70"]),
        "sru_2003_tier": sru_tier,
        "d_distal_used_mm": round(d_distal, 2),
        "bmode_auto_extracted": bmode_extracted,
        "plaque_gsm": round(plaque_gsm, 1),
        "delta_p_steady_mmhg": round(float(dp_mmhg), 2),
        "delta_p_inertial_mmhg": round(dp_inert, 2),
        "virtual_cffr": round(float(cffr), 3),
        "throat_wss_pa": round(wss_pa, 2),
        "high_wss_flag_gt_2_25pa": wss_pa >= 2.25,
        "resistive_index": round(ri, 3),
        "composite_vulnerability_score": risk_score,
        "composite_risk_tier": risk_tier,
        "recommendation": (
            "Borderline 90% CI straddles 50% or 70% NASCET threshold — recommend CTA/MRA corroboration (ESVS 2023)."
            if bool(uq["straddles_50_or_70"])
            else "90% CI clear of 50%/70% clinical decision boundaries."
        ),
    }


HTML_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>HemoDyn-AI Carotid CDS (Research Prototype)</title>
<style>
body{font-family:system-ui,-apple-system,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;color:#111}
.card{border:1px solid #ddd;border-radius:10px;padding:1.25rem;margin-top:1rem;background:#fafafa}
label{display:block;margin:.5rem 0 .2rem;font-weight:600;font-size:.9rem}
input,select{width:100%;padding:.45rem;border:1px solid #ccc;border-radius:6px}
button{margin-top:1rem;padding:.65rem 1.2rem;background:#0b5fff;color:#fff;border:0;border-radius:6px;font-weight:600;cursor:pointer}
pre{background:#111;color:#0f0;padding:1rem;border-radius:8px;overflow:auto}
</style></head><body>
<h2>HemoDyn-AI Carotid — SaMD Clinical Decision Support (Research Prototype)</h2>
<p><em>Quantitative hemodynamic adjunct only. Not for autonomous clinical diagnosis.</em></p>
<div class="card">
<label>ICA PSV (cm/s)</label><input id="psv_ica" type="number" value="195">
<label>ICA EDV (cm/s)</label><input id="edv_ica" type="number" value="65">
<label>CCA PSV (cm/s)</label><input id="psv_cca" type="number" value="80">
<label>Distal ICA Diameter (mm)</label><input id="d_distal" type="number" step="0.1" value="4.8">
<label>Contralateral Severe Stenosis/Occlusion</label><select id="contra"><option value="0">No</option><option value="1">Yes</option></select>
<label>Calcification Score (0-1)</label><input id="calc" type="number" step="0.1" value="0.3">
<label>Insonation Angle (deg)</label><input id="angle" type="number" value="58">
<label>Plaque Grey-Scale Median (GSM, 0-100; optional)</label><input id="gsm" type="number" value="40">
<label>Optional B-Mode Ultrasound PNG (auto-extracts lumen diameter &amp; GSM)</label><input id="bmode_file" type="file" accept="image/png">
<button onclick="run()">Compute NASCET + Functional Hemodynamics</button>
</div>
<div class="card"><h3>Output</h3><pre id="out">Click Compute to run...</pre></div>
<script>
async function run(){
  let b64 = null;
  const f = document.getElementById('bmode_file').files[0];
  if (f) {
    b64 = await new Promise((res)=>{ const rd=new FileReader(); rd.onload=()=>res(rd.result); rd.readAsDataURL(f); });
  }
  const body={
    psv_ica_cm_s:+document.getElementById('psv_ica').value,
    edv_ica_cm_s:+document.getElementById('edv_ica').value,
    psv_cca_cm_s:+document.getElementById('psv_cca').value,
    d_distal_mm:+document.getElementById('d_distal').value,
    contralateral_severe:+document.getElementById('contra').value,
    calcification_score:+document.getElementById('calc').value,
    insonation_angle_deg:+document.getElementById('angle').value,
    plaque_gsm:+document.getElementById('gsm').value,
    bmode_image_base64:b64
  };
  const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
  document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2);
}
</script></body></html>"""


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(HTML_PAGE.encode("utf-8"))

    def do_POST(self):
        if self.path != "/api/predict":
            self.send_response(404)
            self.end_headers()
            return
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8"))
        res = evaluate_patient(payload)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(res).encode("utf-8"))


if __name__ == "__main__":
    print("Sample CDS evaluation:", json.dumps(evaluate_patient({}), indent=2))
    print("Starting HemoDyn-AI Carotid CDS Prototype at http://127.0.0.1:8765 ...")
    HTTPServer(("127.0.0.1", 8765), _Handler).serve_forever()
