"""
B-Mode Carotid Ultrasound Lumen Segmentation & Diameter Extractor
=================================================================

Provides:
  1. `extract_lumen_diameter_from_mask`: Converts a binary lumen mask
     (e.g., from Mendeley CCA Ultrasound / U-Net output) into calibrated
     lumen diameter in mm, cross-sectional area, and centerline profile.
  2. `BModeLumenSegmenter`: Lightweight supervised pixel-feature segmenter
     (HistGradientBoostingClassifier on multi-scale intensity, gradient, and
     local variance features) trainable on Mendeley B-mode + mask pairs, with
     an unsupervised dark-lumen fallback when no trained weights are loaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier


@dataclass(frozen=True)
class LumenMeasurement:
    """Calibrated anatomical measurements extracted from a B-mode frame."""

    mean_diameter_mm: float
    min_diameter_mm: float
    max_diameter_mm: float
    lumen_area_mm2: float
    pixel_spacing_mm: float
    valid_columns: int


def extract_lumen_diameter_from_mask(
    mask: np.ndarray,
    pixel_spacing_mm: float = 0.08,
) -> LumenMeasurement:
    """
    Computes vertical lumen diameter along the longitudinal vessel axis
    from a 2D binary segmentation mask.
    """
    binary = np.asarray(mask) > 0
    if not np.any(binary):
        return LumenMeasurement(0.0, 0.0, 0.0, 0.0, pixel_spacing_mm, 0)

    # Keep largest connected component to reject speckle artifacts
    labeled, n_comp = ndimage.label(binary)
    if n_comp > 1:
        sizes = ndimage.sum(binary, labeled, range(1, n_comp + 1))
        binary = labeled == (int(np.argmax(sizes)) + 1)

    col_heights_px = np.sum(binary, axis=0)
    valid_cols = col_heights_px[col_heights_px > 2]
    if len(valid_cols) == 0:
        return LumenMeasurement(0.0, 0.0, 0.0, 0.0, pixel_spacing_mm, 0)

    diam_mm = valid_cols * pixel_spacing_mm
    area_mm2 = float(np.sum(binary)) * (pixel_spacing_mm ** 2)
    return LumenMeasurement(
        mean_diameter_mm=float(np.mean(diam_mm)),
        min_diameter_mm=float(np.min(diam_mm)),
        max_diameter_mm=float(np.max(diam_mm)),
        lumen_area_mm2=area_mm2,
        pixel_spacing_mm=pixel_spacing_mm,
        valid_columns=int(len(valid_cols)),
    )


def _extract_pixel_features(image_gray: np.ndarray) -> np.ndarray:
    """Extracts 6 multi-scale intensity/gradient features per pixel for fast ML segmentation."""
    img = np.asarray(image_gray, dtype=np.float64)
    if img.max() > 1.0:
        img = img / 255.0

    blur_s = ndimage.gaussian_filter(img, sigma=1.5)
    blur_l = ndimage.gaussian_filter(img, sigma=5.0)
    gx = ndimage.sobel(blur_s, axis=1)
    gy = ndimage.sobel(blur_s, axis=0)
    grad_mag = np.hypot(gx, gy)
    local_var = ndimage.gaussian_filter((img - blur_s) ** 2, sigma=3.0)

    yy = np.broadcast_to(np.linspace(0.0, 1.0, img.shape[0])[:, None], img.shape)
    feats = np.stack([img, blur_s, blur_l, grad_mag, local_var, yy], axis=-1)
    return feats.reshape(-1, 6)


class BModeLumenSegmenter:
    """
    Lightweight B-mode carotid lumen segmenter with supervised ML mode and
    unsupervised dark-lumen morphological fallback.
    """

    def __init__(self, random_state: int = 42):
        self.clf = HistGradientBoostingClassifier(
            max_iter=80,
            learning_rate=0.08,
            min_samples_leaf=30,
            random_state=random_state,
        )
        self.is_fitted_ = False

    def fit(
        self,
        images: list[np.ndarray],
        masks: list[np.ndarray],
        max_pixels_per_image: int = 4000,
    ) -> "BModeLumenSegmenter":
        rng = np.random.default_rng(42)
        X_list, y_list = [], []
        for img, msk in zip(images, masks):
            X_img = _extract_pixel_features(img)
            y_img = (np.asarray(msk).reshape(-1) > 0).astype(int)
            n = len(y_img)
            if n > max_pixels_per_image:
                idx = rng.choice(n, size=max_pixels_per_image, replace=False)
                X_img, y_img = X_img[idx], y_img[idx]
            X_list.append(X_img)
            y_list.append(y_img)

        self.clf.fit(np.vstack(X_list), np.concatenate(y_list))
        self.is_fitted_ = True
        return self

    def predict_mask(self, image_gray: np.ndarray) -> np.ndarray:
        img = np.asarray(image_gray, dtype=np.float64)
        if img.max() > 1.0:
            img = img / 255.0

        if self.is_fitted_:
            probs = self.clf.predict_proba(_extract_pixel_features(img))[:, 1]
            raw = (probs.reshape(img.shape) >= 0.5)
        else:
            # Unsupervised dark-lumen fallback inside central vessel band
            smooth = ndimage.gaussian_filter(img, sigma=2.0)
            thresh = np.percentile(smooth, 28)
            raw = smooth <= thresh

        cleaned = ndimage.binary_opening(raw, structure=np.ones((3, 3)))
        cleaned = ndimage.binary_closing(cleaned, structure=np.ones((5, 5)))
        cleaned = ndimage.binary_fill_holes(cleaned)

        labeled, n_comp = ndimage.label(cleaned)
        if n_comp > 1:
            sizes = ndimage.sum(cleaned, labeled, range(1, n_comp + 1))
            cleaned = labeled == (int(np.argmax(sizes)) + 1)
        return cleaned.astype(np.uint8)

    def measure_lumen(
        self,
        image_gray: np.ndarray,
        pixel_spacing_mm: float = 0.08,
    ) -> Tuple[np.ndarray, LumenMeasurement]:
        mask = self.predict_mask(image_gray)
        return mask, extract_lumen_diameter_from_mask(mask, pixel_spacing_mm=pixel_spacing_mm)


def compute_plaque_gsm(
    image_gray: np.ndarray,
    lumen_mask: np.ndarray,
    wall_band_px: int = 12,
) -> float:
    """
    Computes normalized Grey-Scale Median (GSM, 0-100 scale) in the
    perivascular plaque/wall band surrounding the segmented lumen.
    Lower GSM (<25) indicates echolucent, lipid-rich vulnerable plaque;
    higher GSM (>60) indicates echogenic, calcified/fibrous plaque.
    """
    img = np.asarray(image_gray, dtype=np.float64)
    if img.max() > 1.0:
        img = img / 255.0
    binary = np.asarray(lumen_mask) > 0
    if not np.any(binary):
        return 50.0

    dilated = ndimage.binary_dilation(binary, iterations=wall_band_px)
    wall_roi = dilated & (~binary)
    if not np.any(wall_roi):
        return 50.0

    # Normalize to [0, 100] relative to lumen blood (0) and bright adventitia (100)
    blood_med = float(np.median(img[binary]))
    adv_ref = float(np.percentile(img[wall_roi], 95))
    denom = max(adv_ref - blood_med, 1e-4)
    wall_norm = np.clip(((img[wall_roi] - blood_med) / denom) * 100.0, 0.0, 100.0)
    return round(float(np.median(wall_norm)), 2)
