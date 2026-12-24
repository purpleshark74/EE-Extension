"""Simulate camera exposure changes in a physically meaningful way.

Photos are stored in sRGB, which is gamma-encoded: pixel values are not
proportional to the amount of light. To simulate "half the light" correctly we:
  1. convert sRGB -> linear light,
  2. multiply by 2**ev (one stop = double or half the light),
  3. clip at 1.0 (a camera sensor saturates and highlights blow out),
  4. convert back to sRGB and round to 8 bits (dark detail is lost to quantisation).

Steps 3 and 4 are what destroy facial detail at the extremes, which is the effect
the essay attributed to "no variation between neighbouring pixels".
"""
import numpy as np


def _build_lut(ev: float) -> np.ndarray:
    c = np.arange(256, dtype=np.float64) / 255.0
    linear = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    linear = np.clip(linear * (2.0 ** ev), 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, linear * 12.92,
                    1.055 * np.power(linear, 1 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0, 255).astype(np.uint8)


_LUT_CACHE: dict = {}


def apply_exposure(img: np.ndarray, ev: float) -> np.ndarray:
    """Return a copy of an 8-bit image (any channel order) shifted by `ev` stops."""
    if img.dtype != np.uint8:
        raise TypeError("apply_exposure expects a uint8 image")
    if ev not in _LUT_CACHE:
        _LUT_CACHE[ev] = _build_lut(ev)
    return _LUT_CACHE[ev][img]


def fraction_clipped(img: np.ndarray) -> float:
    """Share of pixels that are pure black or pure white: a simple measure of lost detail."""
    return float(np.mean((img == 0) | (img == 255)))
