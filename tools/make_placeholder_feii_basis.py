"""Write the PLACEHOLDER Fe II basis file ``feii_desi_nmf.npz``.

The real DESI NMF Fe II basis will replace this file. Until then the file holds
a 3-component stand-in built from the built-in jaxqsofit composite, so the
``FeIITemplate(name="desi_nmf")`` code path can be exercised:

1. the composite blueward of FEII_UV_OPTICAL_SPLIT_A (the UV piece),
2. the composite redward of FEII_UV_OPTICAL_SPLIT_A (the optical piece),
3. a smooth component, the full composite broadened by a Gaussian with a FWHM
   of 10000 km/s and scaled to the same peak as the composite.

The mean weights are 1, 1 and 0.25, so the reference shape is close to the
composite. All three spectra are on the composite's wavelength grid (vacuum
Angstrom). Run from the repository root::

    PYTHONPATH=src python tools/make_placeholder_feii_basis.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jaxsedfit.preload import _load_vendored_feii_template
from jaxsedfit.spectral_model import FEII_UV_OPTICAL_SPLIT_A

C_KMS = 299792.458
SMOOTH_FWHM_KMS = 10000.0
OUTPUT = Path(__file__).resolve().parents[1] / "src/jaxsedfit/resources/templates/feii_desi_nmf.npz"


def _gaussian_broaden(wave: np.ndarray, flux: np.ndarray, fwhm_kms: float) -> np.ndarray:
    """Broaden a spectrum by a Gaussian of the given velocity FWHM on a log grid."""
    log_wave = np.log(wave)
    step = float(np.median(np.diff(log_wave)))
    grid = np.arange(log_wave[0], log_wave[-1] + 0.5 * step, step)
    flux_grid = np.interp(grid, log_wave, flux)
    sigma = fwhm_kms / (2.0 * np.sqrt(2.0 * np.log(2.0))) / C_KMS / step
    half = int(np.ceil(5.0 * sigma))
    kernel = np.exp(-0.5 * (np.arange(-half, half + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(flux_grid, half, mode="constant")
    smooth = np.convolve(padded, kernel, mode="valid")
    return np.interp(log_wave, grid, smooth)


def main() -> None:
    wave, flux = _load_vendored_feii_template()
    uv = np.where(wave < FEII_UV_OPTICAL_SPLIT_A, flux, 0.0)
    optical = np.where(wave >= FEII_UV_OPTICAL_SPLIT_A, flux, 0.0)
    smooth = _gaussian_broaden(wave, flux, SMOOTH_FWHM_KMS)
    smooth = np.maximum(smooth, 0.0) * (flux.max() / smooth.max())
    basis = np.vstack([uv, optical, smooth])
    mean_weights = np.array([1.0, 1.0, 0.25])
    np.savez(
        OUTPUT,
        wave=wave.astype(float),
        basis=basis.astype(float),
        mean_weights=mean_weights,
        status=np.array("PLACEHOLDER"),
        provenance=np.array(
            "PLACEHOLDER, not the DESI NMF Fe II basis. Built by "
            "tools/make_placeholder_feii_basis.py from the built-in jaxqsofit Fe II "
            "composite (BG92 optical + Vestergaard & Wilkes / Salviander / Tsuzuki UV, "
            "I Zw 1, intrinsic FWHM about 900 km/s): component 0 is the composite "
            f"below {FEII_UV_OPTICAL_SPLIT_A:g} A, component 1 the composite at and above "
            f"{FEII_UV_OPTICAL_SPLIT_A:g} A, component 2 the composite broadened by a "
            f"{SMOOTH_FWHM_KMS:g} km/s FWHM Gaussian (smooth). Replace with the real basis."
        ),
        components=np.array(["composite_uv", "composite_optical", "composite_smooth_10000kms"]),
        wavelength_unit=np.array("angstrom (rest frame, vacuum)"),
        flux_unit=np.array("relative f_lambda"),
    )
    print(f"wrote {OUTPUT} with basis shape {basis.shape}")


if __name__ == "__main__":
    main()
