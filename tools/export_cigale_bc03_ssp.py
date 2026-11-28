"""Export CIGALE v2025.1 BC03 SSPs as a jaxsedfit (DSPS-format) SSP HDF5 file.

Run with CIGALE v2025.1 importable and its BC03 database built, for example::

    PYTHONPATH=/path/to/cigale-v2025.1 python tools/export_cigale_bc03_ssp.py \\
        --output bc03_chabrier_cigale.h5

The file has the four DSPS datasets (``ssp_lgmet``, ``ssp_lg_age_gyr``,
``ssp_wave``, ``ssp_flux``) plus ``ssp_surviving_mstar``, the BC03 surviving
stellar mass (living stars plus remnants) per formed solar mass. jaxsedfit uses
that table instead of the FSPS-calibrated DSPS fitting function, so the stellar
masses come out on the same footing as CIGALE's ``stellar.m_star``. Fit with
``ssp_metallicity_coordinate="absolute_log10_z"`` and ``ssp_solar_metallicity=0.02``.

CIGALE stores each SSP on a 1 Myr grid. Element ``k`` is the SSP averaged over
stellar ages ``k + 0.1, ..., k + 1.0`` Myr, so the export samples the SSP at an
arbitrary age by linear interpolation between those cell centers
(``k + 0.55`` Myr). Ages below the first center take the first cell.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

CIGALE_VERSION = "2025.1"
CIGALE_COMMIT = "29cb909fe2636800b4acdb1dfc7129d8c8494a24"
BC03_METALLICITIES = (0.0001, 0.0004, 0.004, 0.008, 0.02, 0.05)
IMF_NAMES = {"chabrier": "chab", "salpeter": "salp"}
LSUN_W = 3.828e26  # jaxsedfit's L_sun (preload._lnu_lsun_per_hz_to_llambda_w_per_a_np)
C_M_S = 2.99792458e8
# Cell centers of CIGALE's 1 Myr SSP grid: element k averages ages k+0.1 ... k+1.0 Myr.
CELL_CENTER_OFFSET_MYR = 0.45


def load_bc03(imf: str, metallicity: float):
    """Return CIGALE's BC03 record (``t`` [Myr], ``wl`` [nm], ``spec`` [W/nm], ``info``)."""
    from pcigale.data import SimpleDatabase

    with SimpleDatabase("bc03") as db:
        return db.get(imf=IMF_NAMES[imf], Z=metallicity)


def sample_ages(record, ages_myr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample one BC03 record at stellar ages [Myr].

    Returns the spectra in W/nm per formed solar mass, shape (n_age, n_wl), and
    the surviving stellar mass per formed solar mass, shape (n_age,).
    """
    centers = np.asarray(record.t, dtype=float) - CELL_CENTER_OFFSET_MYR
    ages = np.clip(np.asarray(ages_myr, dtype=float), centers[0], centers[-1])
    hi = np.clip(np.searchsorted(centers, ages, side="right"), 1, centers.size - 1)
    lo = hi - 1
    frac = (ages - centers[lo]) / (centers[hi] - centers[lo])
    spec = record.spec[:, lo] * (1.0 - frac) + record.spec[:, hi] * frac
    m_star = record.info[0, lo] * (1.0 - frac) + record.info[0, hi] * frac
    return spec.T, m_star


def w_per_nm_to_lnu_lsun_per_hz(wl_nm: np.ndarray, spec_w_per_nm: np.ndarray) -> np.ndarray:
    """Convert CIGALE L_lambda [W/nm] to DSPS L_nu [L_sun/Hz]."""
    wave_m = np.asarray(wl_nm, dtype=float) * 1.0e-9
    llambda_w_per_m = np.asarray(spec_w_per_nm, dtype=float) * 1.0e9
    return llambda_w_per_m * wave_m**2 / C_M_S / LSUN_W


def export(output: Path, imf: str, lg_age_gyr: np.ndarray, metallicities=BC03_METALLICITIES) -> None:
    import h5py

    ages_myr = 10.0 ** (np.asarray(lg_age_gyr, dtype=float) + 3.0)
    fluxes, surviving = [], []
    wl_nm = None
    for metallicity in metallicities:
        record = load_bc03(imf, metallicity)
        if wl_nm is None:
            wl_nm = np.asarray(record.wl, dtype=float)
        spec, m_star = sample_ages(record, ages_myr)
        fluxes.append(w_per_nm_to_lnu_lsun_per_hz(wl_nm, spec))
        surviving.append(m_star)
    with h5py.File(output, "w") as handle:
        handle["ssp_lgmet"] = np.log10(np.asarray(metallicities, dtype=float))
        handle["ssp_lg_age_gyr"] = np.asarray(lg_age_gyr, dtype=float)
        handle["ssp_wave"] = 10.0 * wl_nm
        handle["ssp_flux"] = np.asarray(fluxes)
        handle["ssp_surviving_mstar"] = np.asarray(surviving)
        handle.attrs["source"] = f"CIGALE v{CIGALE_VERSION} ({CIGALE_COMMIT}) BC03 low resolution, {imf} IMF"
        handle.attrs["metallicity_coordinate"] = "absolute_log10_z"
        handle.attrs["solar_metallicity"] = 0.02


def production_age_grid(max_age_gyr: float = 13.7) -> np.ndarray:
    """The 0.05 dex age grid of the public DSPS FSPS file, cut at CIGALE's 13.7 Gyr."""
    grid = np.round(np.arange(-4.0, 1.3001, 0.05), 6)
    return grid[10.0**grid <= max_age_gyr]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--imf", choices=sorted(IMF_NAMES), default="chabrier")
    args = parser.parse_args()
    export(args.output, args.imf, production_age_grid())
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
