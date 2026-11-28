"""Generate the CIGALE v2025.1 BC03 stellar-population gold fixture.

This script is intentionally not run by pytest. It needs CIGALE v2025.1
importable with its BC03 database built (``build_bc2003("lr")`` from CIGALE's
``database_builder``), for example::

    PYTHONPATH=/path/to/cigale-v2025.1 python tests/fixtures/generate_cigale_bc03_gold.py

The fixture holds two things.

1. The CIGALE BC03 SSPs (Chabrier IMF, Z = 0.02) and their surviving stellar
   mass on a dense 0.01 dex age grid from 10^-4 to 10^1.13 Gyr, on every fourth
   BC03 wavelength between 912 A and 3 um. Every fifth age is a node of the
   0.05 dex grid of the public DSPS FSPS file.
2. CIGALE ``sfhdelayed`` + ``bc03`` outputs for fixed delayed-SFH cases with
   one solar mass formed: the stellar spectrum on the same wavelengths,
   ``stellar.m_star``, ``sfh.sfr``, ``sfh.sfr10Myrs`` and ``sfh.sfr100Myrs``.

``tests/test_cigale_bc03_gold.py`` feeds the SSPs to jaxsedfit's delayed host
model and compares its spectrum, surviving mass and SFR with CIGALE's.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from export_cigale_bc03_ssp import (  # noqa: E402
    CIGALE_COMMIT,
    load_bc03,
    sample_ages,
    w_per_nm_to_lnu_lsun_per_hz,
)

OUTPUT = Path(__file__).with_name("cigale_v2025_1_bc03_reference.npz")
METALLICITY = 0.02
WAVE_RANGE_NM = (91.2, 3000.0)
WAVE_STRIDE = 4
DENSE_LG_AGE_GYR = np.round(np.arange(-4.0, 1.1301, 0.01), 6)
# (age_main, tau_main) in Myr: young and rising, young and declining, intermediate,
# old and star forming, old and quenched, and nearly constant.
CASES_MYR = np.asarray(
    [
        (100, 1000),
        (300, 100),
        (1000, 500),
        (3000, 1000),
        (5000, 3000),
        (10000, 1000),
        (12000, 10000),
    ],
    dtype=int,
)


def main() -> None:
    from pcigale.sed import SED
    from pcigale.sed_modules import get_module

    record = load_bc03("chabrier", METALLICITY)
    wl_nm = np.asarray(record.wl, dtype=float)
    keep = np.flatnonzero((wl_nm >= WAVE_RANGE_NM[0]) & (wl_nm <= WAVE_RANGE_NM[1]))[::WAVE_STRIDE]

    ssp_spec, ssp_m_star = sample_ages(record, 10.0 ** (DENSE_LG_AGE_GYR + 3.0))
    ssp_lnu = w_per_nm_to_lnu_lsun_per_hz(wl_nm[keep], ssp_spec[:, keep])

    spectra, m_star, sfr, sfr10, sfr100, integrated = [], [], [], [], [], []
    for age_myr, tau_myr in CASES_MYR:
        sed = SED()
        get_module(
            "sfhdelayed",
            tau_main=float(tau_myr),
            age_main=int(age_myr),
            tau_burst=50.0,
            age_burst=20,
            f_burst=0.0,
            sfr_A=1.0,
            normalise=True,
        ).process(sed)
        get_module("bc03", imf=1, metallicity=METALLICITY, separation_age=10).process(sed)
        assert np.allclose(sed.wavelength_grid, wl_nm)
        total = sed.luminosities["stellar.old"] + sed.luminosities["stellar.young"]
        spectra.append(w_per_nm_to_lnu_lsun_per_hz(wl_nm[keep], total[keep]))
        m_star.append(sed.info["stellar.m_star"])
        sfr.append(sed.info["sfh.sfr"])
        sfr10.append(sed.info["sfh.sfr10Myrs"])
        sfr100.append(sed.info["sfh.sfr100Myrs"])
        integrated.append(sed.info["sfh.integrated"])

    np.savez_compressed(
        OUTPUT,
        cigale_commit=np.asarray(CIGALE_COMMIT),
        metallicity=np.asarray(METALLICITY),
        wave_a=10.0 * wl_nm[keep],
        ssp_lg_age_gyr=DENSE_LG_AGE_GYR,
        ssp_lnu_lsun_per_hz=ssp_lnu.astype(np.float32),
        ssp_surviving_mstar=ssp_m_star,
        cases_myr=CASES_MYR,
        cigale_lnu_lsun_per_hz=np.asarray(spectra),
        cigale_m_star=np.asarray(m_star),
        cigale_sfr=np.asarray(sfr),
        cigale_sfr10=np.asarray(sfr10),
        cigale_sfr100=np.asarray(sfr100),
        cigale_integrated=np.asarray(integrated),
    )
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
