"""Fit one SDSS quasar spectrum with jaxsedfit (spectrum only, MAP) and save the components.

Usage: python fit_desi_balmer.py <label> <spectrum.pkl> <output.npz>
Run once with jaxsedfit main on PYTHONPATH (label "main") and once with the branch.
The pickle holds ``wave`` (observed A), ``flux`` and ``ivar`` (SDSS 1e-17 units) and ``z``.
"""
import pickle
import sys
import time

import numpy as np
import jaxsedfit
from jaxsedfit import (
    AGNConfig, FitConfig, GalaxyConfig, InferenceConfig, JAXSEDFit, Observation,
    OutputConfig, SpectroscopyData, SpectrumConfig,
)

label, data_path, out_path = sys.argv[1], sys.argv[2], sys.argv[3]
TARGET = data_path.rsplit("/", 1)[-1].removesuffix(".pkl")
print("jaxsedfit from", jaxsedfit.__file__, flush=True)

d = pickle.load(open(data_path, "rb"))
wave = np.asarray(d["wave"], float)
ivar = np.asarray(d["ivar"], float)
good = np.isfinite(d["flux"]) & (ivar > 0)
wave, flux, ivar = wave[good], np.asarray(d["flux"], float)[good], ivar[good]
to_mjy = 1.0e-17 * wave**2 / 2.99792458e18 / 1.0e-26
flux_mjy = flux * to_mjy
err_mjy = to_mjy / np.sqrt(ivar)
z = float(d["z"])

cfg = FitConfig(
    observation=Observation(object_id=TARGET, redshift=z),
    spectroscopy=SpectroscopyData(
        wave_obs=wave, fluxes=flux_mjy, errors=err_mjy, instrument="SDSS",
        aperture_diameter_arcsec=3.0, resolving_power=2000.0,
    ),
    galaxy=GalaxyConfig(dsps_ssp_fn="/Users/colinburke/research/jaxqsofit/tempdata.h5", n_wave=512),
    agn=AGNConfig(agn_type=1, line_flux_scale_mjy=float(np.nanmedian(flux_mjy))),
    spectrum=SpectrumConfig(
        power_law_enabled=True, host_enabled=True, lines_enabled=True, tied_lines=True,
        feii_enabled=True, balmer_continuum_enabled=True,
    ),
    inference=InferenceConfig(method="map", map_steps=4000, learning_rate=5e-3, seed=3),
    output=OutputConfig(plot_fig=False, save_fig=False, save_result=False),
)
t0 = time.time()
fitter = JAXSEDFit(cfg)
result = fitter.fit(progress_bar=False)
print(f"fit time {time.time() - t0:.0f} s", flush=True)
pred = result.predict()
spec = pred.spectrum
keys = sorted(k for k in pred.keys() if k.startswith("spectral_"))
print("spectral keys:", keys, flush=True)

def first(x):
    x = np.asarray(x, float)
    return x[0] if x.ndim > 1 else x

save = dict(
    label=label, target=TARGET, z=z,
    wave_obs=np.asarray(spec.wavelength_obs_angstrom, float),
    flux_mjy=np.asarray(fitter.context.spec_fluxes, float),
    err_mjy=np.asarray(fitter.context.spec_errors, float),
    mask=np.asarray(fitter.context.spec_mask, bool),
    model=first(spec.model_flux_mjy), continuum=first(spec.continuum_flux_mjy),
    lines=first(spec.line_flux_density_mjy), feii=first(spec.feii_flux_density_mjy),
    balmer=first(spec.balmer_flux_density_mjy),
    host=first(spec.observations[0].host_flux_mjy), disk=first(spec.observations[0].disk_flux_mjy),
)
if "spectral_balmer_series_model" in pred.keys():
    save["balmer_series"] = first(pred["spectral_balmer_series_model"])
if "spectral_line_amp_per_component" in pred.keys():
    save["line_amp_per_component"] = first(pred["spectral_line_amp_per_component"])
for key in ("spectral_balmer_series_scale", "spectral_balmer_norm", "spectral_balmer_tau", "spectral_balmer_vel"):
    if key in pred.keys():
        save[key] = float(np.ravel(np.asarray(pred[key], float))[0])
    elif result.samples is not None and key in result.samples:
        save[key] = float(np.ravel(np.asarray(result.samples[key], float))[0])
np.savez(out_path, **save)
print({k: v for k, v in save.items() if np.ndim(v) == 0}, flush=True)
