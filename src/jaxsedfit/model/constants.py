"""Physical constants and default model settings shared by the SED model."""

from __future__ import annotations

import numpy as np

from ..spectral.balmer import CASE_B_HGAMMA_TO_HBETA

C_KMS = 299792.458
C_MS = 2.99792458e8
ERG_PER_WATT = 1.0e7
AGN_BOLOMETRIC_CORRECTION_5100 = 9.26
DSPS_SOLAR_METALLICITY = 0.019
MPC_TO_M = 3.085677581491367e22
DEFAULT_BROAD_LINE_WIDTH_KMS_MIN = 1000.0
DEFAULT_BROAD_LINE_WIDTH_KMS_MAX = 15000.0
DEFAULT_NARROW_LINE_WIDTH_KMS_MIN = 100.0
DEFAULT_NARROW_LINE_WIDTH_KMS_MAX = 1500.0
DEFAULT_BROAD_LINE_WIDTH_KMS = 3000.0
# Upper limit of the default Fe II width prior [km/s].
FEII_FWHM_KMS_MAX = 10000.0
# Fe II velocity shift limit (v/c), about 3000 km/s.
FEII_SHIFT_MAX = 0.01
_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
# The Balmer-continuum width ``balmer_vel`` is a Gaussian sigma [km/s], not a
# FWHM. The default is the sigma of the default broad-line FWHM (about
# 1274 km/s). The upper limit is the sigma of the Fe II FWHM limit (about
# 4247 km/s), so a very broad Balmer continuum cannot erase the edge.
DEFAULT_BALMER_VEL_KMS = DEFAULT_BROAD_LINE_WIDTH_KMS * _FWHM_TO_SIGMA
BALMER_VEL_KMS_MAX = FEII_FWHM_KMS_MAX * _FWHM_TO_SIGMA
# Rest wavelength [Angstrom] that splits the Fe II template into UV and optical
# pieces. Keep equal to jaxsedfit.spectral.model.FEII_UV_OPTICAL_SPLIT_A.
FEII_UV_OPTICAL_SPLIT_A = 3600.0
DEFAULT_NARROW_LINE_WIDTH_KMS = 500.0
DEFAULT_NARROW_LINES_STRENGTH = 1.0
DEFAULT_BALMER_CONTINUUM_STRENGTH = 1.0e-3
# Case-B scale of the native high-order Balmer series for a table without
# broad H-gamma; the default table has H-gamma/H-beta = 0.25 (see
# _native_balmer_series).
NATIVE_BALMER_SERIES_SCALE = 0.25 / CASE_B_HGAMMA_TO_HBETA
_SSP_BIN_QUAD_NODES, _SSP_BIN_QUAD_WEIGHTS = np.polynomial.legendre.leggauss(16)
BURST_RISE_GYR = 0.002
GRAHSP_BIATTENUATION_BREAK_A = 11000.0
GRAHSP_EBV_MIN = 0.01
GRAHSP_EBV_MAX = 10.0
# Noll et al. (2009) modified Calzetti curve, optional galaxy attenuation
# (GalaxyConfig.attenuation_curve = "noll2009"). The 2175 A bump strength is tied
# to the slope delta by Kriek & Conroy (2013): E_b = 0.85 - 1.9 delta.
CALZETTI_RV = 4.05
NOLL_BUMP_WAVE_A = 2175.0
NOLL_BUMP_FWHM_A = 350.0
NOLL_V_WAVE_A = 5500.0
NOLL_B_WAVE_A = 4400.0
KRIEK_CONROY_BUMP_INTERCEPT = 0.85
KRIEK_CONROY_BUMP_SLOPE = -1.9
NOLL_DELTA_PRIOR_LOC = -0.2
NOLL_DELTA_PRIOR_SCALE = 0.3
NOLL_DELTA_MIN = -0.8
NOLL_DELTA_MAX = 0.4
GRAHSP_PL_BEND_LOC_A = 1000.0
GRAHSP_PL_BEND_WIDTH = 10.0
GRAHSP_PL_CUTOFF_A = 100000.0
GRAHSP_PL_SLOPE_LOW = -2.7
GRAHSP_PL_SLOPE_HIGH = -1.0
GRAHSP_PL_BEND_LOC_LOW_A = 500.0
GRAHSP_PL_BEND_LOC_HIGH_A = 1500.0
GRAHSP_PL_BEND_WIDTH_LOW = 0.1
GRAHSP_PL_BEND_WIDTH_HIGH = 10.0
GRAHSP_TORUS_NORM_A = 120000.0
GRAHSP_SI_EM_LAM_A = 98410.0
GRAHSP_SI_ABS_LAM_A = 142240.0
GRAHSP_SI_EM_WIDTH_A = 10253.0
GRAHSP_SI_ABS_WIDTH_A = 11635.0
