"""Before/after figures of the DESI fit (jaxsedfit main vs the Balmer-series branch)."""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/Users/colinburke/research/jaxsedfit-balmerseries/src")
from jaxsedfit.plotting import PLOT_COLORS  # noqa: E402

plt.style.use("/Users/colinburke/research/jaxsedfit-balmerseries/src/jaxsedfit/resources/styles/jaxsedfit.mplstyle")
OUT = "/Users/colinburke/research/jaxsedfit-balmerseries/pr-assets"
ZOOM = (3000.0, 4200.0)

TARGET = sys.argv[1]
before = dict(np.load(f"{OUT}/fit_{TARGET}_main.npz"))
after = dict(np.load(f"{OUT}/fit_{TARGET}_branch.npz"))
z = float(before["z"])
STEM = f"{OUT}/desi_{TARGET}"


def to_flambda(fit, key):
    """mJy -> 1e-17 erg s^-1 cm^-2 A^-1 on the observed grid."""
    wave = fit["wave_obs"]
    return np.asarray(fit[key]) / (1.0e-17 * wave**2 / 2.99792458e18 / 1.0e-26)


def chi2_zoom(fit):
    rest = fit["wave_obs"] / (1.0 + z)
    sel = fit["mask"] & (rest >= ZOOM[0]) & (rest <= ZOOM[1])
    resid = (fit["flux_mjy"] - fit["model"]) / fit["err_mjy"]
    return float(np.sum(resid[sel] ** 2)), int(sel.sum())


def components(fit):
    # The high-order Balmer series is broad-line emission: drawn with the AGN lines, as in jaxsedfit's plots.
    series = to_flambda(fit, "balmer_series") if "balmer_series" in fit else np.zeros_like(fit["wave_obs"])
    lines_label = "AGN lines (incl. high-order Balmer)" if "balmer_series" in fit else "AGN lines"
    return [
        (to_flambda(fit, "disk"), "AGN power law", PLOT_COLORS["agn_disk"], "--"),
        (to_flambda(fit, "host"), "Host stellar", PLOT_COLORS["host"], "-"),
        (to_flambda(fit, "lines") + series, lines_label, PLOT_COLORS["agn_lines"], "-"),
        (to_flambda(fit, "feii"), "Fe II", PLOT_COLORS["feii"], "-"),
        (to_flambda(fit, "balmer") - series, "Balmer continuum", PLOT_COLORS["balmer"], "-"),
    ]


def draw(ax, fit, xlim, title, features_only=False):
    rest = fit["wave_obs"] / (1.0 + z)
    sel = (rest >= xlim[0]) & (rest <= xlim[1])
    good = fit["mask"] & sel
    flux = to_flambda(fit, "flux_mjy")
    if features_only:
        # Data minus power law and host, against the AGN emission features.
        smooth = to_flambda(fit, "disk") + to_flambda(fit, "host")
        kernel = np.ones(15) / 15.0
        ax.plot(rest[good], np.convolve((flux - smooth)[good], kernel, mode="same"), color=PLOT_COLORS["data"], lw=0.6,
                label="DESI − power law − host (smoothed)")
        features = to_flambda(fit, "lines") + to_flambda(fit, "feii") + to_flambda(fit, "balmer")
        ax.plot(rest[sel], features[sel], color=PLOT_COLORS["model"], lw=1.3, label="Lines + Fe II + Balmer")
        for values, label, color, ls in components(fit)[2:]:
            ax.plot(rest[sel], values[sel], color=color, lw=1.1, ls=ls, label=label)
        top = max(float(np.nanmax(features[sel])), 1.0e-3)
        ax.set_ylim(-0.25 * top, 1.6 * top)
    else:
        ax.plot(rest[good], flux[good], color=PLOT_COLORS["data"], lw=0.5, label="DESI")
        for values, label, color, ls in components(fit):
            ax.plot(rest[sel], values[sel], color=color, lw=1.1, ls=ls, label=label)
        ax.plot(rest[sel], to_flambda(fit, "model")[sel], color=PLOT_COLORS["model"], lw=1.3, label="Model total")
        top = np.nanpercentile(flux[good], 99.5)
        ax.set_ylim(0.0, 1.15 * top)
    ax.set_xlim(*xlim)
    if title:
        ax.set_title(title, fontsize=11)


def draw_resid(ax, fit, xlim):
    rest = fit["wave_obs"] / (1.0 + z)
    good = fit["mask"] & (rest >= xlim[0]) & (rest <= xlim[1])
    resid = (fit["flux_mjy"] - fit["model"]) / fit["err_mjy"]
    ax.plot(rest[good], resid[good], color=PLOT_COLORS["data"], lw=0.4)
    kernel = np.ones(25) / 25.0
    ax.plot(rest[good], np.convolve(resid[good], kernel, mode="same"), color=PLOT_COLORS["model"], lw=1.0)
    ax.axhline(0.0, color="0.5", lw=0.8)
    ax.axvline(3647.05, color="0.6", lw=0.8, ls=":")
    ax.set_ylim(-5, 5)
    ax.set_xlim(*xlim)


chi_before, n_zoom = chi2_zoom(before)
chi_after, _ = chi2_zoom(after)
target = str(before["target"])
ylabel = r"$f_\lambda$ ($10^{-17}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)"

# Full spectrum.
full = (float(before["wave_obs"].min() / (1 + z)), float(before["wave_obs"].max() / (1 + z)))
fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
draw(axes[0], before, full, f"Before (main): DESI TARGETID {target[1:]}, z = {z:.3f}")
draw(axes[1], after, full, "After (high-order Balmer series)")
for ax in axes:
    ax.set_ylabel(ylabel)
axes[1].set_xlabel("Rest-frame wavelength (Å)")
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{STEM}_full.pdf")
fig.savefig(f"{STEM}_full.png", dpi=110)

# Zoom: full model, AGN features, and standardized residuals.
fig, axes = plt.subplots(3, 2, figsize=(12, 9.5), sharex=True, gridspec_kw={"height_ratios": [3, 2, 1.2]})
for col, (fit, title, chi) in enumerate(
    [(before, "Before (main)", chi_before), (after, "After (high-order Balmer series)", chi_after)]
):
    draw(axes[0, col], fit, ZOOM, f"{title}: $\\chi^2$ = {chi:.0f} ({n_zoom} pixels, 3000–4200 Å)")
    draw(axes[1, col], fit, ZOOM, None, features_only=True)
    draw_resid(axes[2, col], fit, ZOOM)
    for ax in axes[:2, col]:
        ax.axvline(3647.05, color="0.6", lw=0.8, ls=":")
    axes[2, col].set_xlabel("Rest-frame wavelength (Å)")
axes[0, 0].set_ylabel(ylabel)
axes[1, 0].set_ylabel(r"$f_\lambda$ ($10^{-17}$ cgs)")
axes[2, 0].set_ylabel("(data − model) / σ")
h0, l0 = axes[0, 1].get_legend_handles_labels()
h1, l1 = axes[1, 1].get_legend_handles_labels()
keep = [(h, l) for h, l in zip(h0 + h1, l0 + l1)]
seen, handles, labels = set(), [], []
for h, l in keep:
    if l not in seen:
        seen.add(l); handles.append(h); labels.append(l)
fig.legend(handles, labels, loc="lower center", ncol=5, fontsize=9, frameon=False)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(f"{STEM}_zoom.pdf")
fig.savefig(f"{STEM}_zoom.png", dpi=110)
print(f"{TARGET} z={z:.3f} chi2 3000-4200 A: before {chi_before:.1f}, after {chi_after:.1f}, pixels {n_zoom}")
for key in ("spectral_balmer_series_scale", "spectral_balmer_norm", "spectral_balmer_tau", "spectral_balmer_vel"):
    print(key, before.get(key), after.get(key))
