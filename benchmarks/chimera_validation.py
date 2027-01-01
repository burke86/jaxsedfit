"""Chimera stellar-mass, AGN luminosity and SFR validation with batched MAP fits.

Fits the luminosity-stratified Chimera sample (COSMOS galaxies + SDSS quasars,
binned by the true injected AGN luminosity) with ``jaxsedfit.fitting.batched``, plots
the residuals of stellar mass, AGN bolometric luminosity and SFR against their
true values in each luminosity bin, and gates the per-bin outlier fraction and
RMS against ``chimera_validation_thresholds.json``.

Subcommands
-----------
make-sample
    Build ``data/chimera_validation_sample.csv`` from the Chimera FITS tables
    (only needed when the sample definition changes). The truth masses are
    COSMOS2015 LePhare masses, computed at the photo-z, so hosts whose COSMOS2015
    photo-z disagrees with the spec-z used by the Chimeras are dropped; their
    "true" masses can be off by more than a dex. The SFR truths are COSMOS2015
    LePhare SFRs (SFR_MED).
run
    Fit the sample and write ``results.json``, ``metrics.json`` and the residual
    plots. With ``--spectra``, fit photometry and spectra jointly instead, for the
    objects that have a Chimera spectrum in ``data/chimera_validation_spectra.fits``.
    ``--shard K/N`` fits only the K-th of N parts of the sample.
merge
    Combine the output directories of all shards into one, as if from a single run.
report
    Write one compact Markdown report (``output``) for the photometry-only and,
    optionally, the joint run, with the change from main's metrics when given, and
    exit non-zero if any bin fails its threshold.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_SAMPLE = HERE / "data" / "chimera_validation_sample.csv"
DEFAULT_THRESHOLDS = HERE / "chimera_validation_thresholds.json"
DEFAULT_SPECTRA = HERE / "data" / "chimera_validation_spectra.fits"
LUMINOSITY_BIN_EDGES = [-np.inf, 42.0, 43.0, 44.0, 45.0]
OUTLIER_DEX = 0.5
# A residual this large means the MAP fit broke (for example, the SFR collapsing
# to the prior floor in a bad local minimum), not that the recovery got worse.
# Such fits count as failed: they stay in the outlier fraction but are left out
# of the median, NMAD and RMS, so one broken fit cannot dominate a bin's RMS.
# Genuine residuals of the gated quantities stay below about 4 dex.
CATASTROPHIC_DEX = 5.0
# Recovered quantities: fitted site, truth column, offset from the site's units to the
# truth's, and plot. The AGN truth is the injected (QSO-weighted) SDSS DR7 bolometric
# luminosity; the host truths are COSMOS2015 LePhare medians. The SDSS luminosity is not
# corrected for quasar reddening, and Chimeras add the quasar without the host screen, so score
# it with only the fitted nuclear screen. The luminosity bins span only 1 dex of AGN truth.
QUANTITIES = {
    "log_stellar_mass": dict(
        site="log_stellar_mass", truth="log_stellar_mass_truth", offset=0.0, title="Stellar mass",
        label=r"\log_{10}(M_\star/M_\odot)", plot="chimera_mass_fit_vs_truth.png",
    ),
    "log_lbol_agn_nuclear_attenuated": dict(
        site="log_agn_bol_luminosity_nuclear_attenuated_fit", truth="log_lbol_chimera_truth", offset=7.0,
        title="AGN bolometric luminosity (nuclear screen only)",
        label=r"\log_{10}(L_{\rm bol,AGN}/{\rm erg\,s^{-1}})",
        plot="chimera_lbol_nuclear_attenuated_fit_vs_truth.png", trend_line=False,
    ),
    "log_sfr": dict(
        site="log_sfr_fit", truth="log_sfr_truth", offset=0.0, title="Star formation rate",
        label=r"\log_{10}({\rm SFR}/M_\odot\,{\rm yr}^{-1})",
        plot="chimera_sfr_fit_vs_truth.png", unscored_label="quiescent host (not scored)",
        note="Scored on star-forming hosts (true log sSFR > −11); quiescent hosts are plotted as open circles. Fitted log sSFR is floored at −12.",
    ),
}
SFR_MIN_LOG_SSFR = -11.0
# Below this fitted sSFR the young stars add almost no light, so the data do not
# constrain how far down log SFR goes. Residuals use the fitted SFR floored here.
SFR_FLOOR_LOG_SSFR = -12.0
COMMENT_MARKER = "jaxsedfit Chimera validation"
RUN_TITLES = {"photometry": "Photometry only", "joint": "Photometry + spectra"}
SHORT_TITLES = {"log_stellar_mass": "M★", "log_lbol_agn_nuclear_attenuated": "L<sub>bol</sub> nuclear att.",
                "log_sfr": "SFR"}


def _bin_label(lo: float, hi: float) -> str:
    return f"L < {hi:g}" if np.isneginf(lo) else f"{lo:g} ≤ L < {hi:g}"


# --------------------------------------------------------------------------- #
# Sample
# --------------------------------------------------------------------------- #
def make_sample(args) -> int:
    from astropy.io import fits

    from jaxsedfit.validation.chimera import CHIMERA_FILTER_NAMES

    column_map = {"spitzer.irac.I1": "IRAC1", "spitzer.irac.I2": "IRAC2"}
    data_dir = Path(args.data_dir)
    phot = fits.getdata(data_dir / "chimeras-grahsp.fits", 1)
    truth = fits.getdata(data_dir / "chimeras-fullinfo.fits", 1)
    phot_by_id = {str(phot["id"][i]): phot[i] for i in range(len(phot))}
    truth_by_id = {str(truth["id"][i]): truth[i] for i in range(len(truth))}
    cosmos = fits.getdata(args.cosmos2015_catalog, 1, memmap=True)
    photoz_by_host = dict(zip(np.asarray(cosmos["NUMBER"]).tolist(), np.asarray(cosmos["PHOTOZ"], dtype=float).tolist()))

    rows = []
    for row_id in sorted(set(phot_by_id) & set(truth_by_id)):
        p, t = phot_by_id[row_id], truth_by_id[row_id]
        weight = float(p["chimera_QSO_weight"])
        row = {
            "id": row_id,
            "ID_COSMOS": str(p["ID_COSMOS"]),
            "redshift": float(p["redshift"]),
            "chimera_QSO_weight": weight,
            "resample_weight": float(t["resample_weight"]),
            "log_stellar_mass_truth": float(t["MASS_MED_GAL"]),
            "log_lbol_qso_truth": float(t["logLbol_QSO"]),
            "log_lbol_chimera_truth": float(t["logLbol_QSO"]) + np.log10(weight),
            "log_sfr_truth": float(t["SFR_MED_GAL"]),
            "photoz_cosmos2015": photoz_by_host.get(int(float(p["ID_COSMOS"])), np.nan),
        }
        if "QSO_host_contamination_dex" in truth.dtype.names:  # chimeras built with add_host_contamination.py
            row["qso_host_contamination_dex"] = float(t["QSO_host_contamination_dex"])
        for name in CHIMERA_FILTER_NAMES:
            row[name] = float(p[column_map.get(name, name)])
            row[f"{name}_err"] = float(p[f"{column_map.get(name, name)}_err"])
        rows.append(row)
    n_all = len(rows)
    rows = [r for r in rows if abs(r["photoz_cosmos2015"] - r["redshift"]) / (1.0 + r["redshift"]) < args.max_photoz_dz]
    if args.max_qso_host_contamination >= 0:
        # The quasar photometry contains the quasar's own host, which the chimera adds to the
        # COSMOS galaxy; neither the galaxy nor the AGN truth is clean for contaminated chimeras.
        if not rows or "qso_host_contamination_dex" not in rows[0]:
            raise SystemExit("--max-qso-host-contamination needs chimeras built with add_host_contamination.py")
        rows = [r for r in rows if r["qso_host_contamination_dex"] < args.max_qso_host_contamination]

    # Up to N objects per bin of true injected AGN luminosity, drawn without selecting on the QSO weight.
    rng = np.random.default_rng(args.seed)
    selected = []
    for b, (lo, hi) in enumerate(zip(LUMINOSITY_BIN_EDGES[:-1], LUMINOSITY_BIN_EDGES[1:])):
        in_bin = [r for r in rows if np.isfinite(r["log_lbol_chimera_truth"]) and lo <= r["log_lbol_chimera_truth"] < hi]
        if len(in_bin) > args.per_bin:
            take = np.sort(rng.choice(len(in_bin), size=args.per_bin, replace=False))
            in_bin = [in_bin[i] for i in take]
        selected.extend({**r, "luminosity_bin_index": b} for r in in_bin)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(selected[0]))
        writer.writeheader()
        for r in selected:
            writer.writerow({k: (repr(float(v)) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"Wrote {len(selected)} rows to {out} ({len(rows)} of {n_all} Chimeras pass the photo-z and contamination cuts)")
    return 0


def load_sample(path: Path) -> list[dict]:
    with Path(path).open() as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k not in ("id", "ID_COSMOS"):
                r[k] = int(v) if k == "luminosity_bin_index" else float(v)
    return rows


# --------------------------------------------------------------------------- #
# Fit
# --------------------------------------------------------------------------- #
def load_spectra(path: Path) -> dict[str, dict]:
    """Chimera spectra by id: observed wavelength [A], flux and error [mJy], good-pixel mask."""
    from astropy.table import Table

    table = Table.read(path)
    out = {}
    for row in table:
        wave = np.asarray(row["wave_obs"], dtype=float)
        flux = np.asarray(row["flux"], dtype=float)
        err = np.asarray(row["flux_err"], dtype=float)
        # flux_err is infinite where the host or the quasar spectrum is missing.
        good = np.isfinite(flux) & np.isfinite(err) & (err > 0)
        out[str(row["id"])] = dict(wave=wave, flux=np.where(good, flux, 0.0), err=np.where(good, err, 1.0), mask=good,
                                   resolving_power=float(table.meta["SPEC_RES"]))
    return out


def _configs(rows, dsps_ssp_fn, steps, learning_rate, spectra=None):
    import numpyro.distributions as dist

    from jaxsedfit import SpectroscopyData
    from jaxsedfit.validation.chimera import build_chimera_fit_config

    configs = []
    for row in rows:
        cfg = build_chimera_fit_config(row, dsps_ssp_fn=dsps_ssp_fn)
        cfg.prior_config.stellar_mass = dist.Uniform(6.0, 12.0)
        cfg.inference.map_steps = steps
        cfg.inference.learning_rate = learning_rate
        cfg.inference.num_samples = 400
        if spectra is not None:
            spec = spectra[row["id"]]
            cfg.spectroscopy = SpectroscopyData(wave_obs=spec["wave"], fluxes=spec["flux"], errors=spec["err"],
                                                mask=spec["mask"], resolving_power=spec["resolving_power"])
            # Quasar emission lines and Fe II in the spectrum; the composite spectra are scaled
            # to the total photometry of each component, so the spectrum scale is not fitted.
            cfg.agn.fit_lines = True
            cfg.agn.fit_feii = True
            cfg.likelihood.fit_spectrum_scale = False
            # The spectra resolve the host's absorption lines; without the velocity dispersion,
            # the AGN continuum absorbs the host misfit. A recent burst (delayed_burst) also
            # helped M* and L_bol but biased the SFR about 1 dex low, so it is left off.
            cfg.galaxy.fit_host_kinematics = True
            # Young stars and their lines behind birth-cloud dust: with one screen, the spectra
            # rejected young stars and the joint SFR came out about 1 dex low.
            cfg.galaxy.differential_attenuation = True
        configs.append(cfg)
    return configs


def fit_sample(rows, *, dsps_ssp_fn, chunk, steps, learning_rate, spectra=None):
    """Batched MAP + Laplace fits (``jaxsedfit.fit_batch``); point estimate = MAP."""
    from jaxsedfit import fit_batch

    t0 = time.time()
    batch = fit_batch(_configs(rows, dsps_ssp_fn, steps, learning_rate, spectra), method="laplace", chunk_size=chunk,
                      derived_sites=[q["site"] for q in QUANTITIES.values() if q["site"] != "log_stellar_mass"])
    results = []
    for row, draws, map_values, diag in zip(rows, batch.samples, batch.map_values, batch.diagnostics):
        result = {
            "id": row["id"],
            "luminosity_bin_index": int(row["luminosity_bin_index"]),
            "redshift": row["redshift"],
            "chimera_QSO_weight": row["chimera_QSO_weight"],
        }
        for name, q in QUANTITIES.items():
            p02, p16, p84, p97 = np.percentile(np.asarray(draws[q["site"]]) + q["offset"], [2.275, 16.0, 84.0, 97.725])
            result.update({
                f"{name}_truth": row[q["truth"]],
                f"{name}_fit": float(map_values[q["site"]]) + q["offset"],
                f"{name}_p02275": float(p02),
                f"{name}_p16": float(p16),
                f"{name}_p84": float(p84),
                f"{name}_p97725": float(p97),
            })
        result.update({"map_loss": diag["loss"], "hessian_min_eig": diag["hessian_min_eigenvalue"],
                       "start_losses": [float(v) for v in diag["start_losses"]]})
        results.append(result)
    return results, time.time() - t0


# --------------------------------------------------------------------------- #
# Metrics, plot, comment
# --------------------------------------------------------------------------- #
def _in_metrics(result, name) -> bool:
    # COSMOS2015 SFRs of quiescent hosts are only upper limits in practice, so SFR
    # recovery is scored on star-forming hosts (they are still plotted).
    if name == "log_sfr":
        return result["log_sfr_truth"] - result["log_stellar_mass_truth"] > SFR_MIN_LOG_SSFR
    return True


def _residual(result, name) -> float:
    fit = result[f"{name}_fit"]
    if name == "log_sfr":
        fit = np.maximum(fit, result["log_stellar_mass_fit"] + SFR_FLOOR_LOG_SSFR)
    return fit - result[f"{name}_truth"]


def compute_metrics(results, name) -> list[dict]:
    metrics = []
    for b, (lo, hi) in enumerate(zip(LUMINOSITY_BIN_EDGES[:-1], LUMINOSITY_BIN_EDGES[1:])):
        res = np.array([_residual(r, name)
                        for r in results if r["luminosity_bin_index"] == b and _in_metrics(r, name)])
        # Non-finite and catastrophic residuals are failed fits.
        cut = QUANTITIES[name].get("catastrophic_dex", CATASTROPHIC_DEX)
        finite = res[np.isfinite(res) & ((np.abs(res) <= cut) if cut is not None else True)]
        metrics.append({
            "bin": b,
            "label": _bin_label(lo, hi),
            "n": int(res.size),
            "n_failed": int(res.size - finite.size),
            "median": float(np.median(finite)),
            "nmad": float(1.4826 * np.median(np.abs(finite - np.median(finite)))),
            "rms": float(np.sqrt(np.mean(finite**2))),
            # Failed fits (non-finite or beyond CATASTROPHIC_DEX) count as outliers.
            "outlier_fraction": float((np.sum(np.abs(finite) > OUTLIER_DEX) + res.size - finite.size) / max(res.size, 1)),
        })
    return metrics


def check_metrics(metrics, thresholds) -> list[str]:
    """Compare per-bin metrics with the thresholds; quantities without thresholds are not gated."""
    failures = []
    for name, bins in metrics.items():
        for m in bins:
            t = thresholds.get(name, {}).get(str(m["bin"]))
            if t is None:
                continue
            prefix = f"{QUANTITIES[name]['title']}, {m['label']}"
            if m["outlier_fraction"] > t["max_outlier_fraction"]:
                failures.append(f"{prefix}: outlier fraction {m['outlier_fraction']:.6g} > {t['max_outlier_fraction']:.3f}")
            if m["rms"] > t["max_rms"]:
                failures.append(f"{prefix}: RMS {m['rms']:.6g} > {t['max_rms']:.3f} dex")
    return failures


SUMMARY_PLOT = "chimera_recovery.png"
LUMINOSITY = "log_lbol_agn_nuclear_attenuated"
PLOT_COLUMNS = {"log_sfr": "Star formation rate", "log_stellar_mass": "Stellar mass",
                LUMINOSITY: "AGN luminosity (nuclear screen)"}

def _validation_label():
    """Use only the numeric event field supplied by the validation workflow."""
    number = os.environ.get("PR", "")
    if number.isascii() and number.isdecimal() and not number.startswith("0"):
        return f"PR #{number}"
    if os.environ.get("GITHUB_REF") == "refs/heads/main":
        return "Main"
    return "Local run"


def plot_summary(out: Path, title: str, metrics, thresholds, baseline=None) -> None:
    """Show recovery versus injected luminosity using the validation scoring rules."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_label = _validation_label()
    columns = [(key, heading) for key, heading in PLOT_COLUMNS.items() if key in metrics]
    rows = [("median", "Median fit − reference\n(dex)"), ("rms", "RMS error (dex)"),
            ("outlier_fraction", f"Outliers > {OUTLIER_DEX:g} dex (%)")]
    edges = LUMINOSITY_BIN_EDGES
    labels = [f"<{edges[1]:g}"] + [f"{lo:g}–{hi:g}" for lo, hi in zip(edges[1:], edges[2:])]
    # Read the packaged style directly so the report job need not install JAX.
    style = HERE.parent / "src/jaxsedfit/resources/styles/jaxsedfit.mplstyle"
    with plt.style.context(style):
        fig, axes = plt.subplots(3, len(columns), figsize=(4.5 * len(columns), 10.5), sharex=True, squeeze=False)
        for j, (key, heading) in enumerate(columns):
            main = (baseline or {}).get(key)
            tested = metrics[key]
            counts = [sum(b["n"] for b in series) for series in (main, tested) if series]
            size = " / ".join(f"{n:,}" for n in counts) if len(set(counts)) > 1 else f"{counts[-1]:,}"
            axes[0, j].set_title(f"{heading}\nN = {size}", pad=10)
            for i, (stat, ylabel) in enumerate(rows):
                ax = axes[i, j]
                if j == 0:
                    ax.set_ylabel(ylabel)
                if i == 0:
                    ax.axhline(0, color="0.55", ls=":", lw=1.2)
                for bins, color, marker, label in [(main, "#39485d", "o", "Main"),
                                                   (tested, "#00877b", "s", run_label)]:
                    if not bins:
                        continue
                    values = np.array([b[stat] if b["n"] else np.nan for b in bins])
                    ax.plot([b["bin"] for b in bins], values * (100 if i == 2 else 1),
                            color=color, marker=marker, ms=8, lw=2, label=label,
                            mfc="white" if marker == "o" else color, mew=1.7,
                            ls="--" if marker == "o" else "-")
                if stat != "median" and key in thresholds:
                    scale = 100 if stat == "outlier_fraction" else 1
                    for b in tested:
                        limit = thresholds[key].get(str(b["bin"]))
                        if limit is None:
                            continue
                        cap = limit[f"max_{stat}"]
                        x = b["bin"]
                        ax.hlines(scale * cap, x - .27, x + .27, color="#bd5317", lw=2.5, zorder=4)
                        if b[stat] > cap:
                            ax.scatter(x, scale * b[stat], s=190, facecolors="none",
                                       edgecolors="#b91e3b", lw=2, zorder=5)
                ax.margins(y=.10)
                if i == 1:
                    ax.set_ylim(0, ax.get_ylim()[1] * 1.05)
                if i == 2:
                    ax.set_ylim(-5, 105)
                ax.set_xticks(range(len(labels)), labels)
                ax.set_xlim(-0.28, len(labels) - 0.72)
        fig.subplots_adjust(left=.068, right=.99, bottom=.10, top=.79 if baseline else .82, wspace=.25, hspace=.21)
        fig.suptitle(f"Chimera recovery · {title}", y=.98)
        legend_ax = max(axes[0], key=lambda ax: len(ax.lines))
        handles, names = legend_ax.get_legend_handles_labels()
        if thresholds:
            from matplotlib.lines import Line2D
            handles += [Line2D([], [], color="#bd5317", lw=2.5),
                        Line2D([], [], ls="none", marker="o", mfc="none", mec="#b91e3b", mew=2, ms=11)]
            names += ["CI limit", "Failed bin"]
        fig.legend(handles, names, ncol=len(names), frameon=False, loc="upper center",
                   bbox_to_anchor=(.5, .94))
        fig.supxlabel(r"Injected $\log_{10}(L_{\rm AGN}/\mathrm{erg\,s}^{-1})$", y=.015)
        path = out / SUMMARY_PLOT
        fig.savefig(path)
        fig.savefig(path.with_suffix(".pdf"))
        plt.close(fig)


def plot_results(results, metrics, name, path: Path) -> None:
    """Fitted vs true value per luminosity bin, with the 1:1 line and a least-squares line.

    A plot of fit against truth shows compression toward the middle directly. A plot of
    residual against truth also tilts from the truth's own noise, even for a perfect fit.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    from jaxsedfit.plotting.style import style_path

    plt.style.use(style_path())
    q = QUANTITIES[name]
    truth = np.array([r[f"{name}_truth"] for r in results])
    lo95 = np.array([r[f"{name}_p02275"] for r in results])
    hi95 = np.array([r[f"{name}_p97725"] for r in results])
    resid = np.array([_residual(r, name) for r in results])
    fit = truth + resid  # the fitted value the metrics score (SFR floored at the sSFR floor)
    weight = np.array([r["chimera_QSO_weight"] for r in results])
    bins = np.array([r["luminosity_bin_index"] for r in results])
    scored = np.array([_in_metrics(r, name) for r in results])
    norm = LogNorm(vmin=weight[weight > 0].min(), vmax=weight.max())

    # One square range for both axes, from the truth: fits far outside it are failures
    # and are drawn at the edge as triangles.
    finite_truth = truth[np.isfinite(truth)]
    lim = (np.floor(np.percentile(finite_truth, 0.5)) - 1.0, np.ceil(np.percentile(finite_truth, 99.5)) + 1.0)
    pad = 0.03 * (lim[1] - lim[0])
    clipped = np.isfinite(fit) & ((fit < lim[0] + pad) | (fit > lim[1] - pad))
    shown = np.clip(fit, lim[0] + pad, lim[1] - pad)
    one_to_one = np.array(lim)
    cut = q.get("catastrophic_dex", CATASTROPHIC_DEX)

    fig, axes = plt.subplots(1, len(metrics), figsize=(17.0, 4.9), sharex=True, sharey=True, constrained_layout=True)
    scatter = None
    for ax, m in zip(np.atleast_1d(axes), metrics):
        sel = (bins == m["bin"]) & np.isfinite(fit) & np.isfinite(truth)
        ax.plot(one_to_one, one_to_one, color="black", lw=1.0, ls="--", zorder=0, label="1:1")
        for dy in (OUTLIER_DEX, -OUTLIER_DEX):
            ax.plot(one_to_one, one_to_one + dy, color="0.55", lw=0.9, ls=":", zorder=0)
        bars = sel & ~clipped
        # A derived quantity's MAP can fall outside its Laplace draws (e.g. a few SFRs), so clip at zero.
        yerr = np.clip(np.vstack([fit[bars] - lo95[bars], hi95[bars] - fit[bars]]), 0.0, None)
        ax.errorbar(truth[bars], fit[bars], yerr=yerr,
                    fmt="none", ecolor="0.55", elinewidth=0.8, capsize=1.5, alpha=0.55, zorder=1)
        if not scored.all():
            ax.scatter(truth[sel & ~scored], shown[sel & ~scored], s=30, facecolor="none", edgecolor="0.45",
                       linewidth=0.7, zorder=1.5, label=q.get("unscored_label"))
        for subset, marker in ((sel & scored & ~clipped, "o"), (sel & scored & clipped & (fit > truth), "^"),
                               (sel & scored & clipped & (fit < truth), "v")):
            scatter = ax.scatter(truth[subset], shown[subset], c=weight[subset], cmap="viridis", norm=norm,
                                 s=42, alpha=0.9, marker=marker, edgecolor="black", linewidth=0.35, zorder=2)
        # Least-squares line through the scored fits that did not fail.
        good = sel & scored & np.isfinite(resid) & ((np.abs(resid) <= cut) if cut is not None else True)
        if q.get("trend_line", True) and good.sum() >= 3 and np.ptp(truth[good]) > 0:
            slope, intercept = np.polyfit(truth[good], fit[good], 1)
            r = np.corrcoef(truth[good], fit[good])[0, 1]
            ax.plot(one_to_one, slope * one_to_one + intercept, color="C3", lw=1.5, zorder=2.5,
                    label="least-squares fit")
            ax.text(0.97, 0.04, f"slope = {slope:.2f}\nr = {r:.2f}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=10)
        ax.set_title(f"{m['label']}  (N={m['n']})\noutliers={100 * m['outlier_fraction']:.1f}%, RMS={m['rms']:.2f} dex",
                     fontsize=11)
        ax.set_xlabel(f"True ${q['label']}$")
        ax.set_xlim(*lim)
        ax.set_ylim(*lim)
        ax.set_aspect("equal")
        ax.grid(alpha=0.18)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel(f"Fitted ${q['label']}$")
    first.legend(loc="upper left", fontsize=9)
    if scatter is not None:
        fig.colorbar(scatter, ax=axes, label="Chimera QSO weight", pad=0.01)
    fig.savefig(path, dpi=110)
    fig.savefig(path.with_suffix(".pdf"))
    plt.close(fig)


def _workflow_url() -> str:
    server = os.environ.get("GITHUB_SERVER_URL")
    if not server:
        return ""
    return f"{server}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/{os.environ.get('GITHUB_RUN_ID', '')}"


def _cell(m, base, limit) -> str:
    """``RMS · outliers`` for one bin, with the change from main and a ❌ past a limit."""
    rms = f"{m['rms']:.2f}"
    out = f"{100 * m['outlier_fraction']:.0f}%"
    if base is not None:
        d_rms = m["rms"] - base["rms"]
        d_out = 100 * (m["outlier_fraction"] - base["outlier_fraction"])
        if abs(d_rms) >= 0.005:
            rms += f" ({d_rms:+.2f})"
        if abs(d_out) >= 0.5:
            out += f" ({d_out:+.0f})"
    if limit is not None:
        rms += "" if m["rms"] <= limit["max_rms"] else " ❌"
        out += "" if m["outlier_fraction"] <= limit["max_outlier_fraction"] else " ❌"
    return f"{rms} · {out}"


def _summary_table(metrics, baseline, thresholds) -> list[str]:
    labels = [m["label"] for m in metrics["log_stellar_mass"]]
    lines = ["| | " + " | ".join(labels) + " |", "|---|" + "---:|" * len(labels)]
    for name in metrics:
        base = (baseline or {}).get(name)
        cells = [_cell(m, base[i] if base else None, thresholds.get(name, {}).get(str(m["bin"])))
                 for i, m in enumerate(metrics[name])]
        lines.append(f"| {SHORT_TITLES[name]} | " + " | ".join(cells) + " |")
    return lines


def _detail_tables(metrics, thresholds) -> list[str]:
    lines = []
    for name, bins in metrics.items():
        q = QUANTITIES[name]
        lines += ["", f"**{q['title']}**" + (f" — {q['note']}" if q.get("note") else ""), "",
                  "| AGN luminosity bin | N | failed | median Δ | NMAD | RMS (limit) | outliers (limit) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for m in bins:
            t = thresholds.get(name, {}).get(str(m["bin"]), {})
            rms_limit = f" ({t['max_rms']:.3f})" if t else ""
            out_limit = f" ({100 * t['max_outlier_fraction']:.1f}%)" if t else ""
            lines.append(f"| {m['label']} | {m['n']} | {m.get('n_failed', 0)} | {m['median']:+.3f} | {m['nmad']:.3f} | "
                         f"{m['rms']:.3f}{rms_limit} | {100 * m['outlier_fraction']:.1f}%{out_limit} |")
    return lines


def _figures(title, metrics, base_url, plots):
    lines = ["", f"### {title}", "", "#### Recovery by injected AGN luminosity", "",
             f"![{title} recovery by luminosity]({base_url}/{SUMMARY_PLOT})"]
    lines += ["", "#### Fitted values versus reference values"]
    for key in metrics:
        q = QUANTITIES[key]
        lines += ["", f"**{q['title']}**", ""]
        if q["plot"] in plots:
            lines.append(f"![{title} — {q['title']}]({base_url}/{q['plot']})")
        else:
            lines.append("_Figure unavailable._")
    return lines


def render_report(runs, thresholds, *, sha, baseline=None, baseline_sha=None,
                  image_base_urls=None, plots=None, missing=()) -> tuple[str, list[str]]:
    """Markdown report for the photometry-only and (optionally) joint runs.

    ``runs`` and ``baseline`` map a run name (``photometry``, ``joint``) to its
    ``metrics.json`` contents; ``thresholds`` maps a run name to its limits.
    ``missing`` names expected runs that produced no metrics; each is a failure.
    """
    failures = [f"{RUN_TITLES[name]}: no results (the fit did not finish; see the workflow run)" for name in missing]
    failures += [f"{RUN_TITLES[name]}: {f}" for name, m in runs.items()
                 for f in check_metrics(_quantity_metrics(m), thresholds.get(name, {}))]
    status = "✅ passed" if not failures else "❌ failed"
    sizes = " · ".join(f"{RUN_TITLES[name].lower()}: {sum(b['n'] for b in m['log_stellar_mass'])} Chimeras "
                       f"in {m['elapsed_s'] / 60:.0f} min" for name, m in runs.items())
    sizes = " · ".join([sizes] * bool(sizes) + [f"{RUN_TITLES[name].lower()}: ❌ no results" for name in missing])
    versus = f" vs main `{baseline_sha}`" if baseline else ""
    lines = [
        f"## {COMMENT_MARKER}: {status}",
        "",
        f"`{sha}`{versus} · {sizes}",
        "",
        f"Each cell: RMS of MAP − truth [dex] · fraction of outliers (|Δ| > {OUTLIER_DEX} dex), in bins of injected "
        "AGN log luminosity [erg/s]"
        + ("; change from main in parentheses" if baseline else "")
        + "; ❌ marks a value past its limit. Failed fits (non-finite, or |Δ| > "
        f"{CATASTROPHIC_DEX:g} dex) count as outliers but are left out of the RMS.",
    ]
    for name, m in runs.items():
        lines += ["", f"**{RUN_TITLES[name]}**", ""] + _summary_table(
            _quantity_metrics(m), (baseline or {}).get(name), thresholds.get(name, {}))
    if failures:
        lines += ["", "**Failures**", ""] + [f"- {f}" for f in failures]
    for name, m in runs.items():
        metrics = _quantity_metrics(m)
        if (image_base_urls or {}).get(name):
            lines += _figures(RUN_TITLES[name], metrics, image_base_urls[name], (plots or {}).get(name, ()))
        else:
            lines += ["", f"### {RUN_TITLES[name]}"]
        lines += ["", "#### Limits and per-bin statistics"]
        if m.get("photometry_only"):
            lines += ["", "The same objects fitted with photometry only:", ""]
            lines += _summary_table(m["photometry_only"], None, {})
        lines += _detail_tables(metrics, thresholds.get(name, {}))
    url = _workflow_url()
    if url:
        lines += ["", f"[Workflow run]({url})"]
    return "\n".join(lines) + "\n", failures


def _quantity_metrics(metrics):
    # Metrics from before a quantity was added (e.g. main's baseline) simply lack it.
    return {name: metrics[name] for name in QUANTITIES if name in metrics}


def run(args) -> int:
    rows = load_sample(args.sample)
    if args.per_bin is not None:
        rng = np.random.default_rng(0)
        keep = []
        for b in sorted({r["luminosity_bin_index"] for r in rows}):
            idx = [i for i, r in enumerate(rows) if r["luminosity_bin_index"] == b]
            keep += sorted(rng.choice(idx, size=min(args.per_bin, len(idx)), replace=False).tolist())
        rows = [rows[i] for i in sorted(keep)]
    spectra = None
    if args.spectra:
        spectra = load_spectra(args.spectra)
        rows = [r for r in rows if r["id"] in spectra]
    if args.shard:
        # Contiguous in redshift, so each part compiles few spectroscopic line tables.
        k, n = (int(v) for v in args.shard.split("/"))
        if not 1 <= k <= n:
            raise SystemExit("--shard must be K/N with 1 <= K <= N.")
        rows = [rows[i] for i in np.array_split(np.argsort([r["redshift"] for r in rows], kind="stable"), n)[k - 1]]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[chimera] fitting {len(rows)} objects" + (" with spectra" if spectra else ""), flush=True)

    fit_kwargs = dict(dsps_ssp_fn=args.dsps_ssp_fn, chunk=args.chunk, steps=args.steps, learning_rate=args.learning_rate)
    results, elapsed = fit_sample(rows, spectra=spectra, **fit_kwargs)
    phot_results = None
    if spectra and args.compare_photometry:
        print(f"[chimera] fitting the same {len(rows)} objects with photometry only", flush=True)
        phot_results, _ = fit_sample(rows, **fit_kwargs)
    if args.shard:  # metrics and plots need every shard, see merge
        (out / "shard.json").write_text(json.dumps({"results": results, "photometry_only": phot_results,
                                                    "elapsed_s": elapsed, "sha": args.sha, "shard": args.shard}))
        return 0
    _write_run(out, results, phot_results, elapsed, args.sha, joint=bool(spectra))
    return 0


def merge(args) -> int:
    shards = [json.loads((Path(d) / "shard.json").read_text()) for d in args.shards]
    n = len(shards)
    if sorted(s["shard"] for s in shards) != sorted(f"{k}/{n}" for k in range(1, n + 1)):
        raise SystemExit(f"Incomplete or mixed shards: {[s['shard'] for s in shards]}")
    if len({s["sha"] for s in shards}) != 1:
        raise SystemExit("The shards come from different commits.")
    results = [r for s in shards for r in s["results"]]
    phot_results = [r for s in shards for r in s["photometry_only"] or []]
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_run(out, results, phot_results, max(s["elapsed_s"] for s in shards), shards[0]["sha"], joint=True)
    return 0


def _write_run(out, results, phot_results, elapsed, sha, *, joint=False) -> None:
    """Write the per-object results, the per-bin metrics and the fitted-vs-true plots of one run."""
    metrics = {name: compute_metrics(results, name) for name in QUANTITIES}
    comparison = None
    if phot_results:
        (out / "results_photometry_only.json").write_text(json.dumps(phot_results, indent=1))
        comparison = {name: compute_metrics(phot_results, name) for name in QUANTITIES}
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "metrics.json").write_text(json.dumps({**metrics, "elapsed_s": elapsed, "sha": sha,
                                                  **({"photometry_only": comparison} if comparison else {})}, indent=2))
    for name, q in QUANTITIES.items():
        plot_results(results, metrics[name], name, out / q["plot"])
    mode = "joint" if joint else "photometry"
    plot_summary(out, RUN_TITLES[mode], metrics, json.loads(DEFAULT_THRESHOLDS.read_text())[mode])


def report(args) -> int:
    def read(path):
        path = Path(path) / "metrics.json" if path else None
        return json.loads(path.read_text()) if path and path.is_file() else None

    expected = {name: path for name, path in (("photometry", args.photometry), ("joint", args.joint)) if path}
    runs = {name: read(path) for name, path in expected.items()}
    missing = [name for name, m in runs.items() if m is None]
    runs = {name: m for name, m in runs.items() if m is not None}
    baseline = {name: read(Path(args.baseline) / name) for name in runs} if args.baseline else None
    baseline = {name: m for name, m in (baseline or {}).items() if m is not None} or None
    thresholds = {k: v for k, v in json.loads(Path(args.thresholds).read_text()).items() if not k.startswith("_")}
    plots = {}
    for name, metrics in runs.items():
        out = Path(expected[name])
        plot_summary(out, RUN_TITLES[name], metrics, thresholds.get(name, {}), (baseline or {}).get(name))
        plots[name] = [q["plot"] for q in QUANTITIES.values() if (out / q["plot"]).is_file()]
    baseline_sha = next((m.get("sha", "?") for m in (baseline or {}).values()), None)
    image_base_urls = {name: f"{args.image_base_url}/{name}" for name in runs} if args.image_base_url else None
    text, failures = render_report(runs, thresholds, sha=args.sha, baseline=baseline, baseline_sha=baseline_sha,
                                   image_base_urls=image_base_urls, plots=plots, missing=missing)
    Path(args.output).write_text(text, encoding="utf-8")
    print(text)
    return 1 if failures else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-sample", help="Build the validation sample CSV from the Chimera FITS tables.")
    p.add_argument("--data-dir", required=True, help="Directory with chimeras-grahsp.fits and chimeras-fullinfo.fits.")
    p.add_argument("--cosmos2015-catalog", required=True, help="COSMOS2015 catalog with NUMBER and PHOTOZ (Laigle et al. 2016).")
    p.add_argument("--max-photoz-dz", type=float, default=0.15,
                   help="Keep hosts with |PHOTOZ - z_spec| / (1 + z_spec) below this.")
    p.add_argument("--max-qso-host-contamination", type=float, default=0.05,
                   help="Keep chimeras with QSO_host_contamination_dex below this (dex). "
                        "Requires the per-chimera contamination column; pass a negative value to skip.")
    p.add_argument("--output", default=str(DEFAULT_SAMPLE))
    p.add_argument("--per-bin", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=make_sample)

    p = sub.add_parser("run", help="Fit the sample and write metrics, plot and comment.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--dsps-ssp-fn", required=True)
    p.add_argument("--sample", default=str(DEFAULT_SAMPLE))
    p.add_argument("--per-bin", type=int, default=None, help="Random subset per luminosity bin (default: all).")
    p.add_argument("--chunk", type=int, default=32, help="Objects per compiled batch.")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--learning-rate", type=float, default=5e-3)
    p.add_argument("--sha", default="local")
    p.add_argument("--spectra", nargs="?", const=str(DEFAULT_SPECTRA), default=None,
                   help="Fit photometry + spectra jointly for the objects in this spectra file "
                        f"(default when given without a path: {DEFAULT_SPECTRA.name}).")
    p.add_argument("--compare-photometry", action="store_true",
                   help="With --spectra, also fit the same objects with photometry only and compare.")
    p.add_argument("--shard", default=None, metavar="K/N",
                   help="Fit only the K-th of N redshift-ordered parts; combine the parts with merge.")
    p.set_defaults(func=run)

    p = sub.add_parser("merge", help="Combine the output directories of all shards of a run.")
    p.add_argument("shards", nargs="+", help="Output directory of every shard.")
    p.add_argument("--output-dir", required=True)
    p.set_defaults(func=merge)

    p = sub.add_parser("report", help="Write the PR report and exit non-zero if a threshold fails.")
    p.add_argument("--photometry", help="Output directory of the photometry-only run.")
    p.add_argument("--joint", help="Output directory of the joint (photometry + spectra) run.")
    p.add_argument("--baseline", help="Directory with main's photometry/ and joint/ metrics.json, for the change from main.")
    p.add_argument("--thresholds", default=str(DEFAULT_THRESHOLDS))
    p.add_argument("--image-base-url", default=None, help="URL holding photometry/ and joint/ plot directories.")
    p.add_argument("--sha", default="local")
    p.add_argument("--output", default="output")
    p.set_defaults(func=report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
