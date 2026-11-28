"""Recover stellar mass and SFR from CIGALE v2025.1 mock photometry with jaxsedfit.

The mocks are CIGALE ``sfhdelayed`` + ``bc03`` (Chabrier IMF, Z = 0.02) +
``dustatt_modified_starburst`` + ``redshifting`` galaxies with known
``stellar.m_star`` and ``sfh.sfr``. There is no nebular emission, dust emission
or AGN. Fitting the mocks twice separates two questions.

* With the CIGALE BC03 SSPs exported by ``tools/export_cigale_bc03_ssp.py``, the
  physics matches CIGALE, so any bias comes from jaxsedfit's own code, priors and
  likelihood.
* With the public DSPS FSPS file used in production fits (Kroupa IMF), the bias
  also includes the FSPS versus BC03 stellar-population systematic.

Subcommands
-----------
make-mocks
    Generate ``data/cigale_mock_sample.csv`` and ``data/cigale_mock_filters.npz``
    (CIGALE's own transmission curves). Needs CIGALE v2025.1 importable with its
    filter and BC03 databases built. Only needed when the mock design changes.
run
    Fit the mocks with batched MAP + Laplace and write ``results.json``,
    ``metrics.json`` and ``cigale_mock_residuals.pdf``.
compare
    Plot the residuals of two runs side by side (``cigale_mock_bc03_vs_fsps.pdf``).

Example::

    PYTHONPATH=/path/to/cigale-v2025.1 python tools/export_cigale_bc03_ssp.py --output bc03_chabrier_cigale.h5
    python benchmarks/cigale_mock_recovery.py run --dsps-ssp-fn bc03_chabrier_cigale.h5 --output-dir /tmp/mocks-bc03
    python benchmarks/cigale_mock_recovery.py run --dsps-ssp-fn tempdata.h5 --output-dir /tmp/mocks-fsps
    python benchmarks/cigale_mock_recovery.py compare --runs /tmp/mocks-bc03 /tmp/mocks-fsps \\
        --labels "BC03 (matched)" "FSPS (production)" --output /tmp/cigale_mock_bc03_vs_fsps.pdf
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_SAMPLE = HERE / "data" / "cigale_mock_sample.csv"
DEFAULT_FILTERS = HERE / "data" / "cigale_mock_filters.npz"
FILTERS = [
    "galex.NUV",
    "sloan.sdss.u",
    "sloan.sdss.g",
    "sloan.sdss.r",
    "sloan.sdss.i",
    "sloan.sdss.z",
    "2mass.J",
    "2mass.H",
    "2mass.Ks",
    "spitzer.irac.I1",
]
# CIGALE v2025.1 computes distances and ages with astropy's Planck18.
PLANCK18_H0 = 67.66
PLANCK18_OM0 = 0.30966
BC03_METALLICITY = 0.02
SNR = 20.0
SFR_MIN_LOG_SSFR = -11.0
OUTLIER_DEX = 0.3
QUANTITIES = {
    "log_stellar_mass": dict(site="log_stellar_mass", label=r"\log_{10}(M_\star/M_\odot)",
                             delta=r"$\Delta\log M_\star$ (dex)"),
    "log_sfr": dict(site="log_sfr_fit", label=r"\log_{10}({\rm SFR}/M_\odot\,{\rm yr}^{-1})",
                    delta=r"$\Delta\log {\rm SFR}$ (dex)"),
}


# --------------------------------------------------------------------------- #
# Mocks (CIGALE environment)
# --------------------------------------------------------------------------- #
def make_mocks(args) -> int:
    from pcigale.data import SimpleDatabase
    from pcigale.sed import SED
    from pcigale.sed_modules import get_module
    from pcigale.utils.cosmology import age as universe_age_myr

    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(args.n):
        redshift = float(rng.uniform(0.05, 0.8))
        max_age = min(10000.0, universe_age_myr(redshift) - 50.0)
        age_myr = int(round(10.0 ** rng.uniform(np.log10(200.0), np.log10(max_age))))
        tau_myr = float(10.0 ** rng.uniform(2.0, 4.0))
        # Half the mocks are dust free; the rest have a Calzetti screen with a Milky-Way
        # strength bump and no slope change (delta = 0), which jaxsedfit's noll2009 curve
        # also contains.
        ebv = 0.0 if i % 2 == 0 else float(rng.uniform(0.05, 0.5))
        log_mstar = float(rng.uniform(9.0, 11.5))

        sed = SED()
        get_module("sfhdelayed", tau_main=tau_myr, age_main=age_myr, tau_burst=50.0, age_burst=20, f_burst=0.0,
                   sfr_A=1.0, normalise=True).process(sed)
        get_module("bc03", imf=1, metallicity=BC03_METALLICITY, separation_age=10).process(sed)
        get_module("dustatt_modified_starburst", E_BV_lines=ebv, E_BV_factor=1.0, uv_bump_wavelength=217.5,
                   uv_bump_width=35.0, uv_bump_amplitude=0.85, powerlaw_slope=0.0, Ext_law_emission_lines=1,
                   Rv=3.1, filters="galex.NUV").process(sed)
        get_module("redshifting", redshift=redshift).process(sed)

        formed = 10.0**log_mstar / sed.info["stellar.m_star"]  # per 1 Msun formed -> target surviving mass
        row = {
            "id": f"mock{i:04d}",
            "redshift": redshift,
            "age_myr": age_myr,
            "tau_myr": tau_myr,
            "ebv": ebv,
            "log_stellar_mass_truth": log_mstar,
            "log_sfr_truth": float(np.log10(sed.info["sfh.sfr"] * formed)),
            "log_sfr100_truth": float(np.log10(sed.info["sfh.sfr100Myrs"] * formed)),
        }
        for name in FILTERS:
            flux = float(sed.compute_fnu(name)) * formed
            err = flux / SNR
            row[f"{name}_true"] = flux
            row[name] = flux + err * float(rng.standard_normal())
            row[f"{name}_err"] = err
        rows.append(row)

    args.sample.parent.mkdir(parents=True, exist_ok=True)
    with args.sample.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    curves = {}
    with SimpleDatabase("filters") as db:
        for name in FILTERS:
            f = db.get(name=name)
            curves[f"{name}_wave_a"] = 10.0 * np.asarray(f.wl, dtype=float)
            curves[f"{name}_transmission"] = np.asarray(f.tr, dtype=float)
    np.savez_compressed(args.filters, **curves)
    print(f"wrote {len(rows)} mocks to {args.sample} and filters to {args.filters}")
    return 0


# --------------------------------------------------------------------------- #
# Fit
# --------------------------------------------------------------------------- #
def load_sample(path: Path) -> list[dict]:
    with Path(path).open() as fh:
        rows = list(csv.DictReader(fh))
    return [{k: (v if k == "id" else float(v)) for k, v in r.items()} for r in rows]


def _configs(rows, filters_path, dsps_ssp_fn, steps, learning_rate):
    import numpyro.distributions as dist

    from jaxsedfit.config import (AGNConfig, FilterCurve, FilterSet, FitConfig, GalaxyConfig, NebularConfig,
                                  Observation, PhotometryData)

    with np.load(filters_path) as data:
        filters = FilterSet(curves=[FilterCurve(name=name, wave=data[f"{name}_wave_a"],
                                                transmission=data[f"{name}_transmission"]) for name in FILTERS])
    configs = []
    for row in rows:
        cfg = FitConfig(
            observation=Observation(object_id=row["id"], redshift=row["redshift"], apply_mw_deredden=False),
            photometry=PhotometryData(filter_names=list(FILTERS), fluxes=[row[n] for n in FILTERS],
                                      errors=[row[f"{n}_err"] for n in FILTERS], is_upper_limit=[False] * len(FILTERS)),
            filters=filters,
            galaxy=GalaxyConfig(dsps_ssp_fn=str(dsps_ssp_fn), stellar_metallicity=BC03_METALLICITY,
                                attenuation_curve="noll2009", use_energy_balance=False,
                                cosmology_h0=PLANCK18_H0, cosmology_om0=PLANCK18_OM0),
            nebular=NebularConfig(enabled=False),
            agn=AGNConfig(fit_agn=False),
        )
        cfg.prior_config.stellar_mass = dist.Uniform(6.0, 13.0)
        cfg.inference.map_steps = steps
        cfg.inference.learning_rate = learning_rate
        cfg.inference.num_samples = 400
        configs.append(cfg)
    return configs


def fit_sample(rows, *, filters_path, dsps_ssp_fn, chunk, steps, learning_rate):
    from jaxsedfit import fit_batch

    t0 = time.time()
    batch = fit_batch(_configs(rows, filters_path, dsps_ssp_fn, steps, learning_rate), method="laplace",
                      chunk_size=chunk, derived_sites=["log_sfr_fit"])
    results = []
    for row, draws, map_values, diag in zip(rows, batch.samples, batch.map_values, batch.diagnostics):
        result = {k: row[k] for k in ("id", "redshift", "age_myr", "tau_myr", "ebv")}
        result["log_ssfr_truth"] = row["log_sfr_truth"] - row["log_stellar_mass_truth"]
        for name, q in QUANTITIES.items():
            p16, p84 = np.percentile(np.asarray(draws[q["site"]]), [16.0, 84.0])
            result.update({f"{name}_truth": row[f"{name}_truth"], f"{name}_fit": float(map_values[q["site"]]),
                           f"{name}_p16": float(p16), f"{name}_p84": float(p84)})
        result["ebv_fit"] = float(map_values["ebv_gal"]) if "ebv_gal" in map_values else float("nan")
        result.update({"map_loss": diag["loss"], "hessian_min_eig": diag["hessian_min_eigenvalue"]})
        results.append(result)
    return results, time.time() - t0


# --------------------------------------------------------------------------- #
# Metrics and plots
# --------------------------------------------------------------------------- #
def _stats(resid) -> dict:
    resid = np.asarray(resid, dtype=float)
    resid = resid[np.isfinite(resid)]
    if resid.size == 0:
        return {"n": 0}
    med = float(np.median(resid))
    return {
        "n": int(resid.size),
        "median": med,
        "nmad": float(1.4826 * np.median(np.abs(resid - med))),
        "rms": float(np.sqrt(np.mean(resid**2))),
        "outlier_fraction": float(np.mean(np.abs(resid) > OUTLIER_DEX)),
    }


def compute_metrics(results) -> dict:
    subsets = {
        "all": lambda r: True,
        "dust_free": lambda r: r["ebv"] == 0.0,
        "dusty": lambda r: r["ebv"] > 0.0,
    }
    metrics = {}
    for name in QUANTITIES:
        for label, keep in subsets.items():
            sel = [r for r in results if keep(r)]
            if name == "log_sfr":
                sel = [r for r in sel if r["log_ssfr_truth"] > SFR_MIN_LOG_SSFR]
            metrics[f"{name}/{label}"] = _stats([r[f"{name}_fit"] - r[f"{name}_truth"] for r in sel])
    return metrics


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from jaxsedfit.plotting.style import style_path

    plt.style.use(style_path())
    return plt


def _residual_panel(ax, results, name, *, show_colorbar_target=None):
    q = QUANTITIES[name]
    truth = np.array([r[f"{name}_truth"] for r in results])
    resid = np.array([r[f"{name}_fit"] for r in results]) - truth
    lo = np.array([r[f"{name}_p16"] for r in results]) - truth
    hi = np.array([r[f"{name}_p84"] for r in results]) - truth
    log_age = np.log10(np.array([r["age_myr"] for r in results]) / 1.0e3)
    dusty = np.array([r["ebv"] > 0.0 for r in results])
    scored = np.ones_like(dusty) if name != "log_sfr" else np.array(
        [r["log_ssfr_truth"] > SFR_MIN_LOG_SSFR for r in results])
    ylim = 1.0
    shown = np.clip(resid, -0.97 * ylim, 0.97 * ylim)
    yerr = np.clip(np.vstack([resid - lo, hi - resid]), 0.0, None)
    ax.errorbar(truth, shown, yerr=yerr, fmt="none", ecolor="0.6", elinewidth=0.7, alpha=0.5, zorder=1)
    scatter = None
    for subset, marker in ((scored & ~dusty, "o"), (scored & dusty, "s")):
        scatter = ax.scatter(truth[subset], shown[subset], c=log_age[subset], cmap="viridis", vmin=-0.7, vmax=1.0,
                             marker=marker, s=26, edgecolor="black", linewidth=0.3, zorder=2)
    if not scored.all():
        ax.scatter(truth[~scored], shown[~scored], s=22, facecolor="none", edgecolor="0.5", linewidth=0.6, zorder=1.5)
    ax.axhline(0.0, color="black", lw=1.0, ls="--", zorder=0)
    for y in (OUTLIER_DEX, -OUTLIER_DEX):
        ax.axhline(y, color="0.6", lw=0.8, ls=":", zorder=0)
    if not scored.all():
        # Quenched mocks reach true log SFR of about -30; show the scored range only.
        ax.set_xlim(truth[scored].min() - 0.3, truth[scored].max() + 0.3)
    stats = _stats(resid[scored])
    ax.text(0.03, 0.04, f"median {stats['median']:+.3f}, NMAD {stats['nmad']:.3f} dex", transform=ax.transAxes,
            fontsize=9)
    ax.set_ylim(-ylim, ylim)
    ax.set_xlabel(f"True ${q['label']}$")
    ax.set_ylabel(q["delta"])
    return scatter


def plot_runs(runs, labels, path: Path) -> None:
    plt = _style()
    fig, axes = plt.subplots(len(QUANTITIES), len(runs), figsize=(5.0 * len(runs), 7.4), squeeze=False,
                             constrained_layout=True)
    scatter = None
    for col, (results, label) in enumerate(zip(runs, labels)):
        for row, name in enumerate(QUANTITIES):
            scatter = _residual_panel(axes[row, col], results, name)
        axes[0, col].set_title(label, fontsize=11)
    if scatter is not None:
        fig.colorbar(scatter, ax=axes, label=r"True $\log_{10}$(SFH age/Gyr)", pad=0.01)
    fig.savefig(path)
    plt.close(fig)


def run(args) -> int:
    rows = load_sample(args.sample)
    if args.limit:
        rows = rows[: args.limit]
    results, seconds = fit_sample(rows, filters_path=args.filters, dsps_ssp_fn=args.dsps_ssp_fn, chunk=args.chunk,
                                  steps=args.steps, learning_rate=args.learning_rate)
    metrics = compute_metrics(results)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=1))
    (out / "metrics.json").write_text(json.dumps({"dsps_ssp_fn": str(args.dsps_ssp_fn), "seconds": seconds,
                                                  "metrics": metrics}, indent=1))
    plot_runs([results], [Path(args.dsps_ssp_fn).name], out / "cigale_mock_residuals.pdf")
    for key, m in metrics.items():
        if m.get("n"):
            print(f"{key:28s} N={m['n']:4d} median={m['median']:+.3f} NMAD={m['nmad']:.3f} RMS={m['rms']:.3f} "
                  f"out={100 * m['outlier_fraction']:.1f}%")
    print(f"{len(results)} fits in {seconds / 60:.1f} min")
    return 0


def compare(args) -> int:
    runs = [json.loads((Path(d) / "results.json").read_text()) for d in args.runs]
    plot_runs(runs, args.labels or [Path(d).name for d in args.runs], Path(args.output))
    print(f"wrote {args.output}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("make-mocks")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--seed", type=int, default=20261128)
    p.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    p.add_argument("--filters", type=Path, default=DEFAULT_FILTERS)
    p.set_defaults(func=make_mocks)
    p = sub.add_parser("run")
    p.add_argument("--dsps-ssp-fn", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--sample", type=Path, default=DEFAULT_SAMPLE)
    p.add_argument("--filters", type=Path, default=DEFAULT_FILTERS)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--chunk", type=int, default=32)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--learning-rate", type=float, default=0.02)
    p.set_defaults(func=run)
    p = sub.add_parser("compare")
    p.add_argument("--runs", nargs="+", required=True)
    p.add_argument("--labels", nargs="+")
    p.add_argument("--output", required=True)
    p.set_defaults(func=compare)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
