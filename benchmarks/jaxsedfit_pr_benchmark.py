"""Gated base-vs-PR performance benchmark of the jaxsedfit photometric likelihood.

The benchmark times the jit-compiled value and gradient of the full photometric
log density of the fixed-redshift Fairall 9 tutorial fit (14 bands), the
function every optimizer and sampler step evaluates. With --chimera, also time
real photometric and joint fits on a matched four-object batch.

Subcommands
-----------
measure
    Measure wall time and peak process RSS in fresh processes using the chosen
    source tree. Record the log density at the prior medians (seed 0).
report
    Combine alternating base and PR ``measure`` records into a short Markdown
    comment and exit non-zero if a time or peak RSS gate fails.

The workflow alternates base and PR processes on one runner (base, PR, base,
PR, ...), so slow drifts of the machine affect both sides equally.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import statistics
import subprocess
import tempfile
import sys
import time
import traceback
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import NamedTuple

REPO_ROOT = Path(__file__).resolve().parents[1]
COMMENT_MARKER = "jaxsedfit PR benchmark"
# A slowdown fails the benchmark when it is larger than this fraction and larger than
# NOISE_SIGMA times the run-to-run scatter.
MAX_SLOWDOWN = 0.10
MAX_COMPILE_SLOWDOWN = 0.25
NOISE_SIGMA = 3.0


def build_fairall9_config(dsps_ssp_fn: str | Path):
    """The fixed-redshift Fairall 9 fit from the tutorials."""
    import numpyro.distributions as dist
    from astropy.table import Table
    from jaxsedfit.config import (AGNConfig, FilterSet, FitConfig, GalaxyConfig,
                                  InferenceConfig, LikelihoodConfig, Observation, PhotometryData, PriorConfig)
    try:
        from jaxsedfit.data.filters import load_filter_curves
    except ModuleNotFoundError:
        from jaxsedfit.filters import load_filter_curves

    phot = Table.read(REPO_ROOT / "notebooks" / "data" / "fairall9_vizier_photometry.ecsv")
    filters = [str(name) for name in phot["grahsp_filter"]]
    return FitConfig(
        observation=Observation(object_id="Fairall 9 benchmark", redshift=float(phot.meta["redshift"])),
        photometry=PhotometryData(
            filter_names=filters,
            fluxes=[float(x) for x in phot["flux_mjy"]],
            errors=[float(x) for x in phot["err_mjy"]],
            psf_fwhm_arcsec=[float(x) for x in phot["psf_fwhm_arcsec"]],
        ),
        filters=FilterSet(curves=load_filter_curves(filters)),
        galaxy=GalaxyConfig(dsps_ssp_fn=str(dsps_ssp_fn)),
        agn=AGNConfig(agn_type=1),
        likelihood=LikelihoodConfig(use_host_capture_model=False),
        inference=InferenceConfig(seed=0),
        prior_config=PriorConfig(
            stellar_mass=dist.Normal(10.5, 1.0),
            host={"ebv_gal": dist.HalfNormal(0.15)},
            agn={"ebv_agn": dist.HalfNormal(0.15)},
        ),
    )


def _peak_mib():
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Darwin reports bytes. Linux CI reports KiB.
    return rss / (1024 ** 2 if sys.platform == "darwin" else 1024)


def _fairall(args):
    import jax
    from numpyro import handlers
    from numpyro.infer import init_to_median
    from numpyro.infer.util import log_density
    # The benchmark also runs against base revisions with flat module paths.
    try:
        from jaxsedfit.fitting.core import JAXSEDFit
        from jaxsedfit.model.sed import grahsp_photometric_model
    except ModuleNotFoundError:
        from jaxsedfit.core import JAXSEDFit
        from jaxsedfit.model import grahsp_photometric_model


    fitter = JAXSEDFit(build_fairall9_config(args.dsps_ssp_fn))
    model = partial(grahsp_photometric_model, fitter.context, include_components=False)
    trace = handlers.trace(
        handlers.substitute(handlers.seed(model, 0), substitute_fn=lambda site: init_to_median(site, num_samples=15))
    ).get_trace()
    params = {name: site["value"] for name, site in trace.items() if site["type"] == "sample" and not site["is_observed"]}
    value_and_grad = jax.jit(jax.value_and_grad(lambda p: log_density(model, (), {}, p)[0]))

    start = time.perf_counter()
    value, _ = jax.block_until_ready(value_and_grad(params))
    compile_s = time.perf_counter() - start
    trial_ms = []
    for _ in range(args.trials):
        start = time.perf_counter()
        for _ in range(args.repeats):
            out = value_and_grad(params)
        jax.block_until_ready(out)
        trial_ms.append(1.0e3 * (time.perf_counter() - start) / args.repeats)

    return {
        "compile_s": compile_s,
        "ms_per_eval": statistics.median(trial_ms),
        "trial_ms": trial_ms,
        "log_density": float(value),
        "jax": jax.__version__,
    }


def fit_chimera(ssp, mode):
    """One spectrum-bearing Chimera per luminosity bin, same IDs for both modes."""
    import chimera_validation as chimera

    spectra = chimera.load_spectra(chimera.DEFAULT_SPECTRA)
    available = [r for r in chimera.load_sample(chimera.DEFAULT_SAMPLE) if r["id"] in spectra]
    rows = [next(r for r in available if r["luminosity_bin_index"] == i)
            for i in range(len(chimera.LUMINOSITY_BIN_EDGES) - 1)]
    record = {"ids": [r["id"] for r in rows], "steps": 2000, "learning_rate": 0.005}
    data = spectra if mode == "joint" else None
    start = time.perf_counter()
    results, _ = chimera.fit_sample(rows, dsps_ssp_fn=ssp, chunk=len(rows), steps=record["steps"],
                                    learning_rate=record["learning_rate"], spectra=data)
    elapsed = time.perf_counter() - start
    if [r["id"] for r in results] != record["ids"]:
        raise ValueError(f"Incomplete {mode} batch")
    # Reject nonfinite MAP losses, fitted quantities and Laplace quantiles.
    json.dumps(results, allow_nan=False)
    record[mode] = {"seconds": elapsed}
    print(f"{mode}: {elapsed:.2f} s", flush=True)
    return record


FIT_MODES = {"photometry": "Photometry only", "joint": "Photometry + spectra"}


def _worker(args):
    row = _fairall(args) if args.case == "fairall" else fit_chimera(args.dsps_ssp_fn, args.case)
    stats = row if args.case == "fairall" else row[args.case]
    stats["peak_mib"] = _peak_mib()
    print(f"{args.case} pid={os.getpid()} peak={stats['peak_mib']:.2f} MiB", flush=True)
    Path(args.output).write_text(json.dumps(row, allow_nan=False))
    return 0


def measure(args):
    # Keep the coordinator free of JAX imports and device buffers. Each child
    # inherits exactly this side's PYTHONPATH and exits before the next starts.
    with tempfile.TemporaryDirectory() as tmp:
        def run(case):
            path = Path(tmp) / f"{case}.json"
            subprocess.run([sys.executable, __file__, "_worker", case, "--output", str(path),
                            "--dsps-ssp-fn", str(args.dsps_ssp_fn), "--trials", str(args.trials),
                            "--repeats", str(args.repeats)], check=True)
            return json.loads(path.read_text())

        record = dict(label=args.label, sha=args.sha, **run("fairall"))
        if args.chimera:
            phot, joint = (run(mode) for mode in FIT_MODES)
            if any(phot[k] != joint[k] for k in ("ids", "steps", "learning_rate")):
                raise ValueError("Different Chimera inputs")
            record["chimera"] = dict(phot, joint=joint["joint"])
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps({k: v for k, v in record.items() if k != "chimera"}))
    return 0


def _fit_pairs(base, pr):
    """Match by alternating process position, including microbenchmark-only runs."""
    if len(base) != len(pr):
        raise ValueError("Unpaired runs")
    pairs = []
    for left, right in zip(base, pr):
        if "chimera" not in left and "chimera" not in right:
            continue
        if "chimera" not in left or "chimera" not in right:
            raise ValueError("Unpaired Chimera measurements")
        pairs.append((left["chimera"], right["chimera"]))
    if not pairs:
        return []
    first = pairs[0][0]
    if len(first["ids"]) != 4 or len(set(first["ids"])) != 4:
        raise ValueError("Expected four distinct Chimera inputs")
    for pair in pairs:
        for fit in pair:
            if any(fit[k] != first[k] for k in ("ids", "steps", "learning_rate")):
                raise ValueError("Different Chimera inputs")
            for mode in FIT_MODES:
                seconds = fit[mode]["seconds"]
                if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError(f"Invalid {mode} timing")
    return pairs


class Measurement(NamedTuple):
    title: str
    unit: str
    left: tuple
    right: tuple
    base: Decimal
    pr: Decimal
    warning: Decimal
    limit: Decimal
    status: str

    @property
    def change(self):
        return self.pr / self.base - 1

    @property
    def inclusive(self):
        return self.unit == "MiB" or self.title in FIT_MODES.values()

    @property
    def message(self):
        return (f"{self.title} median {self.base:.3f} → {self.pr:.3f} {self.unit} ({self.change:+.2%}). "
                f"Warn above {self.warning:.3f}, fail {'at' if self.inclusive else 'above'} "
                f"{self.limit:.3f} {self.unit}.")


def _measurements(base, pr, pairs):
    """Share one decision across the plot, comment and CI annotations."""
    limit_ms, limit_s, _ = _gate_limits(base, pr)

    def compare(title, unit, left, right, fairall_limit=None):
        if any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in left + right):
            raise ValueError(f"Invalid {title} measurement ({unit})")
        # Decimal medians keep the strict 10% and inclusive 20% boundaries exact.
        before, after = (statistics.median(Decimal(str(t)) for t in side) for side in (left, right))
        warning = before * Decimal("1.10")
        if fairall_limit is None:
            limit = before * Decimal("1.20")
            failed = after >= limit
        else:
            limit = Decimal(str(fairall_limit))
            failed = statistics.median(right) > fairall_limit
        status = "FAIL" if failed else "Warning" if after > warning else "Pass"
        return Measurement(title, unit, left, right, before, after, warning, limit, status)

    for title, key, unit, limit in (("value + gradient", "ms_per_eval", "ms", limit_ms),
                                    ("compile", "compile_s", "s", limit_s)):
        left, right = (tuple(r[key] for r in side) for side in (base, pr))
        yield compare(title, unit, left, right, limit)
    if pairs:
        for mode, title in FIT_MODES.items():
            left, right = zip(*[(a[mode]["seconds"], b[mode]["seconds"]) for a, b in pairs])
            yield compare(title, "s", left, right)
    left, right = (tuple(r.get("peak_mib") for r in side) for side in (base, pr))
    yield compare("Fairall 9 RSS", "MiB", left, right)
    if pairs:
        for mode, title in FIT_MODES.items():
            left, right = zip(*[(a[mode].get("peak_mib"), b[mode].get("peak_mib")) for a, b in pairs])
            yield compare(f"{title} RSS", "MiB", left, right)


def _plot_timings(base, pr, pairs, directory):
    import matplotlib.pyplot as plt
    import numpy as np
    from jaxsedfit.plotting.style import use_style

    with use_style():
        fig = plt.figure(figsize=(13, 8), layout="constrained")
        grid = fig.add_gridspec(3, 6)
        axes = [fig.add_subplot(grid[i, j:j + 3]) for i in range(2) for j in (0, 3)]
        axes.extend(fig.add_subplot(grid[2, j:j + 2]) for j in (0, 2, 4))
        for ax, row in zip(axes, _measurements(base, pr, pairs)):
            unit, left, right = row.unit, row.left, row.right
            title = row.title.replace("Photometry + spectra RSS", "Joint RSS").replace(
                "Photometry only RSS", "Photometry RSS")
            color = {"Pass": "#246449", "FAIL": "#A51C36", "Warning": "#9A5300"}[row.status]
            limit, warning = float(row.limit), float(row.warning)
            digits = {"ms": 3, "s": 2, "MiB": 1}[unit]
            for i, (values, bar_color) in enumerate(((left, "#27618B"), (right, color))):
                median = statistics.median(values)
                ax.barh(i, median, height=0.54, color=bar_color, alpha=0.76)
                offsets = np.linspace(-0.15, 0.15, len(values)) if len(values) > 1 else [0]
                ax.scatter(values, i + np.asarray(offsets), s=42, color=bar_color, edgecolors="white", zorder=3)
                ax.text(0.96, i, f"{median:.{digits}f}",
                        transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=13)
            ax.set(yticks=[0, 1], yticklabels=["Base", "PR"], ylim=(1.6, -0.6),
                   xlim=(0, (1.6 if unit == "MiB" else 1.34) * max(*left, *right, limit)))
            ax.set_title(title[0].upper() + title[1:], loc="left", fontsize=13 if unit == "MiB" else 16)
            ax.axvline(limit, color="#9C1837", ls="--", lw=2)
            if row.inclusive or not math.isclose(warning, limit):
                ax.axvline(warning, color="#AC6600", ls=":", lw=2)
            ax.set_title(f"{row.status}  {row.change:+.1%}", loc="right", fontsize=13, color=color, weight="bold")
            ax.set_xlabel("Peak RSS (MiB)" if unit == "MiB" else f"Wall time ({unit})", fontsize=13)
        fig.suptitle("Fairall 9 and CHIMERA   ·   Bars show medians, dots show runs", weight="bold")
        fig.supxlabel("Dotted line = warning limit     /     Dashed line = failure limit", fontsize=14)
        for ext in ("png", "pdf"):
            fig.savefig(directory / f"timings.{ext}")
        plt.close(fig)


def _summary(records, key):
    values = [r[key] for r in records]
    if not values or any(type(t) not in (int, float) or not math.isfinite(t) or t <= 0 for t in values):
        raise ValueError(f"Invalid {key} timings")
    median = statistics.median(values)
    # Scaled median absolute deviation: a robust run-to-run standard deviation.
    mad = 1.4826 * statistics.median([abs(v - median) for v in values]) if len(values) > 1 else 0.0
    return median, mad


def _gate_limits(base, pr):
    base_ms, base_mad = _summary(base, "ms_per_eval")
    _, pr_mad = _summary(pr, "ms_per_eval")
    n = min(len(base), len(pr))
    # Uncertainty of the difference of the two medians (each from n runs).
    noise_ms = (1.2533 * (base_mad**2 + pr_mad**2) ** 0.5 / n**0.5) if n > 1 else 0.0
    limit_ms = base_ms + max(MAX_SLOWDOWN * base_ms, NOISE_SIGMA * noise_ms)
    _summary(pr, "compile_s")
    limit_s = _summary(base, "compile_s")[0] * (1 + MAX_COMPILE_SLOWDOWN)
    return limit_ms, limit_s, noise_ms


def render_report(base, pr) -> tuple[str, list[str]]:
    pairs = _fit_pairs(base, pr)
    rows = list(_measurements(base, pr, pairs))
    # Compare relative changes within each category. A decrease is an improvement.
    worst_time = max((r for r in rows if r.unit != "MiB"), key=lambda r: r.change)
    worst_memory = max((r for r in rows if r.unit == "MiB"), key=lambda r: r.change)
    failures = [r.message for r in rows if r.status == "FAIL"]
    warnings = [r.message for r in rows if r.status == "Warning"]
    noise_ms = _gate_limits(base, pr)[2]
    n = min(len(base), len(pr))
    base_logp, pr_logp = base[0]["log_density"], pr[0]["log_density"]
    logp_change = "unchanged" if abs(pr_logp - base_logp) <= 1e-6 * max(1.0, abs(base_logp)) else f"{pr_logp - base_logp:+.4g}"
    headline = "❌ limits exceeded" if failures else "⚠️ warnings" if warnings else "✅ gates passed"
    lines = [
        f"### {COMMENT_MARKER}: {headline}",
        "",
        f"**Worst change vs base** · **Time** {worst_time.change:+.2%} ({worst_time.title}) · "
        f"**Peak RSS** {worst_memory.change:+.2%} ({worst_memory.title.removesuffix(' RSS')})",
        "",
        "| Benchmark | Base median | PR median | Change | Result |",
        "|---|---:|---:|---:|---|",
    ]
    icons = {"Pass": "✅", "Warning": "⚠️", "FAIL": "❌"}
    for row in rows:
        digits = 3 if row.unit == "ms" else 2
        lines.append(f"| {row.title} | {row.base:.{digits}f} {row.unit} | {row.pr:.{digits}f} {row.unit} | "
                     f"{row.change:+.2%} | {icons[row.status]} **{row.status}** |")

    runs = f"Fairall 9 × {n}"
    if pairs:
        runs += f" · CHIMERA × {len(pairs)} per mode ({len(pairs[0][0]['ids'])} matched objects)"
    lines += [
        "",
        "Lower is better. **Warn > +10%** for all measurements. **Fail ≥ +20%** for CHIMERA fits and all peak RSS values. "
        f"Fairall 9 fails if compile time rises by more than {MAX_COMPILE_SLOWDOWN:.0%} "
        f"or value + gradient time increases by more than {MAX_SLOWDOWN:.0%} "
        f"and exceeds the {NOISE_SIGMA:.0f}σ noise threshold.",
        "",
        f"`{base[0]['sha'][:7]}` → `{pr[0]['sha'][:7]}` · Runs per side · {runs}  ",
        f"Fixed-point log density {base_logp:.6g} → {pr_logp:.6g} ({logp_change}).",
        "",
    ]
    if pairs:
        lines += ["<!-- timings.png -->", ""]
    lines += [
        "<details><summary>Measurement details</summary>", "",
        "Base and PR runs alternate on one runner. Each case starts a fresh process. Peak resident memory "
        "includes imports, setup and native JAX CPU buffers.",
        "",
        "Fairall 9 measures compilation and evaluation of the JIT-compiled photometric log density and gradient. "
        f"Estimated run-to-run uncertainty in the difference of medians is {noise_ms:.3f} ms "
        f"({noise_ms / float(rows[0].base):.1%} of base). The failure limit is {rows[0].limit:.3f} ms. "
        "A changed log density can indicate a model change and does not affect the check.",
    ]
    if pairs:
        lines += [
            "",
            f"CHIMERA times include setup, compilation, MAP fitting ({pairs[0][0]['steps']:,} steps), "
            "Laplace draws and posterior summaries. Both modes use the same objects.",
        ]
    lines += ["", "</details>"]
    server = os.environ.get("GITHUB_SERVER_URL")
    if server:
        lines += ["", f"[Workflow run]({server}/{os.environ.get('GITHUB_REPOSITORY', '')}/actions/runs/"
                      f"{os.environ.get('GITHUB_RUN_ID', '')})"]
    return "\n".join(lines) + "\n", failures


def report(args) -> int:
    def load(pattern):
        return [json.loads(Path(p).read_text()) for p in sorted(glob.glob(pattern))]

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        base, pr = load(args.base), load(args.pr)
        if not base or not pr:
            raise ValueError("Missing base or PR measurements")
        pairs = _fit_pairs(base, pr)
        if any(not math.isfinite(r["log_density"]) for r in base + pr):
            raise ValueError("Nonfinite log density")
        if args.require_fit_pairs and len(pairs) != args.require_fit_pairs:
            raise ValueError(f"Expected {args.require_fit_pairs} matched CHIMERA pairs, got {len(pairs)}")
        text, failures = render_report(base, pr)
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        output.write_text(f"### {COMMENT_MARKER}: ❌ invalid measurements\n\n{exc}\n", encoding="utf-8")
        print(f"::error::Invalid benchmark measurements: {exc}")
        return 1
    output.write_text(text, encoding="utf-8")
    for row in _measurements(base, pr, pairs):
        if row.status != "Pass":
            level = "error" if row.status == "FAIL" else "warning"
            print(f"::{level}::{row.message}")
    if pairs:
        try:
            _plot_timings(base, pr, pairs, output.parent)
        except Exception:
            traceback.print_exc()
            print("::error::Benchmark figure rendering failed")
            text = (f"### {COMMENT_MARKER}: ❌ figure rendering failed\n\n"
                    "See the workflow log. The measurements are shown below.\n" + text.split("\n", 1)[1])
            output.write_text(text, encoding="utf-8")
            return 1
    print(text)
    return 1 if failures else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", required=True)
    common.add_argument("--dsps-ssp-fn", default=str(REPO_ROOT / "tempdata.h5"))
    common.add_argument("--repeats", type=int, default=200, help="Evaluations per timing trial.")
    common.add_argument("--trials", type=int, default=5)
    worker = sub.add_parser("_worker", parents=[common], help="Measure one isolated case.")
    worker.add_argument("case", choices=["fairall", *FIT_MODES])
    worker.set_defaults(func=_worker)
    p = sub.add_parser("measure", parents=[common], help="Measure time and peak RSS in fresh processes.")
    p.add_argument("--label", default="local")
    p.add_argument("--sha", default=os.getenv("GITHUB_SHA", "local"))
    p.add_argument("--chimera", action="store_true")
    p.set_defaults(func=measure)

    p = sub.add_parser("report", help="Write the PR comment; exit non-zero past the limits.")
    p.add_argument("--require-fit-pairs", type=int, default=0, help="Reject missing CHIMERA timing pairs.")
    p.add_argument("--base", required=True, help="Glob of base measure records.")
    p.add_argument("--pr", required=True, help="Glob of PR measure records.")
    p.add_argument("--output", required=True)
    p.set_defaults(func=report)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
