"""Exercise the validation plot without fitting or loading a catalogue."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "chimera_validation", Path(__file__).resolve().parents[1] / "benchmarks/chimera_validation.py"
)
cv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cv)


def _rows(offset):
    rows = []
    for b in range(len(cv.LUMINOSITY_BIN_EDGES) - 1):
        for i in range(3):
            row = {"id": f"{b}-{i}", "luminosity_bin_index": b}
            for key in cv.QUANTITIES:
                row[f"{key}_truth"] = float(b)
                row[f"{key}_fit"] = b + offset
            row["log_stellar_mass_truth"] = row["log_stellar_mass_fit"] = 10.
            if i == 0:
                row["log_sfr_truth"] = -2.  # excluded from SFR scoring only
            if i == 1:
                row["log_sfr_fit"] = -20.  # floor at -2
            rows.append(row)
    return rows


@pytest.mark.parametrize("mode", ["photometry", "joint"])
@pytest.mark.parametrize("with_main", [False, True])
def test_report_writes_recovery_without_changing_metrics(tmp_path, mode, with_main, monkeypatch):
    from matplotlib.figure import Figure

    monkeypatch.setenv("PR", "215" if with_main else "")
    monkeypatch.setenv("GITHUB_REF", "refs/pull/215/merge" if with_main else "refs/heads/main")
    saved = []
    savefig = Figure.savefig

    def capture(fig, *args, **kwargs):
        saved.append(fig)
        return savefig(fig, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    new, main = tmp_path / mode, tmp_path / "main" / mode
    for directory, shift in [(new, .1), (main, .2)]:
        directory.mkdir(parents=True)
        metrics = {k: cv.compute_metrics(_rows(shift), k) for k in cv.QUANTITIES}
        if directory == main:
            metrics["log_sfr"][0]["n"] += 1
        (directory / "metrics.json").write_text(json.dumps(dict(metrics, elapsed_s=1, sha="test")))
    before = (new / "metrics.json").read_bytes()
    limits = tmp_path / "limits.json"
    limits.write_text("{}")
    report = tmp_path / "report.md"
    args = ["report", f"--{mode}", str(new), "--output", str(report), "--thresholds", str(limits),
            "--image-base-url", "https://example.org"]
    if with_main:
        args.extend(["--baseline", str(main.parent)])
    assert cv.main(args) == 0
    assert (new / "metrics.json").read_bytes() == before
    assert f"https://example.org/{mode}/chimera_recovery.png" in report.read_text()
    assert (new / "chimera_recovery.png").read_bytes().startswith(b"\x89PNG")
    assert (new / "chimera_recovery.pdf").read_bytes().startswith(b"%PDF")
    fig = saved[0]
    expected = ["Main", "PR #215"] if with_main else ["Main"]
    assert [t.get_text() for t in fig.legends[0].get_texts()] == expected
    assert len(fig.axes) == 9
    assert "nuclear screen" in fig.axes[2].get_title()
    assert ("N = 9 / 8" if with_main else "N = 8") in fig.axes[0].get_title()
    assert fig.axes[0].lines[-1].get_ydata()[0] == pytest.approx(-.95)
    assert fig.axes[6].lines[-1].get_ydata()[0] == pytest.approx(50)
    if with_main:
        assert fig.axes[0].lines[-2].get_ydata()[0] == pytest.approx(-.9)


def test_invalid_pr_number_is_not_rendered(monkeypatch):
    monkeypatch.setenv("PR", "123\nnot a number")
    monkeypatch.delenv("GITHUB_REF", raising=False)
    assert cv._validation_label() == "Local run"


def test_plot_uses_exact_gate_limits_and_marks_only_exceedances(monkeypatch, tmp_path):
    from matplotlib.figure import Figure

    saved = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *a, **kw: saved.append(fig))
    bins = cv.compute_metrics(_rows(.1), "log_sfr")
    caps = {"max_outlier_fraction": bins[0]["outlier_fraction"], "max_rms": bins[0]["rms"]}
    limits = {"log_sfr": {"0": caps, "1": dict(caps, max_outlier_fraction=.2, max_rms=bins[1]["rms"]), "2": dict(caps, max_rms=.1)}}
    metrics = {"log_sfr": bins}
    cv.plot_summary(tmp_path, "Joint", metrics, limits)
    median, rms, outliers = saved[0].axes
    assert not median.collections
    assert len(cv.check_metrics(metrics, limits)) == 2
    for ax, x, cap in [(rms, 2, .1), (outliers, 1, 20)]:
        lines = [c for c in ax.collections if hasattr(c, "get_segments")]
        assert len(lines) == 3
        assert lines[x].get_segments()[0][0, 1] == pytest.approx(cap)
        rings = [c for c in ax.collections if not hasattr(c, "get_segments")]
        assert len(rings) == 1
        assert rings[0].get_offsets()[0, 0] == x


@pytest.mark.parametrize("failed", [False, True])
def test_both_runs_show_all_figures_and_expanded_tables(failed):
    import re

    metrics = {k: cv.compute_metrics(_rows(.1), k) for k in cv.QUANTITIES}
    runs = {name: dict(metrics, elapsed_s=1) for name in cv.RUN_TITLES}
    limits = {"0": {"max_rms": 0., "max_outlier_fraction": 1.}}
    thresholds = {"joint": {"log_sfr": limits}} if failed else {}
    urls = {name: f"https://example.org/{name}" for name in runs}
    files = [q["plot"] for q in cv.QUANTITIES.values()]
    text, failures = cv.render_report(runs, thresholds, sha="abc", image_base_urls=urls,
                                      plots={name: files for name in runs})
    assert bool(failures) == failed
    assert text.startswith(f"## {cv.COMMENT_MARKER}")
    assert ("**Failures**" in text) == failed
    assert "<details>" not in text and "</details>" not in text
    assert text.count("#### Limits and per-bin statistics") == 2
    assert text.count("| AGN luminosity bin | N | failed | median Δ | NMAD | RMS (limit) | outliers (limit) |") == 6
    expected = {f"{url}/{file}" for url in urls.values() for file in [cv.SUMMARY_PLOT, *files]}
    assert set(re.findall(r"!\[.+?\]\((.+?)\)", text)) == expected
    assert text.count("![") == len(expected) == 8
    assert ".zip" not in text and "unavailable" not in text


def test_missing_plots_and_runs():
    metrics = {"log_stellar_mass": cv.compute_metrics(_rows(.1), "log_stellar_mass"), "elapsed_s": 1}
    text, failures = cv.render_report({"joint": metrics}, {}, sha="abc",
                                      image_base_urls={"joint": "https://example.org/joint"},
                                      missing=["photometry"])
    assert failures and "Photometry only: no results" in text
    assert text.count("![") == 1 and "chimera_recovery.png" in text
    assert "Figure unavailable" in text
    text, failures = cv.render_report({}, {}, sha="abc", missing=list(cv.RUN_TITLES))
    assert len(failures) == 2 and "❌ failed" in text and "![" not in text
