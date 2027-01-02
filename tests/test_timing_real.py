"""Matched CHIMERA fit timings and existing Fairall 9 gates."""
import hashlib
import importlib
import json
import subprocess
import textwrap
from pathlib import Path

import pytest


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    return importlib.import_module("jaxsedfit_pr_benchmark")


def record(seconds):
    ids = [str(i) for i in range(4)]
    fit = {"ids": ids, "steps": 2000, "learning_rate": 0.005}
    for mode in ("photometry", "joint"):
        fit[mode] = {"seconds": seconds, "peak_mib": 100}
    return {"peak_mib": 100, "sha": "test", "ms_per_eval": 1, "compile_s": 2, "log_density": -1, "chimera": fit}


def test_ratio_of_medians_fails_and_still_plots(bench, tmp_path, capsys):
    for label, values in (("base", [1, 2, 10]), ("pr", [3, 8, 10])):
        for i, seconds in enumerate(values):
            (tmp_path / f"{label}-{i}.json").write_text(json.dumps(record(seconds)))
    output = tmp_path / "output"
    assert bench.main(["report", "--base", str(tmp_path / "base-*"), "--pr", str(tmp_path / "pr-*"),
                       "--output", str(output)]) == 1
    assert "2.00 s | 8.00 s | +300.00%" in output.read_text()
    assert capsys.readouterr().out.count("::error::") == 2
    assert (tmp_path / "timings.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "timings.pdf").read_bytes().startswith(b"%PDF")


def test_invalid_measurements_are_rejected(bench):
    base, pr = record(1), record(1)
    pr["chimera"]["ids"].reverse()
    with pytest.raises(ValueError, match="inputs"):
        bench.render_report([base], [pr])
    pr = record(1)
    pr["chimera"]["joint"]["seconds"] = float("nan")
    with pytest.raises(ValueError):
        bench.render_report([base], [pr])
    del pr["chimera"]
    with pytest.raises(ValueError, match="Unpaired"):
        bench.render_report([base], [pr])


def test_both_batches_use_the_same_rows(bench, monkeypatch):
    import chimera_validation as cv

    calls = []

    def fake_fit(rows, *, spectra, **kwargs):
        calls.append(([r["id"] for r in rows], spectra is not None, kwargs))
        return [{"id": r["id"], "map_loss": loss} for r in rows], 1

    monkeypatch.setattr(cv, "fit_sample", fake_fit)
    loss = 1.0
    fit = bench.fit_chimera("unused", "photometry")
    joint = bench.fit_chimera("unused", "joint")
    assert calls[0][0] == calls[1][0] == fit["ids"] == joint["ids"]
    assert calls[0][2] == calls[1][2]
    assert not calls[0][1] and calls[1][1]
    assert len(set(fit["ids"])) == 4
    assert "results" not in joint["joint"]
    loss = float("nan")
    with pytest.raises(ValueError):
        bench.fit_chimera("unused", "photometry")


def test_plot_shares_noise_adjusted_gates(bench, tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    base = [dict(record(1), ms_per_eval=x) for x in [0.7, 1.0, 1.3]]
    pr = [dict(record(1), ms_per_eval=1.2, compile_s=3.0) for _ in base]
    _, failures = bench.render_report(base, pr)
    assert len(failures) == 1 and "compile" in failures[0]
    captured = []
    monkeypatch.setattr(plt.Figure, "savefig", lambda fig, path: captured.append(fig))
    bench._plot_timings(base, pr, bench._fit_pairs(base, pr), tmp_path)
    grad, compile_ax, phot, joint, *memory = captured[0].axes
    assert len(memory) == 3
    for ax in memory:
        assert [line.get_xdata()[0] for line in ax.lines] == pytest.approx([120., 110.])
    assert grad.lines[0].get_xdata()[0] == pytest.approx(1 + 3 * 1.2533 * 1.4826 * 0.3 / 3**0.5)
    assert compile_ax.lines[0].get_xdata()[0] == pytest.approx(2.5)
    assert grad.get_title(loc="right").split() == ["Warning", "+20.0%"]
    assert compile_ax.get_title(loc="right").split() == ["FAIL", "+50.0%"]
    for ax in (phot, joint):
        assert ax.get_title(loc="right").split() == ["Pass", "+0.0%"]
        assert [line.get_xdata()[0] for line in ax.lines] == pytest.approx([1.20, 1.10])


@pytest.mark.parametrize("mode", ["photometry", "joint"])
@pytest.mark.parametrize("seconds, expected", [
    (0.11, "Pass"), (0.11001, "Warning"), (0.11999, "Warning"), (0.12, "FAIL"), (0.12001, "FAIL")
])
def test_each_fit_boundary(bench, mode, seconds, expected):
    base, pr = record(0.1), record(0.1)
    pr["chimera"][mode]["seconds"] = seconds
    text, failures = bench.render_report([base], [pr])
    row = next(line for line in text.splitlines() if line.startswith(f"| {bench.FIT_MODES[mode]} |"))
    assert row.endswith(f"**{expected}** |")
    assert len(failures) == int(expected == "FAIL")
    if failures:
        assert bench.FIT_MODES[mode] in failures[0]


def test_warning_annotation_and_required_pairs(bench, tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(bench, "_plot_timings", lambda *args: None)
    output = tmp_path / "output"
    args = ["report", "--require-fit-pairs", "2", "--base", str(tmp_path / "base-*"),
            "--pr", str(tmp_path / "pr-*"), "--output", str(output)]
    for i in range(2):
        for label, seconds in (("base", 5.0), ("pr", 5.75)):
            (tmp_path / f"{label}-{i}.json").write_text(json.dumps(record(seconds)))
        assert bench.main(args) == (1 if i == 0 else 0)
        if i == 0:
            assert "Expected 2 matched" in output.read_text()
    assert "warnings" in output.read_text().lower()
    assert capsys.readouterr().out.count("::warning::") == 2


@pytest.mark.parametrize("compile_s, result", [(2.2, "Pass"), (2.201, "Warning"), (2.5, "Warning"), (2.501, "FAIL")])
def test_fairall_compile_limits(bench, compile_s, result):
    base = [record(1)]
    pr = [dict(record(1), compile_s=compile_s)]
    text, failures = bench.render_report(base, pr)
    assert f"**{result}**" in next(r for r in text.splitlines() if r.startswith("| compile |"))
    assert len(failures) == int(result == "FAIL")


@pytest.mark.parametrize("ms, status", [(1.10, "Pass"), (1.1001, "FAIL")])
def test_gradient_when_warning_and_failure_limits_coincide(bench, ms, status):
    text, failures = bench.render_report([record(1)], [dict(record(1), ms_per_eval=ms)])
    row = next(line for line in text.splitlines() if line.startswith("| value + gradient |"))
    assert row.endswith(f"**{status}** |")
    assert len(failures) == int(status == "FAIL")


def test_invalid_or_missing_timings_fail(bench):
    with pytest.raises(ValueError, match="Invalid compile"):
        bench.render_report([record(1)], [dict(record(1), compile_s=float("nan"))])
    with pytest.raises(ValueError, match="Unpaired"):
        bench.render_report([record(1)], [record(1), record(1)])
    with pytest.raises(ValueError, match="Invalid photometry"):
        bench.render_report([record(1)], [record(0)])


@pytest.mark.parametrize("platform,scale", [("linux", 1024), ("darwin", 1024**2)])
def test_peak_units(bench, monkeypatch, platform, scale):
    import resource
    from types import SimpleNamespace

    monkeypatch.setattr(bench.sys, "platform", platform)
    monkeypatch.setattr(resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=scale * 3.25))
    assert bench._peak_mib() == 3.25


@pytest.mark.parametrize("mode", ["fairall", "photometry", "joint"])
@pytest.mark.parametrize("value,expected", [(110, "Pass"), (110.01, "Warning"), (119.99, "Warning"), (120, "FAIL")])
def test_memory_boundaries(bench, mode, value, expected):
    base, pr = record(1), record(1)
    case = pr if mode == "fairall" else pr["chimera"][mode]
    case["peak_mib"] = value
    text, failures = bench.render_report([base], [pr])
    title = "Fairall 9" if mode == "fairall" else bench.FIT_MODES[mode]
    row = next(s for s in text.splitlines() if s.startswith(f"| {title} RSS |"))
    assert row.endswith(f"**{expected}** |")
    assert len(failures) == int(expected == "FAIL")
    if failures:
        assert "fail at 120.000 MiB" in failures[0]


@pytest.mark.parametrize("bad", [None, True, 0, -1, float("nan"), float("inf")])
def test_invalid_memory(bench, bad):
    for mode in ("fairall", "photometry", "joint"):
        pr = record(1)
        case = pr if mode == "fairall" else pr["chimera"][mode]
        if bad is None:
            del case["peak_mib"]
        else:
            case["peak_mib"] = bad
        with pytest.raises(ValueError, match="MiB"):
            bench.render_report([record(1)], [pr])


def test_cases_use_distinct_processes(bench, tmp_path, monkeypatch):
    # Exercise the actual coordinator and workers without importing JAX.
    worker = tmp_path / "worker.py"
    worker.write_text("""
import json, os, sys
import jaxsedfit_pr_benchmark as bench

def fake(case):
    with open(os.environ["TRACE"], "a") as f:
        print(case, os.getpid(), os.environ["SIDE"], file=f)
    return {"seconds": 1.}

def fit(ssp, case):
    return dict(ids=list(range(4)), steps=2000, learning_rate=.005, **{case: fake(case)})

bench._fairall = lambda args: fake("fairall")
bench.fit_chimera = fit
sys.exit(bench.main())
""")
    monkeypatch.setenv("PYTHONPATH", str(Path(bench.__file__).parent))
    monkeypatch.setenv("TRACE", str(tmp_path / "trace"))
    monkeypatch.setenv("SIDE", "head")
    monkeypatch.setattr(bench, "__file__", str(worker))
    output = tmp_path / "measurement.json"
    assert bench.main(["measure", "--chimera", "--output", str(output)]) == 0
    runs = [line.split() for line in (tmp_path / "trace").read_text().splitlines()]
    assert [r[0] for r in runs] == ["fairall", "photometry", "joint"]
    assert len({r[1] for r in runs}) == 3
    assert all(r[2] == "head" for r in runs)
    result = json.loads(output.read_text())
    assert result["peak_mib"] > 0
    assert all(result["chimera"][mode]["peak_mib"] > 0 for mode in bench.FIT_MODES)


@pytest.mark.parametrize("peak, status", [(110, "Pass"), (115, "Warning"), (120, "FAIL")])
def test_visible_memory_and_timing_summary(bench, peak, status):
    pr = dict(record(1), peak_mib=peak)
    pr["chimera"]["joint"]["seconds"] = 1.05
    text, failures = bench.render_report([record(1)], [pr])
    visible = text.partition("<details")[0]
    assert "**Time** +5.00%" in visible
    assert f"**Peak RSS** +{peak - 100:.2f}%" in visible
    assert "Warn > +10%" in visible and "Fail ≥ +20%" in visible
    assert visible.count("<!-- timings.png -->") == 1
    assert "```text" not in text
    rows = [line for line in visible.splitlines() if line.startswith("| ") and line.endswith("** |")]
    assert len(rows) == 7
    icons = {"Pass": "✅", "Warning": "⚠️", "FAIL": "❌"}
    for row in rows:
        expected = status if row.startswith("| Fairall 9 RSS |") else "Pass"
        assert row.endswith(f"{icons[expected]} **{expected}** |")
    assert len(failures) == int(status == "FAIL")


def test_publisher_embeds_plot_without_hiding_measurements(bench, tmp_path, monkeypatch):
    from PIL import Image

    workflow = bench.REPO_ROOT / ".github/workflows/publish-pr-benchmarks.yml"
    step = workflow.read_text().split("id: plot", 1)[1]
    script = textwrap.dedent(step.split("<<'PY'\n", 1)[1].split("\n          PY", 1)[0])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("PR", "1")
    monkeypatch.setenv("SHA", "a" * 40)
    png = tmp_path / "benchmark-artifacts/timings.png"
    png.parent.mkdir()
    Image.new("RGB", (2, 2)).save(png)
    data = png.read_bytes()
    blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()

    def fake_gh(cmd, **kwargs):
        assert cmd[:2] == ["gh", "api"]
        if "GET" in cmd:
            return subprocess.CompletedProcess(cmd, 1, stderr="(HTTP 404)")
        assert "PUT" in cmd
        return subprocess.CompletedProcess(cmd, 0, stdout=blob)

    monkeypatch.setattr(subprocess, "run", fake_gh)
    report = tmp_path / "report.md"
    text, _ = bench.render_report([record(1)], [record(1.2)])
    report.write_text(text)
    exec(script, {})
    published = report.read_text()
    visible = published.partition("<details")[0]
    image = next(line for line in visible.splitlines() if line.startswith("!["))
    assert f"/timings.png?v={blob}" in image
    assert published == text.replace("<!-- timings.png -->", image)

    # An unverified upload must leave the visible table intact without an image.
    blob = "0" * 40
    report.write_text(text)
    with pytest.raises(RuntimeError, match="Published blob"):
        exec(script, {})
    assert report.read_text() == text


def test_rendering_failure_keeps_report_and_fails_check(bench, tmp_path, monkeypatch, capsys):
    def broken_plot(*args):
        raise RuntimeError("mock renderer error")

    monkeypatch.setattr(bench, "_plot_timings", broken_plot)
    for label in ("base", "pr"):
        (tmp_path / label).write_text(json.dumps(record(1)))
    output = tmp_path / "output"
    assert bench.main(["report", "--base", str(tmp_path / "base"), "--pr", str(tmp_path / "pr"),
                       "--output", str(output)]) == 1
    text = output.read_text()
    assert "figure rendering failed" in text and "gates passed" not in text
    assert "| Benchmark |" in text and "Fairall 9 RSS" in text
    assert "::error::" in capsys.readouterr().out
