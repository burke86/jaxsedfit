# jaxsedfit benchmarks

This directory contains reusable performance benchmarks for `jaxsedfit`.

## PR benchmark

`jaxsedfit_pr_benchmark.py` times the jit-compiled value and gradient of the photometric log density of the fixed-redshift Fairall 9 tutorial fit (14 bands), the function every optimizer and sampler step evaluates. `measure` times the `jaxsedfit` importable in its process and writes one JSON record (compile time, median time per evaluation over several trials, and the log density at a fixed reference point).

`report` shows the overall result and the worst percentage change in each category (time and peak resident memory). These are the largest signed changes across individual benchmarks, so negative values mean every measurement in that category improved. A single table shows base and PR medians, signed changes and a status for each measurement. Decisions use unrounded values. The fixed-point log density and run counts appear below the table.

`report` exits non-zero, failing the PR check, if value + gradient is more than 10% slower and beyond 3σ of the run-to-run scatter, or compile is more than 25% slower. A changed log density flags a model change; it is not gated.

`.github/workflows/pr-benchmarks.yml` alternates five base and five PR processes on one runner, each with its source tree first on `PYTHONPATH`. The first two pairs also run `measure --chimera` after the Fairall 9 benchmark. Both sides use the same head checkout's benchmark script, sample and spectra, and the same SSP file.

Each CHIMERA run fits a batch of four objects twice, first using photometry alone and then adding spectra. We take the first spectrum-bearing entry in each luminosity bin in CSV order. Each timer covers the validation pipeline from fit configuration through compilation, four MAP starts (2,000 steps), Laplace draws (400) and posterior summaries. Reading the CSV and FITS inputs is outside the timer. Fairall 9, photometry and the joint fit each run in a fresh Python process, one after another. Each process begins with a cold in-memory JAX cache. These small batches measure end-to-end latency, including compilation. Large surveys amortize that cost over more objects.

The report compares the PR median batch time with the base median for each mode separately. A slowdown above 10% triggers a warning. A slowdown of 20% or more in either mode fails the check. Exactly 10% passes and exactly 20% fails. The two pairs are a small sample. Individual run times appear as dots so readers can see their spread. Fairall 9 also warns above 10% unless its original failure limits are reached. Its noise adjustment applies only to the gradient benchmark.

Each process also reports peak resident memory from `resource.getrusage(resource.RUSAGE_SELF).ru_maxrss`, converted to MiB from KiB on Linux and bytes on macOS. The peak covers the entire process lifetime through measurement, including imports, input loading and native JAX CPU allocations. It excludes the coordinator, other processes and GPU device memory. Each of the three cases warns when its median increases by more than 10% and fails at 20% or more. The coordinator runs the same five Fairall 9 measurements and two pairs of full fits per side.

CI requires both matched pairs. Missing fits or memory measurements, nonfinite results and mismatched samples invalidate the comparison. Run records retain timings and identifiers and omit per-object estimates. The combined timing and memory figure marks warning thresholds with dotted lines and failure thresholds with dashed lines. It remains available when a timing or memory limit fails. Each PR bar uses the color of its status, with the status and signed change printed above the panel. The trusted publisher checks the current PR head and source repository, then stores only the timing PNG under `pr-<number>/<sha>/timing/` on `chimera-validation-plots` and embeds the verified plot below the comparison. The table stays visible in the workflow summary, on older publishers and if image publication fails. The benchmark workflow remains read-only.

To reproduce CI locally with the package installed, run

```bash
for i in 1 2 3 4 5; do
  fits=()
  if (( i <= 2 )); then fits=(--chimera); fi
  PYTHONPATH=../jaxsedfit-main/src python benchmarks/jaxsedfit_pr_benchmark.py measure "${fits[@]}" --sha main --output /tmp/bench/base-$i.json
  PYTHONPATH=src python benchmarks/jaxsedfit_pr_benchmark.py measure "${fits[@]}" --sha pr --output /tmp/bench/pr-$i.json
done
python benchmarks/jaxsedfit_pr_benchmark.py report --base "/tmp/bench/base-*.json" --pr "/tmp/bench/pr-*.json" --output /tmp/bench/output
```

## Chimera validation

`chimera_validation.py` checks the recovery of stellar mass, AGN bolometric luminosity and SFR on the luminosity-stratified Chimera sample (COSMOS galaxies combined with SDSS quasars; up to 400 objects in each bin of true injected AGN luminosity, `L < 42`, `42–43`, `43–44`, `44–45`). Each object is fitted with the staged MAP used by `JAXSEDFit.fit_map`, but all objects run through one compiled program with `jaxsedfit.fitting.batched`, so the full sample takes about 20 minutes on a laptop instead of hours of per-object NUTS. Error bars come from a Laplace approximation at the MAP.

The truths are the COSMOS2015 LePhare stellar mass and SFR (`MASS_MED`, `SFR_MED`) of the host and the injected AGN luminosity, the SDSS DR7 `logLbol` of the quasar plus log10 of the chimera QSO weight. The fitted AGN luminosity is `log_agn_bol_luminosity_nuclear_attenuated_fit` (the fitted bolometric luminosity attenuated by the nuclear screen only), converted from W to erg/s. The SDSS luminosity is not corrected for quasar reddening, while Chimeras add the observed quasar without the host-galaxy screen, so this comparison applies the fitted nuclear screen but excludes host attenuation. AGN luminosity limits are not set until a reference run with this quantity is available. SFR metrics use star-forming hosts only (true log sSFR > −11); COSMOS2015 SFRs of quiescent hosts are effectively upper limits, so those hosts are plotted but not scored. The fitted SFR is floored at a log sSFR of −12 before the residual is taken: below that the young stars add almost no light, so the data do not constrain how far down the SFR goes (one Chimera fits equally well at log SFR −0.2 and −4.4).

`run` writes `results.json`, `metrics.json` and one plot per quantity of fitted against true value in each luminosity bin, with the 1:1 line and the ±0.5 dex outlier band (`chimera_mass_fit_vs_truth`, `chimera_lbol_nuclear_attenuated_fit_vs_truth`, `chimera_sfr_fit_vs_truth`, as PNG and PDF). The stellar-mass and SFR plots add a least-squares line with its slope and correlation. A slope below 1 means the fits are compressed toward the middle of the range. The luminosity bins are bins of the true AGN luminosity, each only 1 dex wide, so the luminosity plots have no such line. `report` turns the photometry-only run, and optionally the joint run, into one compact Markdown report: per run, one table of RMS and outlier fraction (|Δ| > 0.5 dex) by quantity and luminosity bin, with the change from main's metrics when `--baseline` is given, and the full per-bin statistics in the comment. The bot displays each available figure directly in its comment, including when validation fails. It exits non-zero if any bin of any quantity exceeds its limits in `chimera_validation_thresholds.json` (per run, quantity and bin; set from a reference run as RMS × 1.15 and outlier fraction + 0.05 for the photometry-only run, and RMS × 1.35 and + 0.10 for the joint run, whose bins hold only 23 to 75 scored objects). Update the limits in the same PR as an intended change to the recovery.

Both `run` and `merge` also write `chimera_recovery.png` and `chimera_recovery.pdf`.
The rows show median fit minus reference, RMS error and outlier percentage by
injected AGN luminosity. The SFR column uses only star-forming hosts. The
`report` command redraws these figures with main overlaid when given
`--baseline`. The plot compares aggregate bins from `metrics.json` and gives counts
in main / tested order when they differ. The tables and validation limits always
use the original metrics. Orange bars show the per-bin limits used by the
report and red rings flag values above them. Median errors and AGN
luminosity through the nuclear screen have no gate.

```bash
python benchmarks/chimera_validation.py run \
  --output-dir /tmp/chimera-validation \
  --dsps-ssp-fn ../jaxqsofit/tempdata.h5   # add --per-bin 50 for a quick look
python benchmarks/chimera_validation.py report --photometry /tmp/chimera-validation --output /tmp/chimera-validation/report.md
```

`data/chimera_validation_sample.csv` holds the sample's photometry and truth values. Two cuts keep the truth values meaningful:

- **Host photo-z.** The truth masses are COSMOS2015 LePhare masses computed at the photo-z, while the Chimeras use the spec-z. For hosts with a catastrophic photo-z the "true" mass can be off by more than a dex, and these hosts dominate below log M★ ≈ 8. The sample keeps hosts with |PHOTOZ − z_spec|/(1+z_spec) < 0.15.
- **Quasar host light.** The SDSS quasar photometry contains the quasar's own host galaxy, which the chimera adds to the COSMOS galaxy. For such chimeras neither the galaxy truth nor the AGN truth is clean. The sample keeps chimeras with `QSO_host_contamination_dex < 0.05`, a per-chimera estimate from the Shen et al. (2011) host fraction, the QSO weight and the galaxy's own 5100 Å luminosity.

The current file was built from Chimeras made with the per-chimera contamination estimate. That estimate is proposed upstream in [JohannesBuchner/chimeras#4](https://github.com/JohannesBuchner/chimeras/pull/4) and was built from the `burke86/chimeras` branch `agent/qso-host-contamination`; the photo-z cut is applied here, in `make-sample`. Rebuild the sample only when the sample definition changes:

```bash
python benchmarks/chimera_validation.py make-sample \
  --data-dir <chimeras build directory with chimeras-grahsp.fits and chimeras-fullinfo.fits> \
  --cosmos2015-catalog <path to COSMOS2015_Laigle+.fits>
```

`.github/workflows/chimera-validation.yml` runs the photometry-only and joint fits in parallel on pull requests that touch `src/`, on pushes to main and on manual dispatch, then one report job writes a single PR comment and gates on the limits. Runs on main store their `metrics.json` and plots under `main/` on the `chimera-validation-plots` branch; pull requests show their change from those. On pull requests the report job uploads the report and plots as the `chimera-report` artifact. `.github/workflows/publish-chimera-validation.yml` then stores the plots under `pr-<number>/<sha>/` on the same branch, so the comment can embed them, and posts or updates the PR comment. This works for pull requests from forks too, and also when the thresholds fail.

### Joint photometry + spectra

`run --spectra` fits the objects that have a spectrum in `data/chimera_validation_spectra.fits` with their photometry and spectrum together (quasar emission lines and Fe II on, host kinematics and differential attenuation on; the spectrum scale is fixed because the composite spectra are scaled to the total photometry). It makes the same plots as the photometry-only run. `--compare-photometry` also fits the same objects with photometry only; the report shows that table under the joint run's fold. The joint results have their own limits in the thresholds file.

```bash
python benchmarks/chimera_validation.py run \
  --output-dir /tmp/chimera-joint-validation --dsps-ssp-fn tempdata.h5 --spectra --compare-photometry --chunk 8
```

### Chimera spectra

`data/chimera_validation_spectra.fits` (14 MB) holds composite spectra for the 241 objects in `chimera_validation_sample.csv` whose host has a flux-calibrated spectrum from DESI DR1 or LEGA-C. It is meant for spectral and joint photometry + spectra tests on the Chimeras. Rows are keyed by `id`, like the photometry sample. Each row holds the observed-frame wavelength [Å] and the total, error, host and weighted-quasar flux densities [mJy] as float32 arrays, at R = 1500 (header keyword `SPEC_RES`). About 30–40% of the pixels in LEGA-C hosts are masked (NaN flux, infinite error). The 241 are simply the sample objects that have a spectrum, so they are not balanced across luminosity bins and some share a host.

Each spectrum is the host spectrum plus the quasar's SDSS DR7 spectrum times the chimera QSO weight. Each component is dereddened and scaled to its own photometry, the quasar is moved to the host redshift, and both are convolved to R = 1500. The spectra are built by the `make spectra` target of the Chimeras (branch `agent/chimera-spectra` of `burke86/chimeras`; about 300 MB for all 2,474 Chimeras with spectra, not committed). Rebuild the fixture from such a build with:

```bash
python benchmarks/make_chimera_spectra_sample.py --chimeras-dir <chimeras build directory with chimeras-spectra.fits>
```

## CIGALE mock recovery

`cigale_mock_recovery.py` checks that jaxsedfit recovers the stellar mass and SFR of galaxies that CIGALE v2025.1 generated. The 300 mocks in `data/cigale_mock_sample.csv` are CIGALE `sfhdelayed` + `bc03` (Chabrier IMF, Z = 0.02) + `dustatt_modified_starburst` + `redshifting` galaxies at 0.05 < z < 0.8, with SFH age from 0.2 Gyr to 10 Gyr, tau from 0.1 Gyr to 10 Gyr and log M★ from 9 to 11.5. Half are dust free. The other half have a Calzetti screen with a Milky-Way-strength 2175 Å bump and no slope change, a curve that jaxsedfit's `noll2009` option also contains. There is no nebular emission, dust emission or AGN. The photometry covers GALEX NUV, SDSS ugriz, 2MASS JHKs and IRAC 3.6 µm at S/N = 20, and `data/cigale_mock_filters.npz` holds CIGALE's own transmission curves, so both codes integrate the same bandpasses. The fits use CIGALE's Planck18 cosmology. The truths are CIGALE's `stellar.m_star` (living stars plus remnants) and `sfh.sfr`. SFR is scored on star-forming mocks (true log sSFR > −11).

Fit the mocks twice. With the CIGALE BC03 SSPs exported by `tools/export_cigale_bc03_ssp.py` the stellar populations match CIGALE, so a bias comes from jaxsedfit's own code, priors or likelihood. The export carries BC03's surviving-mass table (`ssp_surviving_mstar`), which jaxsedfit uses instead of the FSPS-calibrated DSPS function. With the public DSPS FSPS file (Kroupa IMF) the bias also includes the FSPS versus BC03 systematic.

```bash
PYTHONPATH=/path/to/cigale-v2025.1 python tools/export_cigale_bc03_ssp.py --output bc03_chabrier_cigale.h5
python benchmarks/cigale_mock_recovery.py run --dsps-ssp-fn bc03_chabrier_cigale.h5 --output-dir /tmp/mocks-bc03
python benchmarks/cigale_mock_recovery.py run --dsps-ssp-fn tempdata.h5 --output-dir /tmp/mocks-fsps
python benchmarks/cigale_mock_recovery.py compare --runs /tmp/mocks-bc03 /tmp/mocks-fsps \
  --labels "BC03 (matched)" "FSPS (production)" --output /tmp/cigale_mock_bc03_vs_fsps.pdf
```

`tests/test_cigale_bc03_gold.py` is the fixed-parameter counterpart. It feeds the same BC03 SSPs to the delayed host model and compares the spectrum, surviving mass and SFR with CIGALE for seven SFHs.

Rebuild the mocks only when the mock design changes (needs CIGALE v2025.1 with its filter and BC03 databases built):

```bash
PYTHONPATH=/path/to/cigale-v2025.1 python benchmarks/cigale_mock_recovery.py make-mocks
```
