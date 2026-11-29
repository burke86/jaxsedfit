# Third-party Notices

## CIGALE v2025.1

The delayed-tau SFH, nebular emission, IGM/redshifting, and Dale et al. (2014)
host-dust paths are JAX ports of or are validated against CIGALE v2025.1.

- Upstream project: `CIGALE`
- Upstream tag: `v2025.1`
- Upstream commit: `29cb909fe2636800b4acdb1dfc7129d8c8494a24`
- Upstream license: `CeCILL v2`
- Local copy of license text: [CeCILL-v2.txt](CeCILL-v2.txt)

Relevant upstream source files include:

- `pcigale/sed_modules/sfhdelayed.py`
- `pcigale/sed_modules/nebular.py`
- `pcigale/sed_modules/redshifting.py`
- `pcigale/sed_modules/dale2014.py`

The CIGALE-derived resources are:

- `resources/nebular/*`
- `resources/templates/dale2014/*`

## GRAHSP / pcigale

Portions of `jaxsedfit` are derived from or closely based on code and data from `GRAHSP` / `pcigale`.

- Upstream project: `GRAHSP`
- Reference commit used by the AGN regressions: `7d35f5232ac9918a785e8dfe75dff693ab246daf`
- Upstream license: `CeCILL v2`
- Local copy of license text: [CeCILL-v2.txt](CeCILL-v2.txt)

Relevant upstream source files include, among others:

- `pcigale/creation_modules/activate.py`
- `pcigale/creation_modules/activategtorus.py`
- `pcigale/creation_modules/activatelines.py`
- `pcigale/creation_modules/biattenuation.py`
- `pcigale/creation_modules/redshifting.py`
- `pcigale/creation_modules/galdale2014.py`

This repository contains JAX/NumPyro ports and modifications of selected model behavior, plus redistributed resource files used by the current supported subset.

## Vendored resource files

The following bundled resource categories in `src/jaxsedfit/resources/` originate from upstream `GRAHSP` resources or associated template bundles used by `GRAHSP`:

- `resources/filters/filter_registry.txt`
- `resources/filters/*`
- `resources/templates/emission_line_table.formatted`

See the README files in those resource directories for per-directory provenance notes.

## Fe II template (PyQSOFit / jaxqsofit)

`resources/templates/fe_uv.txt` and `resources/templates/fe_optical.txt` are the
Fe II templates distributed with PyQSOFit and jaxqsofit, copied unchanged:
Vestergaard & Wilkes (2001), Salviander et al. (2007) and Tsuzuki et al. (2006)
in the UV and Boroson & Green (1992) in the optical.

- Upstream projects: `PyQSOFit` (Guo, Shen & Wang 2018; Shen et al. 2019),
  files `src/pyqsofit/fe_uv.txt` and `src/pyqsofit/fe_optical.txt`, commit
  `084df5a`; `jaxqsofit`, files `src/jaxqsofit/data/fe_uv.txt` and
  `src/jaxqsofit/data/fe_optical.txt`, commit `1e75ce5` (byte-identical to the
  PyQSOFit files).
- Upstream license: `GPL-3.0` (PyQSOFit). jaxqsofit ships no license file.
- Local copy of license text: [GPL-3.0.txt](GPL-3.0.txt)
- SHA-256 of the vendored files: see `resources/templates/README.md`.
- Compatibility: the CeCILL v2 code above allows combination with GPL code
  (CeCILL v2, Article 5.3.4: the combined code can be distributed under the
  same version of the GNU GPL).
- jaxsedfit reads the two files at run time and changes neither: it clips
  negative values, keeps their relative flux scale, bridges the 3500-3686 A gap
  linearly and applies one common normalization (`_load_vendored_feii_template`
  in `preload.py`).
