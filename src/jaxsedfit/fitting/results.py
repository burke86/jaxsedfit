"""Result containers: :class:`FitResult` for a finished fit and
:class:`PredictionResult` for posterior predictive draws.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..spectral.results import SpectralResult, build_spectral_result


def median_mapping(values: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return posterior medians for every value in a sample-like mapping.

    Parameters
    ----------
    values : mapping or None
        Posterior sample mapping keyed by sample-site name. Each value is
        reduced over its leading sample axis when possible.
    """
    out: dict[str, Any] = {}
    for key, value in (values or {}).items():
        arr = np.asarray(value)
        if arr.ndim == 0:
            out[key] = arr.item()
        elif arr.size == 0:
            out[key] = arr
        else:
            out[key] = np.nanmedian(arr, axis=0)
    return out


@dataclass
class _FitState:
    """Internal mutable state produced by a jaxsedfit inference run."""

    method: str | None = None
    map_result: dict[str, Any] | None = None
    nuts_result: dict[str, Any] | None = None
    ns_result: dict[str, Any] | None = None
    approx_result: dict[str, Any] | None = None
    samples: Mapping[str, Any] | None = None
    predictive: Mapping[str, Any] | None = None
    predictive_cache: dict[tuple[Any, ...], Mapping[str, Any]] | None = None
    summary: Mapping[str, Any] | None = None
    path: Path | None = None
    figure: Any = None
    plot_cache: dict[str, Any] | None = None


@dataclass
class PredictionResult(Mapping[str, Any]):
    """Dict-like posterior predictive result with lazy median summaries."""

    data: Mapping[str, Any]
    fitter: Any
    _median: dict[str, Any] | None = field(default=None, init=False, repr=False)
    _spectrum: SpectralResult | None = field(default=None, init=False, repr=False)

    @property
    def median(self) -> dict[str, Any]:
        """Median predictive values over the leading posterior axis."""
        if self._median is None:
            self._median = median_mapping(self.data)
        return self._median

    @property
    def spectrum(self) -> SpectralResult:
        """Typed, unit-explicit spectral predictions and line measurements."""
        if self._spectrum is None:
            self._spectrum = build_spectral_result(
                self.data,
                self.fitter.spectral_line_metadata(),
                redshift=float(self.fitter.config.observation.redshift),
                context=getattr(self.fitter, "context", None),
            )
        return self._spectrum

    def __getitem__(self, key: str) -> Any:
        """__getitem__ helper.

        Parameters
        ----------
        key : str
            Predictive site name to retrieve.
        """
        return self.data[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.data)

    def __len__(self) -> int:
        return len(self.data)

    def keys(self):
        return self.data.keys()

    def items(self):
        return self.data.items()

    def get(self, key: str, default: Any = None) -> Any:
        """get helper.

        Parameters
        ----------
        key : str
            Predictive site name to retrieve.
        default : object, optional
            Value returned when ``key`` is absent.
        """
        return self.data.get(key, default)


@dataclass
class FitResult:
    """High-level result object returned by ``jaxsedfit`` fit methods."""

    fitter: Any
    samples: Mapping[str, Any] | None
    median: Mapping[str, Any]
    method: str
    summary: Mapping[str, Any] | None = None
    path: Path | None = None
    figure: Any = None
    _state: _FitState | None = field(default=None, repr=False, compare=False)
    _spectrum: SpectralResult | None = field(default=None, init=False, repr=False, compare=False)

    def predict(self, **kwargs) -> PredictionResult:
        """Run or return posterior predictive products for this fit.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments forwarded to :meth:`jaxsedfit.JAXSEDFit.predict`,
            such as ``kind``, ``max_draws``, or ``extra_return_sites``.
        """
        if "n_draws" in kwargs:
            if "max_draws" in kwargs:
                raise TypeError("Pass only n_draws; max_draws is an internal alias.")
            kwargs["max_draws"] = kwargs.pop("n_draws")
        if self._state is not None:
            kwargs.setdefault("_state", self._state)
        return PredictionResult(self.fitter.predict(**kwargs), fitter=self.fitter)

    @property
    def spectrum(self) -> SpectralResult:
        """Typed, unit-explicit posterior spectral result."""
        if self._spectrum is None:
            self._spectrum = self.predict(kind="photometry").spectrum
        return self._spectrum

    def save(self, path: str | Path | None = None, **kwargs) -> Path:
        """Save the result with the fitter's native persistence format.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            Output directory or explicit HDF5 file path.
        **kwargs : dict
            Additional keyword arguments forwarded to
            :meth:`jaxsedfit.JAXSEDFit.save`.
        """
        output_path = Path("." if path is None else path)
        if self._state is not None:
            kwargs.setdefault("_state", self._state)
        self.path = Path(self.fitter.save(output_path, **kwargs))
        if self._state is not None:
            self._state.path = self.path
        return self.path

    def plot_corner(self, **kwargs):
        """Plot posterior samples with the fitter's corner-plot helper.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments forwarded to
            :meth:`jaxsedfit.JAXSEDFit.plot_corner`.
        """
        return self.fitter.plot_corner(**kwargs)

    def plot_trace(self, **kwargs):
        """Plot posterior samples with the fitter's trace-plot helper.

        Parameters
        ----------
        **kwargs : dict
            Keyword arguments forwarded to
            :meth:`jaxsedfit.JAXSEDFit.plot_trace`.
        """
        return self.fitter.plot_trace(**kwargs)
