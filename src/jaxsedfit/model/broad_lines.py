"""Named broad-line families for native component posterior photometry."""

import jax.numpy as jnp
import numpy as np

from ..spectral.components import build_joint_tied_line_meta

BROAD_LINE_GROUPS = ("mgii", "civ", "ciii", "other_broad")


def _line_group(name):
    """Classify native labels (including expanded Gaussians and template blends)."""
    label = str(name).lower()
    for index, family in enumerate(BROAD_LINE_GROUPS[:-1]):
        if label == family or label.startswith((family + "_", family + "]")):
            return index
    return len(BROAD_LINE_GROUPS) - 1


def _group_broad_line_fluxes(per_line, names):
    """Sum mJy per filter and per broad line into the four fixed families."""
    if names is None:
        names = ("",) * per_line.shape[-1]
    if len(names) != per_line.shape[-1]:
        raise ValueError("Broad-line names do not match the projected component axis")
    membership = np.asarray([_line_group(name) for name in names], dtype=int)
    mask = membership[:, None] == np.arange(len(BROAD_LINE_GROUPS))[None, :]
    return per_line @ jnp.asarray(mask, dtype=per_line.dtype)


def _spectral_broad_group_fluxes(per_line, component_config):
    """Use the same activated Gaussian metadata as the spectral engine."""
    if per_line.shape[-1] == 0:
        return _group_broad_line_fluxes(per_line, ())
    meta = build_joint_tied_line_meta(component_config)
    names = meta["names"] if meta is not None else component_config.line_names
    if names is not None and len(names) == 0:
        names = None
    return _group_broad_line_fluxes(per_line, names)
