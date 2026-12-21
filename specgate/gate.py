"""The specification gate: choose the post-hoc operators before inference.

Two switches are evaluated from the dataset specification alone. No target
image and no target-domain label is read.

* Spatial switch (MSE and PAMR):  pi_ref = [g >= gamma] and [parcel-scale labels]
* Score switch (bias correction): pi_bc  = [background scored] and
                                           [tau * ln(k_max) >= kappa * theta]

Synonym pooling (SEP) and flip aggregation (TTA) run on every dataset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

GAMMA = 0.2   # metres; spatial threshold of the refinement switch
TAU = 0.07    # temperature of the soft-OR synonym pooling
KAPPA = 0.5   # bias correction applies when tau * ln(k_max) >= KAPPA * theta


@dataclass(frozen=True)
class DatasetSpec:
    """What the gate reads from the dataset documentation.

    gsd           ground sampling distance of the images as processed, metres
    parcel_scale  True when the labels name large contiguous parcels
                  (land cover) rather than individual objects
    bg_scored     True when the background class enters the reported metric
    theta         decision threshold of the dataset
    k_max         largest number of synonym prompts of any class
    """

    gsd: float
    parcel_scale: bool
    bg_scored: bool
    theta: float
    k_max: int


def inflation_bound(k: int, tau: float = TAU) -> float:
    """Largest offset the soft-OR adds to the hard maximum: tau * ln(k)."""
    return tau * math.log(k) if k > 1 else 0.0


def refine_switch(spec: DatasetSpec, gamma: float = GAMMA) -> bool:
    """pi_ref: run multi-scale evidence (MSE) and affinity refinement (PAMR)."""
    return spec.gsd >= gamma and bool(spec.parcel_scale)


def bias_switch(spec: DatasetSpec, tau: float = TAU, kappa: float = KAPPA) -> bool:
    """pi_bc: subtract the soft-OR inflation bound after synonym pooling."""
    return bool(spec.bg_scored) and inflation_bound(spec.k_max, tau) >= kappa * spec.theta


def select_modules(spec: DatasetSpec, *, gamma: float = GAMMA, tau: float = TAU,
                   kappa: float = KAPPA) -> dict:
    """Return the operator switches for one dataset.

    >>> select_modules(DatasetSpec(gsd=0.30, parcel_scale=True, bg_scored=False,
    ...                            theta=0.5, k_max=3))
    {'sep': True, 'tta': True, 'mse': True, 'pamr': True, 'bias_correct': False}
    """
    refine = refine_switch(spec, gamma)
    return {
        "sep": True,
        "tta": True,
        "mse": refine,
        "pamr": refine,
        "bias_correct": bias_switch(spec, tau, kappa),
    }
