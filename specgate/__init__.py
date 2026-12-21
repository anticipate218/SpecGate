"""SpecGate: specification-guided modular inference for training-free
open-vocabulary remote sensing segmentation.

The gate (`select_modules`) needs only the standard library. The operators in
`specgate.ops` and `specgate.pamr` need PyTorch.
"""

from specgate.benchmarks import BENCHMARKS
from specgate.gate import GAMMA, KAPPA, TAU, DatasetSpec, inflation_bound, select_modules

__version__ = "0.2.0"
__all__ = [
    "BENCHMARKS",
    "DatasetSpec",
    "GAMMA",
    "KAPPA",
    "TAU",
    "inflation_bound",
    "select_modules",
]
