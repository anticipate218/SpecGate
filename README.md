# SpecGate

Specification-guided modular inference for training-free open-vocabulary
remote sensing segmentation.

SpecGate keeps a frozen SAM 3 unchanged and decides, before any target image
is read, which post-hoc operators to apply. The decision uses only the dataset
specification: ground sampling distance, label semantics, the background
rule, the decision threshold and the vocabulary size.

The paper is under review. This repository contains the specification gate
and the post-hoc operators.

## Install

```bash
git clone https://github.com/anticipate218/SpecGate.git
cd SpecGate
pip install -e .            # the gate only, no dependencies
pip install -e ".[torch]"   # also the operators and PAMR
```

## Usage

Choose the operators for a dataset:

```python
from specgate import DatasetSpec, select_modules

spec = DatasetSpec(gsd=0.30, parcel_scale=True, bg_scored=False, theta=0.5, k_max=3)
select_modules(spec)
# {'sep': True, 'tta': True, 'mse': True, 'pamr': True, 'bias_correct': False}
```

Apply the post-hoc stage to the evidence maps of SAM 3:

```python
from specgate.ops import posthoc

# evidence: [Q, H, W] one map per prompt, after flip and scale aggregation
# class_to_prompts: prompt indices of each class, e.g. [[0], [1, 2], [3]]
labels = posthoc(evidence, class_to_prompts, select_modules(spec),
                 theta=0.5, bg_index=0, image=rgb)   # rgb: [3, H, W] in [0, 1]
```

`specgate.ops` also provides `sep_pool`, `class_scores`, `tta_mean`,
`mse_max` and `decide`; `specgate.pamr` provides `PAMR` and `paper_pamr()`.

From the command line:

```bash
python -m specgate gate --gsd 0.3 --parcel --theta 0.5 --k-max 3
python -m specgate benchmarks    # the decisions for the ten benchmarks of the paper
```

## Rules

| Operator | Runs when | Constants |
|---|---|---|
| Synonym pooling (SEP), flip aggregation (TTA) | always | tau = 0.07 |
| Multi-scale evidence (MSE), refinement (PAMR) | gsd >= gamma and parcel-scale labels | gamma = 0.2 m |
| Bias correction | background is scored and tau * ln(k_max) >= kappa * theta | kappa = 0.5 |

## Tests

```bash
pip install -e ".[test]"
pytest
```

## License

MIT. `specgate/pamr.py` is adapted from
[1-stage-wseg](https://github.com/visinf/1-stage-wseg) (Apache-2.0).

## Citation

A citation will be added after the review.
