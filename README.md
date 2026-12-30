# SpecGate

Specification-guided modular inference for training-free open-vocabulary
remote sensing segmentation.

SpecGate keeps a frozen SAM 3 unchanged and decides, before any target image
is read, which post-hoc operators to apply. The decision uses only the dataset
specification: ground sampling distance, label semantics, the background
rule, the decision threshold and the vocabulary size.

The paper is under review. This repository contains the model. The complete
code, including the inference and evaluation code and the configurations of the
ten benchmarks, will be released here.

| File | Contents |
|---|---|
| `specgate/segmentor.py` | the network: frozen SAM 3 and Algorithm 1 of the paper |
| `specgate/fast_grounding.py` | batched grounding with cached text embeddings |
| `specgate/gate.py` | the specification gate |
| `specgate/ops.py`, `specgate/pamr.py` | synonym pooling, bias correction, aggregation, PAMR |
| `specgate/benchmarks.py` | specifications of the ten benchmarks |

## Install

```bash
git clone https://github.com/anticipate218/SpecGate.git
cd SpecGate
pip install -e .            # the gate only, no dependencies
pip install -e ".[torch]"   # also the operators and PAMR
```

## Run on SAM 3

The segmentor builds on
[SegEarth-OV-3](https://github.com/earth-insights/SegEarth-OV-3) (tested at
commit `87e5cc1`).

1. Set up SegEarth-OV-3 and your datasets as its README describes, with the
   SAM 3 weights at `weights/sam3/sam3.pt`.
2. Install SpecGate into the same environment: `pip install -e path/to/SpecGate`.
3. Add a config such as `configs/specgate_loveda.py` in SegEarth-OV-3:

   ```python
   _base_ = './cfg_loveda.py'
   custom_imports = dict(imports=['specgate.segmentor'])
   model = dict(type='SpecGateSegmentor', gsd=0.3, parcel_scale=True, bg_scored=True)
   ```

4. From the SegEarth-OV-3 folder, run `python eval.py configs/specgate_loveda.py`.

`gsd` is in metres, `parcel_scale` says whether the labels are land-cover
parcels, and `bg_scored` whether background counts in the metric. The model
derives the operator switches from these, the threshold and the vocabulary.

## Gate and operators alone

```python
from specgate import DatasetSpec, select_modules

spec = DatasetSpec(gsd=0.30, parcel_scale=True, bg_scored=False, theta=0.5, k_max=3)
select_modules(spec)
# {'sep': True, 'tta': True, 'mse': True, 'pamr': True, 'bias_correct': False}
```

```python
from specgate.ops import posthoc

# evidence: [Q, H, W] one map per prompt, after flip and scale aggregation
# class_to_prompts: prompt indices of each class, e.g. [[0], [1, 2], [3]]
labels = posthoc(evidence, class_to_prompts, select_modules(spec),
                 theta=0.5, bg_index=0, image=rgb)   # rgb: [3, H, W] in [0, 1]
```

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
[1-stage-wseg](https://github.com/visinf/1-stage-wseg) (Apache-2.0), and the
post-processing in `specgate/fast_grounding.py` follows SAM 3 (SAM License).
SAM 3 and SegEarth-OV-3 are not included.

## Citation

A citation will be added after the review.
