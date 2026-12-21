import math

import pytest

torch = pytest.importorskip("torch")

from specgate import BENCHMARKS, select_modules  # noqa: E402
from specgate.ops import class_scores, decide, mse_max, posthoc, sep_pool, tta_mean  # noqa: E402
from specgate.pamr import PAMR  # noqa: E402

TAU = 0.07


def test_sep_bounds():
    """Proposition 1: max <= lse <= max + tau ln k."""
    torch.manual_seed(0)
    stack = torch.rand(3, 32, 32)
    m = stack.amax(0)
    p = sep_pool(stack, TAU)
    assert torch.all(p >= m - 1e-6)
    assert torch.all(p <= m + TAU * math.log(3) + 1e-6)


def test_sep_upper_bound_reached_by_equal_synonyms():
    stack = torch.full((4, 8, 8), 0.3)
    assert torch.allclose(sep_pool(stack, TAU), stack[0] + TAU * math.log(4))


def test_bias_corrected_pooling_never_exceeds_max():
    torch.manual_seed(1)
    stack = torch.rand(5, 16, 16)
    assert torch.all(sep_pool(stack, TAU, bias_correct=True) <= stack.amax(0) + 1e-6)


def test_single_synonym_is_unchanged():
    stack = torch.rand(1, 8, 8)
    assert torch.equal(sep_pool(stack, TAU, bias_correct=True), stack[0])


def test_class_scores_and_aggregators():
    evidence = torch.rand(5, 8, 8)
    scores = class_scores(evidence, [[0], [1, 2], [3, 4]])
    assert scores.shape == (3, 8, 8)
    a, b = torch.rand(2, 4, 4), torch.rand(2, 4, 4)
    assert torch.allclose(tta_mean([a, b]), (a + b) / 2)
    assert torch.equal(mse_max([a, b]), torch.maximum(a, b))


def test_decide_sends_low_scores_to_background():
    scores = torch.tensor([[[0.05, 0.9]], [[0.04, 0.1]]])  # [C=2, 1, 2]
    labels = decide(scores, theta=0.1, bg_index=1)
    assert labels.tolist() == [[1, 0]]


def test_pamr_is_a_convex_combination():
    torch.manual_seed(2)
    image = torch.rand(1, 3, 24, 24)
    scores = torch.rand(1, 4, 24, 24)
    out = PAMR(num_iter=3, dilations=(1, 2))(image, scores)
    assert out.shape == scores.shape
    assert out.min() >= scores.min() - 1e-6 and out.max() <= scores.max() + 1e-6


def test_posthoc_runs_with_the_gate():
    torch.manual_seed(3)
    evidence = torch.rand(5, 24, 24)
    image = torch.rand(3, 24, 24)
    switches = select_modules(BENCHMARKS["LoveDA"])  # PAMR on
    refiner = PAMR(num_iter=2, dilations=(1, 2))
    labels = posthoc(evidence, [[0], [1, 2], [3, 4]], switches, theta=0.5,
                     image=image, refiner=refiner)
    assert labels.shape == (24, 24) and labels.dtype == torch.long
