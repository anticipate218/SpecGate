"""Post-hoc operators on SAM 3 evidence maps (PyTorch).

Shapes: an evidence stack is [Q, H, W] (one map per text prompt), class
scores are [C, H, W]. All operators are deterministic and have no weights.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch

from specgate.gate import TAU


def sep_pool(stack: torch.Tensor, tau: float = TAU, bias_correct: bool = False) -> torch.Tensor:
    """Synonym evidence pooling: tau * logsumexp(stack / tau) over the synonyms.

    `stack` is [k, H, W]. With k = 1 the single map is returned unchanged.
    The result lies in [max, max + tau * ln k]; with `bias_correct` the bound
    tau * ln k is subtracted, so the result never exceeds the hard maximum.
    """
    k = stack.shape[0]
    if k == 1:
        return stack[0]
    pooled = tau * torch.logsumexp(stack / tau, dim=0)
    if bias_correct:
        pooled = pooled - tau * math.log(k)
    return pooled


def class_scores(evidence: torch.Tensor, class_to_prompts: Sequence[Sequence[int]],
                 tau: float = TAU, bias_correct: bool = False) -> torch.Tensor:
    """Pool per-prompt evidence [Q, H, W] into per-class scores [C, H, W].

    `class_to_prompts[c]` lists the prompt indices of class c (its synonyms).
    """
    return torch.stack([sep_pool(evidence[list(idx)], tau, bias_correct)
                        for idx in class_to_prompts])


def tta_mean(views: Sequence[torch.Tensor]) -> torch.Tensor:
    """Flip aggregation: mean of the views, already mapped back to the image frame."""
    return torch.stack(list(views)).mean(0)


def mse_max(scales: Sequence[torch.Tensor]) -> torch.Tensor:
    """Multi-scale evidence: element-wise maximum over content scales."""
    return torch.stack(list(scales)).amax(0)


def decide(scores: torch.Tensor, theta: float, bg_index: int = 0) -> torch.Tensor:
    """Arg-max labels; pixels whose best score is below `theta` become background."""
    labels = scores.argmax(0)
    labels[scores.amax(0) < theta] = bg_index
    return labels


def posthoc(evidence: torch.Tensor, class_to_prompts: Sequence[Sequence[int]],
            switches: Mapping[str, bool], theta: float, bg_index: int = 0,
            image: torch.Tensor | None = None, tau: float = TAU,
            refiner: torch.nn.Module | None = None) -> torch.Tensor:
    """The post-hoc stage of SpecGate (Algorithm 1, lines 13-17).

    evidence  [Q, H, W] aggregated evidence (after TTA and, if switched on, MSE)
    switches  output of `specgate.select_modules`
    image     [3, H, W] RGB in [0, 1]; needed only when switches['pamr'] is True
    refiner   a PAMR module; defaults to `specgate.pamr.paper_pamr()`
    Returns the label map [H, W].
    """
    scores = class_scores(evidence, class_to_prompts, tau,
                          bias_correct=bool(switches.get("bias_correct", False)))
    if switches.get("pamr", False):
        if image is None:
            raise ValueError("PAMR is switched on: pass the RGB image")
        if refiner is None:
            from specgate.pamr import paper_pamr
            refiner = paper_pamr().to(scores.device)
        scores = refiner(image[None].to(scores), scores[None])[0]
    return decide(scores, theta, bg_index)
