# Adapted from https://github.com/visinf/1-stage-wseg (models/mods/pamr.py),
# Copyright 2020 TU Darmstadt, licensed under the Apache License 2.0.
# Changes: the four kernel classes are folded into one gather of the dilated
# 3x3 window, defaults follow the SpecGate paper (T = 10, D = {1,...,24}),
# and the affinity is exposed separately. The arithmetic is unchanged.
"""Pixel-adaptive mask refinement (Araslanov and Roth, CVPR 2020)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

_NEIGHBOURS = [0, 1, 2, 3, 5, 6, 7, 8]  # 3x3 window without its centre, row-major
_CENTRE = 4


class PAMR(nn.Module):
    """Diffuse class scores along paths of similar colour.

    For pixel u and offsets r = d * a (d in `dilations`, a one of the 8 unit
    directions), the affinity logits are the channel-averaged colour
    differences |I(u + r) - I(u)| divided by 0.1 times the local standard
    deviation; a softmax over the offsets gives the weights alpha(u, r), and
    the scores are replaced by the alpha-weighted mean of their neighbours
    `num_iter` times. The weights depend on the image only.
    """

    def __init__(self, num_iter: int = 10, dilations=(1, 2, 4, 8, 12, 24)):
        super().__init__()
        self.num_iter = int(num_iter)
        self.dilations = tuple(int(d) for d in dilations)
        window = torch.eye(9).view(9, 1, 3, 3)
        self.register_buffer("window", window, persistent=False)
        self.register_buffer("neighbours", window[_NEIGHBOURS], persistent=False)

    def _gather(self, x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        """[B, K, H, W] -> [B, K, n * len(dilations), H, W] window samples."""
        b, k, h, w = x.shape
        x = x.reshape(b * k, 1, h, w)
        out = [F.conv2d(F.pad(x, [d] * 4, mode="replicate"), kernel, dilation=d)
               for d in self.dilations]
        return torch.cat(out, 1).view(b, k, -1, h, w)

    def affinity(self, image: torch.Tensor) -> torch.Tensor:
        """Weights alpha [B, 1, 8 * len(dilations), H, W] from an RGB image [B, 3, H, W]."""
        b, c, h, w = image.shape
        s = self._gather(image, self.window).view(b, c, len(self.dilations), 9, h, w)
        std = s.flatten(2, 3).std(2, keepdim=True)
        diff = (s[:, :, :, _CENTRE:_CENTRE + 1] - s[:, :, :, _NEIGHBOURS]).abs().flatten(2, 3)
        logits = (-diff / (1e-8 + 0.1 * std)).mean(1, keepdim=True)
        return F.softmax(logits, dim=2)

    def forward(self, image: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        """Refine `scores` [B, C, h, w] with `image` [B, 3, H, W]; returns [B, C, H, W]."""
        scores = F.interpolate(scores, size=image.shape[-2:], mode="bilinear",
                               align_corners=True)
        alpha = self.affinity(image)
        for _ in range(self.num_iter):
            scores = (self._gather(scores, self.neighbours) * alpha).sum(2)
        return scores


def paper_pamr() -> PAMR:
    """PAMR with the settings of the paper: T = 10, D = {1, 2, 4, 8, 12, 24}."""
    return PAMR(num_iter=10, dilations=(1, 2, 4, 8, 12, 24))
