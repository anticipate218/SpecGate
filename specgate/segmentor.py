"""SpecGate inference on a frozen SAM 3 (Algorithm 1 of the paper).

Builds on SegEarth-OV-3, which provides the `sam3` package and the base
segmentor, so run it from a checkout of that repository. Stage A (the gate)
runs once when the model is built; Stage B runs for every image.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from mmengine.structures import PixelData
from mmseg.registry import MODELS
from PIL import Image

from segearthov3_segmentor import SegEarthOV3Segmentation
from specgate.fast_grounding import FastGrounding
from specgate.gate import GAMMA, KAPPA, TAU, DatasetSpec, select_modules
from specgate.ops import class_scores, decide, mse_max, tta_mean
from specgate.pamr import paper_pamr


@MODELS.register_module()
class SpecGateSegmentor(SegEarthOV3Segmentation):
    """SAM 3 with the specification-gated operators.

    `gsd` (metres), `parcel_scale` and `bg_scored` describe the dataset; the
    decision threshold (`prob_thd`) and the synonyms come from the usual config.
    `fast_chunk=-1` grounds all prompts of a view in one batch, `k > 0` uses
    batches of k prompts and 0 keeps the one-prompt-at-a-time processor.
    """

    def __init__(self, *args, gsd, parcel_scale, bg_scored, gamma=GAMMA, tau=TAU,
                 kappa=KAPPA, scales=(1024, 640), fast_chunk=-1, **kwargs):
        super().__init__(*args, **kwargs)
        query_idx = self.query_idx.tolist()
        self.class_to_prompts = [[q for q, c in enumerate(query_idx) if c == k]
                                 for k in range(self.num_cls)]
        spec = DatasetSpec(gsd=gsd, parcel_scale=parcel_scale, bg_scored=bg_scored,
                           theta=self.prob_thd,
                           k_max=max(len(p) for p in self.class_to_prompts))
        self.switches = select_modules(spec, gamma=gamma, tau=tau, kappa=kappa)
        self.tau = tau
        self.scales = tuple(scales)
        self.pamr = paper_pamr().to(self.device) if self.switches["pamr"] else None
        self.fast = (FastGrounding(self.processor, self.query_words, chunk=fast_chunk)
                     if fast_chunk else None)

    def _content_scales(self, image):
        """R_s of the paper: shrink the image content, then restore its size."""
        if not self.switches["mse"]:
            yield image
            return
        w, h = image.size
        native_done = False
        for s in self.scales:
            if s < max(w, h):
                small = image.resize((max(1, int(w * s / max(w, h))),
                                      max(1, int(h * s / max(w, h)))), Image.BILINEAR)
                yield small.resize((w, h), Image.BILINEAR)
            elif not native_done:
                native_done = True
                yield image

    def _prompt_score(self, evidence, h, w):
        """One prompt: max of instance and semantic evidence, times presence."""
        score = torch.zeros((h, w), device=self.device)
        masks = evidence["masks_logits"]
        if self.use_transformer_decoder and masks.shape[0] > 0:
            objects = evidence["object_score"].float().view(-1, 1, 1)
            score = (masks.float()[:, 0] * objects).amax(0)
        if self.use_sem_seg:
            score = torch.max(score, evidence["semantic_mask_logits"].float()[0, 0])
        if self.use_presence_score:
            score = score * float(evidence["presence_score"])
        return score

    def _view_scores(self, view):
        """Evidence [Q, h, w] of one view."""
        if self.fast is None:
            return super()._inference_single_view(view)
        w, h = view.size
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            results = self.fast.run(self.processor.set_image(view))
            return torch.stack([self._prompt_score(r, h, w) for r in results])

    def _inference_single_view(self, image):
        """Lines 6-12: average the flips within a scale, then maximise over scales.

        The base class also calls this once per window in sliding inference.
        """
        per_scale = []
        for view in self._content_scales(image):
            direct = self._view_scores(view)
            mirrored = self._view_scores(view.transpose(Image.FLIP_LEFT_RIGHT))
            per_scale.append(tta_mean([direct, mirrored.flip(-1)]))
        return mse_max(per_scale)

    def predict(self, inputs, data_samples):
        for sample in data_samples:
            image = Image.open(sample.metainfo["img_path"]).convert("RGB")
            ori_shape = sample.metainfo["ori_shape"]
            if self.slide_crop > 0 and self.slide_crop < max(image.size):
                evidence = self.slide_inference(image, self.slide_stride, self.slide_crop)
            else:
                evidence = self._inference_single_view(image)
            if evidence.shape[-2:] != ori_shape:
                evidence = F.interpolate(evidence[None], size=ori_shape, mode="bilinear",
                                         align_corners=False)[0]

            # Lines 13-17: synonym pooling, bias correction, refinement, decision.
            scores = class_scores(evidence, self.class_to_prompts, self.tau,
                                  bias_correct=self.switches["bias_correct"])
            if self.pamr is not None:
                rgb = torch.from_numpy(np.array(image.resize(ori_shape[::-1]))).float()
                rgb = rgb.permute(2, 0, 1).to(self.device) / 255.0
                scores = self.pamr(rgb[None], scores[None])[0]
            labels = decide(scores, self.prob_thd, self.bg_idx)
            sample.set_data({"seg_logits": PixelData(data=scores),
                             "pred_sem_seg": PixelData(data=labels[None])})
        return data_samples
