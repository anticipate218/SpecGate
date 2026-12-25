"""Batched grounding with cached text embeddings for a fixed prompt set.

`Sam3Processor` handles one prompt per call and re-encodes it on every view.
Here the vocabulary is encoded once and all prompts of a view are grounded in
batched forward passes. The post-processing follows
`Sam3Processor._forward_grounding` (SAM 3, Meta).
"""

import torch

from sam3.model.data_misc import FindStage, interpolate


class FastGrounding:
    """Ground a fixed prompt set against one cached image in batched chunks."""

    def __init__(self, processor, prompts, chunk=0):
        self.p = processor
        self.model = processor.model
        self.device = processor.device
        self.prompts = list(prompts)
        # chunk <= 0 means one forward for the whole vocabulary.
        self.chunk = chunk if chunk and chunk > 0 else len(self.prompts)
        self._text = None
        self._find = {}

    def _text_cache(self):
        # Encode prompt by prompt: batching the text encoder shifts the embeddings
        # by about 1e-3, enough to move mask boundaries.
        if self._text is None:
            with torch.no_grad():
                outs = [self.model.backbone.forward_text([p], device=self.device)
                        for p in self.prompts]
            self._text = {
                "language_features": torch.cat([o["language_features"] for o in outs], dim=1),
                "language_mask": torch.cat([o["language_mask"] for o in outs], dim=0),
                "language_embeds": torch.cat([o["language_embeds"] for o in outs], dim=1),
            }
        return self._text

    def _find_stage(self, n):
        if n not in self._find:
            self._find[n] = FindStage(
                img_ids=torch.zeros(n, device=self.device, dtype=torch.long),
                text_ids=torch.arange(n, device=self.device, dtype=torch.long),
                input_boxes=None,
                input_boxes_mask=None,
                input_boxes_label=None,
                input_points=None,
                input_points_mask=None,
            )
        return self._find[n]

    @torch.inference_mode()
    def run(self, state):
        """Return one evidence dict per prompt, in vocabulary order."""
        text = self._text_cache()
        out = []
        for s in range(0, len(self.prompts), self.chunk):
            out.extend(self._run_chunk(state, text, s, min(s + self.chunk, len(self.prompts))))
        return out

    def _run_chunk(self, state, text, s, e):
        n = e - s
        # The fusion encoder adds in place, so the cached text slice is cloned.
        backbone_out = dict(state["backbone_out"])
        backbone_out["language_features"] = text["language_features"][:, s:e].clone()
        backbone_out["language_mask"] = text["language_mask"][s:e].clone()
        backbone_out["language_embeds"] = text["language_embeds"][:, s:e].clone()

        outputs = self.model.forward_grounding(
            backbone_out=backbone_out,
            find_input=self._find_stage(n),
            geometric_prompt=self.model._get_dummy_prompt(n),
            find_target=None,
        )
        return self._post(outputs, state, n)

    def _post(self, outputs, state, n):
        h, w = state["original_height"], state["original_width"]

        presence = outputs["presence_logit_dec"].sigmoid().reshape(n, -1)[:, :1]
        probs = (outputs["pred_logits"].sigmoid().reshape(n, -1, 1)
                 * presence.unsqueeze(1)).squeeze(-1)  # [n, nq]
        masks = outputs["pred_masks"]                   # [n, nq, H, W]
        sem = interpolate(outputs["semantic_seg"], (h, w),
                          mode="bilinear", align_corners=False).sigmoid()

        # Gather the kept instances of the whole chunk at once to avoid one GPU
        # sync per prompt; nonzero() is row-major, so each prompt stays contiguous.
        keep = probs > self.p.confidence_threshold
        idx = keep.nonzero(as_tuple=False)
        counts = keep.sum(1).tolist()
        pres = presence.squeeze(1).tolist()

        if idx.shape[0] > 0:
            sel = masks[idx[:, 0], idx[:, 1]].unsqueeze(1)
            sel = interpolate(sel, (h, w), mode="bilinear", align_corners=False).sigmoid()
            sel_scores = probs[idx[:, 0], idx[:, 1]]
        else:
            sel = masks.new_zeros((0, 1, h, w))
            sel_scores = probs.new_zeros((0,))

        res, off = [], 0
        for b in range(n):
            k = counts[b]
            res.append({
                "masks_logits": sel[off:off + k],
                "object_score": sel_scores[off:off + k],
                "semantic_mask_logits": sem[b:b + 1],
                "presence_score": pres[b],
            })
            off += k
        return res
