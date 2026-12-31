"""Dense question encoder wrapper (pretrained contrastive sentence encoder)."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .graph import strip_markers


class DenseEncoder:
    def __init__(self, model_path: str, device: str | None = None, batch_size: int = 64):
        self.model_path = model_path
        self.batch_size = batch_size
        self.device = device
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        if self.model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, local_files_only=True)
        self.model = AutoModel.from_pretrained(self.model_path, local_files_only=True).to(self.device)
        self.model.eval()

    def encode(self, texts: Sequence[str], show_progress: bool = False) -> np.ndarray:
        self.load()
        import torch
        import torch.nn.functional as F

        output = []
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            from tqdm.auto import tqdm

            iterator = tqdm(iterator, desc="encode", leave=False)
        for start in iterator:
            batch = [strip_markers(str(x)) for x in texts[start : start + self.batch_size]]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                hidden = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
                pooled = F.normalize(pooled, p=2, dim=1)
            output.append(pooled.float().cpu().numpy())
        if not output:
            return np.zeros((0, 384), dtype=np.float32)
        return np.concatenate(output, axis=0)
