#!/usr/bin/env python3
"""独立加载微调 CodeSage final_model；不依赖研究阶段训练脚本。"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

# Machine-specific paths must not be stored in the Skill. Set CODESAGE_MODEL_PATH
# or pass --model-path when invoking an index/search command.
DEFAULT_MODEL_PATH = os.environ.get("CODESAGE_MODEL_PATH", "")


def _fingerprint(path: Path) -> str:
    digest = hashlib.sha256()
    for name in ("triplet_config.json", "config.json", "pytorch_model.bin"):
        item = path / name
        stat = item.stat()
        digest.update(name.encode())
        digest.update(str(stat.st_size).encode())
        digest.update(str(stat.st_mtime_ns).encode())
        if name.endswith(".json"):
            digest.update(item.read_bytes())
    return digest.hexdigest()


class CodeSageEmbedder:
    """加载冻结 CodeSage encoder 与 residual projection，并输出 L2 向量。"""

    name = "codesage-frozen-hardneg-infonce"

    def __init__(self, model_path: str | Path = DEFAULT_MODEL_PATH, dtype: str = "auto", device: str = "auto") -> None:
        if not str(model_path).strip():
            raise ValueError("CodeSage model path is empty; set CODESAGE_MODEL_PATH or pass --model-path")
        original_sys_path = list(sys.path)
        working_directory = Path.cwd().resolve()
        sys.path[:] = [
            entry
            for entry in sys.path
            if entry and Path(entry).expanduser().resolve() != working_directory
        ]
        try:
            try:
                import torch
                import torch.nn as nn
                from transformers import AutoConfig, AutoModel, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError("加载 CodeSage 需要 torch、transformers 和 numpy") from exc
        finally:
            sys.path[:] = original_sys_path

        self.torch = torch
        self.nn = nn
        self.model_path = Path(model_path).expanduser().resolve()
        config_path = self.model_path / "triplet_config.json"
        weights_path = self.model_path / "pytorch_model.bin"
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(f"CodeSage final_model 不完整: {self.model_path}")
        self.triplet_config = json.loads(config_path.read_text(encoding="utf-8"))
        self.max_seq_len = int(self.triplet_config.get("max_seq_len", 512))
        self.hidden_size = int(self.triplet_config.get("hidden_size", 2048))
        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available() else ("cpu" if device == "auto" else device)
        )
        torch_dtype = {
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }.get(dtype)
        base_model = Path(self.triplet_config.get("base_model_dir", ""))
        if not base_model.is_dir():
            raise FileNotFoundError(f"CodeSage 基础模型不存在: {base_model}")

        class ResidualProjectionHead(nn.Module):
            def __init__(inner_self) -> None:
                super().__init__()
                bottleneck = int(self.triplet_config.get("projection_bottleneck_size", 512))
                inner_self.down = nn.Linear(self.hidden_size, bottleneck, bias=False)
                inner_self.activation = nn.GELU()
                inner_self.dropout = nn.Dropout(float(self.triplet_config.get("projection_dropout_rate", 0.05)))
                inner_self.up = nn.Linear(bottleneck, self.hidden_size, bias=False)
                inner_self.residual_scale = float(self.triplet_config.get("projection_residual_scale", 0.2))

            def forward(inner_self, inputs):
                update = inner_self.up(inner_self.dropout(inner_self.activation(inner_self.down(inputs))))
                return inputs + inner_self.residual_scale * update

        model_config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, add_eos_token=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.encoder = AutoModel.from_pretrained(
            base_model, trust_remote_code=True, config=model_config, torch_dtype=torch_dtype
        )
        self.projection_head = ResidualProjectionHead()

        state = torch.load(weights_path, map_location="cpu")
        encoder_state = {key.removeprefix("encoder."): value for key, value in state.items() if key.startswith("encoder.")}
        projection_state = {
            key.removeprefix("projection_head."): value
            for key, value in state.items()
            if key.startswith("projection_head.")
        }
        missing, unexpected = self.encoder.load_state_dict(encoder_state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"CodeSage encoder 权重不兼容: missing={missing[:5]}, unexpected={unexpected[:5]}")
        self.projection_head.load_state_dict(projection_state, strict=True)
        self.encoder.to(self.device).eval()
        projection_dtype = next(self.encoder.parameters()).dtype
        self.projection_head.to(device=self.device, dtype=projection_dtype).eval()
        self.dimension = self.hidden_size
        self.dtype = dtype
        self.fingerprint = _fingerprint(self.model_path)

    def _mean_pool(self, hidden, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(hidden.size()).float()
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        rows = []
        with self.torch.inference_mode():
            for start in range(0, len(texts), max(1, batch_size)):
                encoded = self.tokenizer(
                    list(texts[start : start + max(1, batch_size)]),
                    truncation=True,
                    max_length=self.max_seq_len,
                    padding=True,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                try:
                    outputs = self.encoder(**encoded)
                except TypeError:
                    outputs = self.encoder(encoded["input_ids"])
                if isinstance(outputs, self.torch.Tensor):
                    value = outputs
                elif isinstance(outputs, (tuple, list)):
                    value = outputs[0]
                elif getattr(outputs, "pooler_output", None) is not None:
                    value = outputs.pooler_output
                else:
                    value = outputs.last_hidden_state
                if value.ndim == 3:
                    mask = encoded.get("attention_mask", self.torch.ones_like(encoded["input_ids"]))
                    value = self._mean_pool(value, mask)
                value = value.to(next(self.projection_head.parameters()).dtype)
                value = self.nn.functional.normalize(self.projection_head(value), p=2, dim=-1)
                rows.append(value.float().cpu().numpy())
        return np.concatenate(rows, axis=0).astype(np.float32, copy=False)

    def config(self) -> dict[str, object]:
        return {
            "name": self.name,
            "model_path": str(self.model_path),
            "base_model_dir": self.triplet_config.get("base_model_dir", ""),
            "dtype": self.dtype,
            "dimension": self.dimension,
            "fingerprint": self.fingerprint,
        }


class DeterministicTestEmbedder:
    """仅供单元测试显式使用，禁止替代生产 CodeSage。"""

    name = "deterministic-test"
    fingerprint = "deterministic-test-v2-d32"
    dimension = 32

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        del batch_size
        rows = []
        for text in texts:
            values = np.frombuffer(hashlib.sha256(str(text).encode()).digest(), dtype=np.uint8).astype(np.float32) - 127.5
            rows.append(values / max(float(np.linalg.norm(values)), np.finfo(np.float32).eps))
        return np.stack(rows) if rows else np.empty((0, self.dimension), dtype=np.float32)

    def config(self) -> dict[str, object]:
        return {"name": self.name, "dimension": self.dimension, "fingerprint": self.fingerprint}


__all__ = ["CodeSageEmbedder", "DEFAULT_MODEL_PATH", "DeterministicTestEmbedder"]
