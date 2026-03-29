from __future__ import annotations

# ===== BEGIN GENERATED SECTION: CONFIG =====


import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any


VALID_ACTIVATION_MODES = ("relu2", "leaky_relu2")
VALID_QAT_MODES = ("off", "ste", "soft_round")
VALID_EXPORT_QUANTIZERS = ("rowclip_int6",)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_tuple_int(name: str, default: tuple[int, ...]) -> tuple[int, ...]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _env_tuple_float(name: str, default: tuple[float, ...]) -> tuple[float, ...]:
    raw = os.environ.get(name)
    if not raw:
        return default
    return tuple(float(part.strip()) for part in raw.split(",") if part.strip())


def _env_str(name: str, default: str) -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip()


def _validate_choice(name: str, value: str, valid: tuple[str, ...]) -> None:
    if value not in valid:
        raise ValueError(f"{name}={value!r} must be one of {', '.join(valid)}")


@dataclass
class DataConfig:
    data_path: str = os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024")
    tokenizer_path: str = os.environ.get("TOKENIZER_PATH", "./data/tokenizers/fineweb_1024_bpe.model")
    vocab_size: int = int(os.environ.get("VOCAB_SIZE", 1024))
    train_glob: str = field(init=False)
    val_glob: str = field(init=False)

    def __post_init__(self) -> None:
        self.train_glob = os.path.join(self.data_path, "fineweb_train_*.bin")
        self.val_glob = os.path.join(self.data_path, "fineweb_val_*.bin")


@dataclass
class ModelConfig:
    num_layers: int = int(os.environ.get("NUM_LAYERS", 14))
    model_dim: int = int(os.environ.get("MODEL_DIM", 512))
    num_heads: int = int(os.environ.get("NUM_HEADS", 8))
    num_kv_heads: int = int(os.environ.get("NUM_KV_HEADS", 4))
    mlp_mult: float = float(os.environ.get("MLP_MULT", 2.5))
    activation_mode: str = _env_str("ACTIVATION_MODE", "leaky_relu2").lower()
    tie_embeddings: bool = _env_bool("TIE_EMBEDDINGS", True)
    tied_embed_init_std: float = float(os.environ.get("TIED_EMBED_INIT_STD", 0.005))
    rope_base: float = float(os.environ.get("ROPE_BASE", 10000.0))
    rope_dims: int = int(os.environ.get("ROPE_DIMS", 16))
    qk_gain_init: float = float(os.environ.get("QK_GAIN_INIT", 1.5))
    logit_softcap: float = float(os.environ.get("LOGIT_SOFTCAP", 30.0))
    xsa_last_n: int = int(os.environ.get("XSA_LAST_N", 6))
    ln_scale: bool = _env_bool("LN_SCALE", True)
    ve_enabled: bool = _env_bool("VE_ENABLED", True)
    ve_dim: int = int(os.environ.get("VE_DIM", 128))
    ve_layers: tuple[int, ...] = field(default_factory=lambda: _env_tuple_int("VE_LAYERS", (9, 10)))
    lower_replace_layers: int = int(os.environ.get("LOWER_REPLACE_LAYERS", 0))
    local_shared_blocks: int = int(os.environ.get("LOCAL_SHARED_BLOCKS", 4))
    local_kernel_size: int = int(os.environ.get("LOCAL_KERNEL_SIZE", 5))
    use_unet_skips: bool = field(default_factory=lambda: _env_bool("USE_UNET_SKIPS", True))
    use_flash_attn: bool = _env_bool("USE_FLASH_ATTN", True)
    glu_values: bool = _env_bool("GLU_VALUES", True)
    leaky_relu_slope: float = float(os.environ.get("LEAKY_RELU_SLOPE", 0.9))

    def __post_init__(self) -> None:
        if self.lower_replace_layers > 0 and "USE_UNET_SKIPS" not in os.environ:
            self.use_unet_skips = False
        _validate_choice("ACTIVATION_MODE", self.activation_mode, VALID_ACTIVATION_MODES)
        if not 0.0 < self.leaky_relu_slope <= 1.0:
            raise ValueError("LEAKY_RELU_SLOPE must be in (0, 1]")


@dataclass
class TrainConfig:
    run_id: str = os.environ.get("RUN_ID", str(uuid.uuid4()))
    seed: int = int(os.environ.get("SEED", 1337))
    iterations: int = int(os.environ.get("ITERATIONS", 20000))
    warmup_steps: int = int(os.environ.get("WARMUP_STEPS", 20))
    warmdown_iters: int = int(os.environ.get("WARMDOWN_ITERS", 3500))
    train_batch_tokens: int = int(os.environ.get("TRAIN_BATCH_TOKENS", 786432))
    train_seq_len: int = int(os.environ.get("TRAIN_SEQ_LEN", 2048))
    max_wallclock_seconds: float = float(os.environ.get("MAX_WALLCLOCK_SECONDS", 600.0))
    val_loss_every: int = int(os.environ.get("VAL_LOSS_EVERY", 4000))
    train_log_every: int = int(os.environ.get("TRAIN_LOG_EVERY", 500))
    val_batch_size: int = int(os.environ.get("VAL_BATCH_SIZE", 524288))
    tied_embed_lr: float = float(os.environ.get("TIED_EMBED_LR", 0.035))
    matrix_lr: float = float(os.environ.get("MATRIX_LR", 0.025))
    scalar_lr: float = float(os.environ.get("SCALAR_LR", 0.025))
    head_lr: float = float(os.environ.get("HEAD_LR", 0.008))
    beta1: float = float(os.environ.get("BETA1", 0.9))
    beta2: float = float(os.environ.get("BETA2", 0.95))
    adam_eps: float = float(os.environ.get("ADAM_EPS", 1e-8))
    muon_momentum: float = float(os.environ.get("MUON_MOMENTUM", 0.99))
    muon_momentum_warmup_start: float = float(os.environ.get("MUON_MOMENTUM_WARMUP_START", 0.92))
    muon_momentum_warmup_steps: int = int(os.environ.get("MUON_MOMENTUM_WARMUP_STEPS", 1500))
    muon_backend_steps: int = int(os.environ.get("MUON_BACKEND_STEPS", 5))
    muon_banking_enabled: bool = _env_bool("MUON_BANKING_ENABLED", True)
    muon_bank_min_tensors: int = int(os.environ.get("MUON_BANK_MIN_TENSORS", 2))
    muon_wd: float = float(os.environ.get("MUON_WD", 0.04))
    adam_wd: float = float(os.environ.get("ADAM_WD", 0.04))
    grad_clip_norm: float = float(os.environ.get("GRAD_CLIP_NORM", 0.3))
    qat_mode: str = _env_str(
        "QAT_MODE",
        "soft_round" if "QAT_ENABLED" not in os.environ else ("ste" if _env_bool("QAT_ENABLED", False) else "off"),
    ).lower()
    qat_start_threshold: float = float(os.environ.get("QAT_START_THRESHOLD", os.environ.get("LATE_QAT_THRESHOLD", "0.20")))
    qat_enabled: bool = field(init=False)
    late_qat_threshold: float = field(init=False)
    enable_compile: bool = _env_bool("ENABLE_COMPILE", True)
    skip_export: bool = _env_bool("SKIP_EXPORT", False)
    skip_roundtrip_eval: bool = _env_bool("SKIP_ROUNDTRIP_EVAL", False)
    skip_sliding_eval: bool = _env_bool("SKIP_SLIDING_EVAL", False)
    out_dir: str = os.environ.get("OUT_DIR", "logs")

    def __post_init__(self) -> None:
        _validate_choice("QAT_MODE", self.qat_mode, VALID_QAT_MODES)
        if self.muon_bank_min_tensors <= 0:
            raise ValueError("MUON_BANK_MIN_TENSORS must be positive")
        self.qat_enabled = self.qat_mode != "off"
        self.late_qat_threshold = self.qat_start_threshold


@dataclass
class EvalConfig:
    eval_seq_len: int = int(os.environ.get("EVAL_SEQ_LEN", 2048))
    sliding_stride: int = int(os.environ.get("EVAL_STRIDE", 64))
    eval_batch_seqs: int = int(os.environ.get("EVAL_BATCH_SEQS", 32))
    val_max_seqs: int = int(os.environ.get("VAL_MAX_SEQS", 0))

    def __post_init__(self) -> None:
        pass


@dataclass
class ExportConfig:
    compressor: str = os.environ.get("EXPORT_COMPRESSOR", "zstd")
    zstd_level: int = int(os.environ.get("ZSTD_LEVEL", 22))
    export_quantizer: str = _env_str("EXPORT_QUANTIZER", "rowclip_int6").lower()
    int8_clip_percentile: float = float(os.environ.get("INT8_CLIP_PERCENTILE", 99.99984))
    int6_clip_percentiles: tuple[float, ...] = field(
        default_factory=lambda: _env_tuple_float("INT6_CLIP_PERCENTILES", (0.9990, 0.9995, 0.9999, 0.99999, 1.0))
    )
    fp32_name_patterns: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            pattern
            for pattern in os.environ.get(
                "FP32_NAME_PATTERNS",
                "attn_scale,attn_scales,mlp_scale,mlp_scales,resid_mix,resid_mixes,q_gain,skip_weight,skip_weights,smear,dtg_gate,ve_layer_scales,ve_shared.scale",
            ).split(",")
            if pattern
        )
    )
    fp16_name_patterns: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            pattern for pattern in os.environ.get("FP16_NAME_PATTERNS", "").split(",") if pattern
        )
    )
    int6_tensor_classes: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            part for part in os.environ.get("INT6_TENSOR_CLASSES", "attention,mlp,local_mixer").split(",") if part
        )
    )
    keep_float_max_numel: int = int(os.environ.get("KEEP_FLOAT_MAX_NUMEL", 65536))
    fail_fast_projected_size: bool = _env_bool("FAIL_FAST_PROJECTED_SIZE", True)
    submission_cap_bytes: int = int(os.environ.get("SUBMISSION_CAP_BYTES", 16000000))
    projected_size_margin_bytes: int = int(os.environ.get("PROJECTED_SIZE_MARGIN_BYTES", 262144))
    export_name: str = os.environ.get("EXPORT_NAME", "final_model.research_export.pt")

    def __post_init__(self) -> None:
        _validate_choice("EXPORT_QUANTIZER", self.export_quantizer, VALID_EXPORT_QUANTIZERS)

    def normalized_compressor(self) -> str:
        compressor = self.compressor.strip().lower()
        if compressor == "zstd":
            return "zstd"
        return "zlib"


def _validate_config(config: "ExperimentConfig") -> None:
    _validate_choice("ACTIVATION_MODE", config.model.activation_mode, VALID_ACTIVATION_MODES)
    _validate_choice("QAT_MODE", config.train.qat_mode, VALID_QAT_MODES)
    _validate_choice("EXPORT_QUANTIZER", config.export.export_quantizer, VALID_EXPORT_QUANTIZERS)
    config.train.qat_enabled = config.train.qat_mode != "off"
    config.train.late_qat_threshold = config.train.qat_start_threshold


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    @classmethod
    def from_env(cls) -> "ExperimentConfig":
        config = cls()
        _validate_config(config)
        return config

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

# ===== END GENERATED SECTION: CONFIG =====


# ===== BEGIN GENERATED SECTION: CORE =====


import copy
import glob
import hashlib
import io
import math
import os
import threading
import time
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn


try:
    import zstandard as zstd
except ImportError:  # pragma: no cover - optional dependency
    zstd = None

try:
    from flash_attn_interface import flash_attn_func as flash_attn_3_func
except ImportError:  # pragma: no cover - optional dependency
    flash_attn_3_func = None

try:
    from liger_kernel.ops.rms_norm import LigerRMSNormFunction
    from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction
    _liger_available = True
except ImportError:  # pragma: no cover - optional dependency
    _liger_available = False


DATAFILE_MAGIC = 20240520
DATAFILE_VERSION = 1
CONTROL_NAME_PATTERNS = (
    "attn_scale",
    "attn_scales",
    "mlp_scale",
    "mlp_scales",
    "resid_mix",
    "resid_mixes",
    "q_gain",
    "skip_weight",
    "skip_weights",
    "smear",
    "dtg_gate",
    "ve_layer_scales",
    "ve_shared.scale",
)


@dataclass
class EvalResult:
    val_loss: float
    val_bpb: float
    eval_ms: float
    stride: int | None = None
    eval_seq_len: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tensor_nbytes(t: Tensor) -> int:
    return int(t.numel()) * int(t.element_size())


def tensor_max_abs_error(a: Tensor, b: Tensor) -> float:
    if a.numel() == 0 and b.numel() == 0:
        return 0.0
    return float((a.float() - b.float()).abs().max().item())


def _compress_bytes(raw: bytes, config: ExportConfig) -> bytes:
    if config.normalized_compressor() == "zstd" and zstd is not None:
        return zstd.ZstdCompressor(level=config.zstd_level).compress(raw)
    return zlib.compress(raw, 9)


def _decompress_bytes(blob: bytes, config: ExportConfig, compressor: str | None = None) -> bytes:
    preferred = (compressor or config.normalized_compressor()).strip().lower()
    if preferred == "zstd":
        candidates = ("zstd", "zlib")
    else:
        candidates = ("zlib", "zstd")
    last_error: Exception | None = None
    for candidate in candidates:
        try:
            if candidate == "zstd":
                if zstd is None:
                    continue
                return zstd.ZstdDecompressor().decompress(blob)
            return zlib.decompress(blob)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    if last_error is not None:
        raise last_error
    raise RuntimeError("No decompressor available for export blob")


def zeropower_via_newtonschulz5(g: Tensor, steps: int = 10, eps: float = 1e-7) -> Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    was_2d = g.ndim == 2
    if was_2d:
        g = g.unsqueeze(0)
    x = g.bfloat16()
    x /= x.norm(dim=(-2, -1), keepdim=True) + eps
    transposed = g.size(-2) > g.size(-1)
    if transposed:
        x = x.mT
    for _ in range(steps):
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * a_mat @ a_mat
        x = a * x + b_mat @ x
    if transposed:
        x = x.mT
    return x.squeeze(0) if was_2d else x


class Muon(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float,
        momentum: float,
        backend_steps: int,
        nesterov: bool = True,
        weight_decay: float = 0.0,
        banking_enabled: bool = False,
        bank_min_tensors: int = 2,
    ):
        super().__init__(
            params,
            dict(
                lr=lr,
                momentum=momentum,
                backend_steps=backend_steps,
                nesterov=nesterov,
                weight_decay=weight_decay,
                banking_enabled=banking_enabled,
                bank_min_tensors=bank_min_tensors,
            ),
        )
        self._bank_summary_cache: list[dict[str, Any]] | None = None

    def describe_banks(self) -> list[dict[str, Any]]:
        if self._bank_summary_cache is not None:
            return self._bank_summary_cache
        summaries: list[dict[str, Any]] = []
        for group in self.param_groups:
            params = [p for p in group["params"] if p.ndim == 2]
            if not params:
                continue
            by_shape: dict[tuple[int, int], list[Tensor]] = defaultdict(list)
            for param in params:
                by_shape[tuple(int(dim) for dim in param.shape)].append(param)
            min_bank = int(group.get("bank_min_tensors", 2))
            banking_enabled = bool(group.get("banking_enabled", False))
            for shape, tensors in sorted(by_shape.items()):
                banked = banking_enabled and len(tensors) >= min_bank
                summaries.append(
                    {
                        "shape": list(shape),
                        "count": len(tensors),
                        "banked": banked,
                    }
                )
        self._bank_summary_cache = summaries
        return summaries

    def _active_params_with_offsets(self, params: list[Tensor]) -> tuple[list[tuple[int, Tensor]], dict[int, int], int]:
        active: list[tuple[int, Tensor]] = []
        offsets: dict[int, int] = {}
        curr = 0
        for idx, param in enumerate(params):
            if param.grad is None:
                continue
            active.append((idx, param))
            offsets[idx] = curr
            curr += int(param.numel())
        return active, offsets, curr

    def _group_active_params(
        self,
        active_params: list[tuple[int, Tensor]],
        *,
        banking_enabled: bool,
        bank_min_tensors: int,
    ) -> list[dict[str, Any]]:
        by_shape: dict[tuple[int, int], list[tuple[int, Tensor]]] = defaultdict(list)
        ordered_groups: list[dict[str, Any]] = []
        singleton_groups: list[tuple[int, Tensor]] = []
        for idx, param in active_params:
            if param.ndim != 2:
                singleton_groups.append((idx, param))
                continue
            by_shape[tuple(int(dim) for dim in param.shape)].append((idx, param))

        for shape, items in sorted(by_shape.items()):
            if banking_enabled and len(items) >= bank_min_tensors:
                ordered_groups.append({"shape": shape, "items": items, "banked": True})
            else:
                singleton_groups.extend(items)
        for idx, param in singleton_groups:
            ordered_groups.append({"shape": tuple(int(dim) for dim in param.shape), "items": [(idx, param)], "banked": False})
        return ordered_groups

    def _compute_group_updates(
        self,
        items: list[tuple[int, Tensor]],
        *,
        momentum: float,
        nesterov: bool,
        backend_steps: int,
        world_size: int,
        rank: int,
    ) -> dict[int, Tensor]:
        local_indices: list[int] = []
        grad_batch: list[Tensor] = []
        buf_batch: list[Tensor] = []
        for local_pos, (_, param) in enumerate(items):
            if local_pos % world_size != rank:
                continue
            grad = param.grad
            if grad is None:
                continue
            state = self.state[param]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(grad)
            buf = state["momentum_buffer"]
            local_indices.append(local_pos)
            grad_batch.append(grad)
            buf_batch.append(buf)

        if not grad_batch:
            return {}

        grads = torch.stack([g.to(dtype=torch.bfloat16) for g in grad_batch], dim=0)
        bufs = torch.stack([b.to(dtype=torch.bfloat16) for b in buf_batch], dim=0)
        bufs.mul_(momentum).add_(grads)
        if nesterov:
            updates = grads.add(bufs, alpha=momentum)
        else:
            updates = bufs.clone()
        updates = zeropower_via_newtonschulz5(updates, steps=backend_steps)

        computed: dict[int, Tensor] = {}
        for batch_idx, local_pos in enumerate(local_indices):
            _, param = items[local_pos]
            self.state[param]["momentum_buffer"].copy_(bufs[batch_idx].to(dtype=param.dtype))
            computed[local_pos] = updates[batch_idx]
        return computed

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        distributed = dist.is_available() and dist.is_initialized()
        world_size = dist.get_world_size() if distributed else 1
        rank = dist.get_rank() if distributed else 0

        for group in self.param_groups:
            params = group["params"]
            if not params:
                continue
            lr = group["lr"]
            momentum = group["momentum"]
            backend_steps = group["backend_steps"]
            nesterov = group["nesterov"]
            banking_enabled = bool(group.get("banking_enabled", False))
            bank_min_tensors = int(group.get("bank_min_tensors", 2))
            active_params, offsets, total_params = self._active_params_with_offsets(params)
            if total_params == 0:
                continue
            updates_flat = torch.zeros(total_params, device=params[0].device, dtype=torch.bfloat16)
            active_groups = self._group_active_params(
                active_params,
                banking_enabled=banking_enabled,
                bank_min_tensors=bank_min_tensors,
            )
            for group_meta in active_groups:
                computed = self._compute_group_updates(
                    group_meta["items"],
                    momentum=momentum,
                    nesterov=nesterov,
                    backend_steps=backend_steps,
                    world_size=world_size,
                    rank=rank,
                )
                for local_pos, update in computed.items():
                    param_idx, param = group_meta["items"][local_pos]
                    scale = max(1.0, float(param.size(0)) / max(float(param.size(1)), 1.0)) ** 0.5
                    start = offsets[param_idx]
                    updates_flat[start : start + param.numel()] = (update * scale).reshape(-1)
            if distributed:
                dist.all_reduce(updates_flat, op=dist.ReduceOp.SUM)

            weight_decay = group.get("weight_decay", 0.0)
            for param_idx, param in active_params:
                if weight_decay > 0:
                    param.data.mul_(1.0 - lr * weight_decay)
                start = offsets[param_idx]
                grad = updates_flat[start : start + param.numel()].view_as(param).to(dtype=param.dtype)
                param.add_(grad, alpha=-lr)
        return loss


def load_data_shard(path: Path) -> Tensor:
    header_bytes = 256 * np.dtype("<i4").itemsize
    token_bytes = np.dtype("<u2").itemsize
    header = np.fromfile(path, dtype="<i4", count=256)
    if header.size != 256 or int(header[0]) != DATAFILE_MAGIC or int(header[1]) != DATAFILE_VERSION:
        raise ValueError(f"Unexpected shard header for {path}")
    num_tokens = int(header[2])
    expected_size = header_bytes + num_tokens * token_bytes
    if path.stat().st_size != expected_size:
        raise ValueError(f"Shard size mismatch for {path}")
    tokens_np = np.fromfile(path, dtype="<u2", count=num_tokens, offset=header_bytes)
    if tokens_np.size != num_tokens:
        raise ValueError(f"Short read for {path}")
    return torch.from_numpy(tokens_np.astype(np.uint16, copy=False))


class TokenStream:
    def __init__(self, pattern: str, file_order: list[Path] | None = None):
        self.files = file_order if file_order is not None else [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"No files found for pattern: {pattern}")
        self.file_idx = 0
        self.tokens = load_data_shard(self.files[0])
        self.pos = 0

    def _advance_file(self) -> None:
        self.file_idx = (self.file_idx + 1) % len(self.files)
        self.tokens = load_data_shard(self.files[self.file_idx])
        self.pos = 0

    def take(self, n: int) -> Tensor:
        chunks: list[Tensor] = []
        remaining = n
        while remaining > 0:
            if self.pos >= self.tokens.numel():
                self._advance_file()
            take = min(remaining, int(self.tokens.numel() - self.pos))
            chunks.append(self.tokens[self.pos : self.pos + take])
            self.pos += take
            remaining -= take
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)


class DistributedTokenLoader:
    def __init__(self, pattern: str, rank: int, world_size: int, device: torch.device, file_order: list[Path] | None = None):
        self.stream = TokenStream(pattern, file_order=file_order)
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self._prefetch_thread: threading.Thread | None = None
        self._prefetch_result: tuple[Tensor, Tensor] | None = None
        self._last_args: tuple[int, int, int] | None = None

    def _load_batch(self, global_tokens: int, seq_len: int, grad_accum_steps: int) -> tuple[Tensor, Tensor]:
        local_tokens = global_tokens // (self.world_size * grad_accum_steps)
        local_tokens = (local_tokens // seq_len) * seq_len
        if local_tokens <= 0:
            raise ValueError("Batch is too small for the configured sequence length")
        per_rank_span = local_tokens + 1
        chunk = self.stream.take(per_rank_span * self.world_size)
        start = self.rank * per_rank_span
        local = chunk[start : start + per_rank_span].to(dtype=torch.int64)
        x = local[:-1].reshape(-1, seq_len)
        y = local[1:].reshape(-1, seq_len)
        if self.device.type == "cuda":
            x = x.pin_memory()
            y = y.pin_memory()
        return x, y

    def _prefetch_worker(self, global_tokens: int, seq_len: int, grad_accum_steps: int) -> None:
        self._prefetch_result = self._load_batch(global_tokens, seq_len, grad_accum_steps)

    def next_batch(self, global_tokens: int, seq_len: int, grad_accum_steps: int) -> tuple[Tensor, Tensor]:
        args = (global_tokens, seq_len, grad_accum_steps)
        if self._prefetch_thread is not None:
            self._prefetch_thread.join()
            self._prefetch_thread = None
        if self._prefetch_result is not None and self._last_args == args:
            x, y = self._prefetch_result
            self._prefetch_result = None
        else:
            self._prefetch_result = None
            x, y = self._load_batch(*args)
        self._last_args = args
        self._prefetch_thread = threading.Thread(
            target=self._prefetch_worker, args=args, daemon=True
        )
        self._prefetch_thread.start()
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)


def build_sentencepiece_luts(
    sp: spm.SentencePieceProcessor,
    vocab_size: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor]:
    sp_vocab_size = int(sp.vocab_size())
    table_size = max(sp_vocab_size, vocab_size)
    base_bytes = np.zeros((table_size,), dtype=np.int16)
    has_leading_space = np.zeros((table_size,), dtype=np.bool_)
    is_boundary_token = np.ones((table_size,), dtype=np.bool_)
    for token_id in range(sp_vocab_size):
        if sp.is_control(token_id) or sp.is_unknown(token_id) or sp.is_unused(token_id):
            continue
        is_boundary_token[token_id] = False
        if sp.is_byte(token_id):
            base_bytes[token_id] = 1
            continue
        piece = sp.id_to_piece(token_id)
        if piece.startswith("▁"):
            has_leading_space[token_id] = True
            piece = piece[1:]
        base_bytes[token_id] = len(piece.encode("utf-8"))
    return (
        torch.tensor(base_bytes, dtype=torch.int16, device=device),
        torch.tensor(has_leading_space, dtype=torch.bool, device=device),
        torch.tensor(is_boundary_token, dtype=torch.bool, device=device),
    )


def load_validation_tokens(pattern: str, seq_len: int, max_seqs: int = 0) -> Tensor:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {pattern}")
    tokens = torch.cat([load_data_shard(path) for path in files]).contiguous()
    if max_seqs < 0:
        raise ValueError(f"VAL_MAX_SEQS must be non-negative, got {max_seqs}")
    usable = ((tokens.numel() - 1) // seq_len) * seq_len
    if max_seqs > 0:
        usable = min(usable, max_seqs * seq_len)
    if usable <= 0:
        raise ValueError(f"Validation split is too short for seq_len={seq_len}")
    return tokens[: usable + 1]


def _score_token_bytes(prev_ids: Tensor, tgt_ids: Tensor, luts: tuple[Tensor, Tensor, Tensor]) -> Tensor:
    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = luts
    token_bytes = base_bytes_lut[tgt_ids].to(dtype=torch.int16)
    token_bytes += (has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]).to(dtype=torch.int16)
    return token_bytes


class RMSNorm(nn.Module):
    def __init__(self, eps: float | None = None):
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.size(-1),), eps=self.eps)


class CastedLinear(nn.Linear):
    _qat_enabled: bool = False
    _qat_mode: str = "soft_round"
    _soft_round_alpha: float = 1.0

    def forward(self, x: Tensor) -> Tensor:
        weight = self.weight.to(x.dtype)
        if CastedLinear._qat_enabled and self.training and weight.ndim == 2:
            with torch.no_grad():
                w32 = self.weight.float()
                row_max = w32.abs().amax(dim=1)
                scale = (row_max / 31.0).clamp_min(1.0 / 31.0)
                scaled = w32 / scale[:, None]
                if CastedLinear._qat_mode == "soft_round":
                    fl = torch.floor(scaled)
                    r = scaled - fl - 0.5
                    alpha = CastedLinear._soft_round_alpha
                    rounded = fl + 0.5 * torch.tanh(alpha * r) / (math.tanh(alpha / 2) + 1e-10) + 0.5
                else:
                    rounded = torch.round(scaled)
                weight_q = (torch.clamp(rounded, -32, 31) * scale[:, None]).to(x.dtype)
            weight = weight + (weight_q - weight).detach().clone()
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)


def probe_qat_activation(model: nn.Module, sample_x: Tensor) -> dict[str, float]:
    was_training = model.training
    CastedLinear._qat_enabled = False
    model.train()
    with torch.no_grad():
        base_logits = model.forward_logits(sample_x)
    CastedLinear._qat_enabled = True
    with torch.no_grad():
        qat_logits = model.forward_logits(sample_x)
    if not was_training:
        model.eval()
    diff = (qat_logits - base_logits).abs()
    return {
        "probe_max_abs_diff": float(diff.max().item()),
        "probe_mean_abs_diff": float(diff.mean().item()),
    }


def probe_qat_runtime(model: nn.Module, sample_x: Tensor) -> dict[str, float]:
    was_training = model.training
    CastedLinear._qat_enabled = False
    model.train()
    with torch.no_grad():
        base_loss = model(sample_x, sample_x)
    CastedLinear._qat_enabled = True
    with torch.no_grad():
        qat_loss = model(sample_x, sample_x)
    CastedLinear._qat_enabled = False
    if not was_training:
        model.eval()
    return {
        "runtime_loss_abs_diff": float((qat_loss - base_loss).abs().item()),
        "runtime_loss_off": float(base_loss.item()),
        "runtime_loss_on": float(qat_loss.item()),
    }


def restore_low_dim_params_to_fp32(module: nn.Module) -> None:
    with torch.no_grad():
        for name, param in module.named_parameters():
            if param.ndim < 2 or any(pattern in name for pattern in CONTROL_NAME_PATTERNS):
                if param.dtype != torch.float32:
                    param.data = param.data.float()


class Rotary(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0, train_seq_len: int = 1024, rope_dims: int = 0):
        super().__init__()
        self.dim = dim
        self.base = base
        self.train_seq_len = train_seq_len
        self.rope_dims = rope_dims if rope_dims > 0 else dim
        inv_freq = 1.0 / (base ** (torch.arange(0, self.rope_dims, 2, dtype=torch.float32) / self.rope_dims))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached = 0
        self._cos_cached: Tensor | None = None
        self._sin_cached: Tensor | None = None

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        if (
            self._cos_cached is None
            or self._sin_cached is None
            or self._seq_len_cached != seq_len
            or self._cos_cached.device != device
        ):
            rope_dims = self.rope_dims
            if seq_len > self.train_seq_len:
                scale = seq_len / self.train_seq_len
                new_base = self.base * (scale ** (rope_dims / (rope_dims - 2)))
                inv_freq = 1.0 / (
                    new_base ** (torch.arange(0, rope_dims, 2, dtype=torch.float32, device=device) / rope_dims)
                )
            else:
                inv_freq = self.inv_freq.to(device)
            t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
            freqs = torch.outer(t, inv_freq)
            self._cos_cached = freqs.cos()[None, :, None, :]
            self._sin_cached = freqs.sin()[None, :, None, :]
            self._seq_len_cached = seq_len
        return self._cos_cached.to(dtype=dtype), self._sin_cached.to(dtype=dtype)


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor, rope_dims: int = 0) -> Tensor:
    if rope_dims > 0 and rope_dims < x.size(-1):
        x_rope, x_passthrough = x[..., :rope_dims], x[..., rope_dims:]
        half = rope_dims // 2
        x1, x2 = x_rope[..., :half], x_rope[..., half:]
        rotated = torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), dim=-1)
        return torch.cat((rotated, x_passthrough), dim=-1)
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), dim=-1)


def _flash_or_sdpa_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    *,
    use_flash_attn: bool,
) -> Tensor:
    if use_flash_attn and flash_attn_3_func is not None and q.is_cuda:
        return flash_attn_3_func(q, k, v, causal=True)
    q_sdpa = q.transpose(1, 2)
    k_sdpa = k.transpose(1, 2)
    v_sdpa = v.transpose(1, 2)
    y = F.scaled_dot_product_attention(
        q_sdpa,
        k_sdpa,
        v_sdpa,
        is_causal=True,
        enable_gqa=(q_sdpa.size(1) != k_sdpa.size(1)),
    )
    return y.transpose(1, 2)


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        rope_base: float,
        qk_gain_init: float,
        *,
        rope_dims: int,
        use_xsa: bool,
        use_flash_attn: bool,
        glu_values: bool = False,
    ):
        super().__init__()
        self.glu_values = glu_values
        if dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        self.use_xsa = use_xsa
        self.use_flash_attn = use_flash_attn
        self.c_q = CastedLinear(dim, dim, bias=False)
        self.c_k = CastedLinear(dim, num_kv_heads * self.head_dim, bias=False)
        self.c_v = CastedLinear(dim, num_kv_heads * self.head_dim, bias=False)
        self.proj = CastedLinear(dim, dim, bias=False)
        self.proj._zero_init = True
        self.q_gain = nn.Parameter(torch.full((num_heads,), qk_gain_init, dtype=torch.float32))
        self.rope_dims = rope_dims
        self.rotary = Rotary(self.head_dim, base=rope_base, train_seq_len=1024, rope_dims=rope_dims)

    def _xsa_efficient(self, y: Tensor, v: Tensor) -> Tensor:
        bsz, seqlen, num_heads, head_dim = y.shape
        num_kv_heads = v.size(-2)
        group = num_heads // num_kv_heads
        y_grouped = y.reshape(bsz, seqlen, num_kv_heads, group, head_dim)
        v_norm = F.normalize(v, dim=-1).unsqueeze(-2)
        proj = (y_grouped * v_norm).sum(dim=-1, keepdim=True) * v_norm
        return (y_grouped - proj).reshape(bsz, seqlen, num_heads, head_dim)

    def forward(self, x: Tensor, v_embed: Tensor | None = None) -> Tensor:
        bsz, seqlen, dim = x.shape
        q = self.c_q(x)
        q = q.reshape(bsz, seqlen, self.num_heads, self.head_dim)
        k = self.c_k(x).reshape(bsz, seqlen, self.num_kv_heads, self.head_dim)
        v = self.c_v(x)
        if v_embed is not None:
            v = v + v_embed
        v = v.reshape(bsz, seqlen, self.num_kv_heads, self.head_dim)
        if self.glu_values:
            v = v * v.sigmoid()
        q = F.rms_norm(q, (q.size(-1),))
        k = F.rms_norm(k, (k.size(-1),))
        cos, sin = self.rotary(seqlen, x.device, q.dtype)
        q = apply_rotary_emb(q, cos, sin, self.rope_dims)
        k = apply_rotary_emb(k, cos, sin, self.rope_dims)
        q = q * self.q_gain.to(dtype=q.dtype)[None, None, :, None]
        y = _flash_or_sdpa_attention(q, k, v, use_flash_attn=self.use_flash_attn)
        if self.use_xsa:
            y = self._xsa_efficient(y, v)
        return self.proj(y.reshape(bsz, seqlen, dim))


class ValueEmbedding(nn.Module):
    def __init__(self, vocab_size: int, ve_dim: int, kv_dim: int):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, ve_dim)
        nn.init.normal_(self.embed.weight, std=0.01)
        self.proj = CastedLinear(ve_dim, kv_dim, bias=False) if ve_dim != kv_dim else None
        if self.proj is not None:
            nn.init.zeros_(self.proj.weight)
        self.scale = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))

    def forward(self, token_ids: Tensor) -> Tensor:
        hidden = self.embed(token_ids)
        if self.proj is not None:
            hidden = self.proj(hidden)
        return hidden * self.scale.to(dtype=hidden.dtype)


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_mult: float, activation_mode: str, leaky_relu_slope: float = 0.5):
        super().__init__()
        hidden_dim = int(mlp_mult * dim)
        self.activation_mode = activation_mode
        self.leaky_relu_slope = leaky_relu_slope
        self.fc = CastedLinear(dim, hidden_dim, bias=False)
        self.proj = CastedLinear(hidden_dim, dim, bias=False)
        self.proj._zero_init = True

    def forward(self, x: Tensor) -> Tensor:
        hidden = self.fc(x)
        if self.activation_mode == "leaky_relu2":
            hidden = F.leaky_relu(hidden, negative_slope=self.leaky_relu_slope)
        else:
            hidden = torch.relu(hidden)
        return self.proj(hidden.square())


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig, layer_idx: int, *, use_xsa: bool):
        super().__init__()
        self.attn_norm = RMSNorm()
        self.mlp_norm = RMSNorm()
        self.attn = CausalSelfAttention(
            config.model_dim,
            config.num_heads,
            config.num_kv_heads,
            config.rope_base,
            config.qk_gain_init,
            rope_dims=config.rope_dims,
            use_xsa=use_xsa,
            use_flash_attn=config.use_flash_attn,
            glu_values=config.glu_values,
        )
        self.mlp = MLP(config.model_dim, config.mlp_mult, config.activation_mode, config.leaky_relu_slope)
        self.attn_scale = nn.Parameter(torch.ones(config.model_dim, dtype=torch.float32))
        self.mlp_scale = nn.Parameter(torch.ones(config.model_dim, dtype=torch.float32))
        self.resid_mix = nn.Parameter(torch.stack((torch.ones(config.model_dim), torch.zeros(config.model_dim))).float())
        self.ln_scale_factor = 1.0 / math.sqrt(layer_idx + 1) if config.ln_scale else 1.0

    def forward(self, x: Tensor, x0: Tensor, v_embed: Tensor | None = None) -> Tensor:
        mix = self.resid_mix.to(dtype=x.dtype)
        x_in = mix[0][None, None, :] * x + mix[1][None, None, :] * x0
        attn_out = self.attn(self.attn_norm(x_in) * self.ln_scale_factor, v_embed=v_embed)
        x_out = x_in + self.attn_scale.to(dtype=x.dtype)[None, None, :] * attn_out
        x_out = x_out + self.mlp_scale.to(dtype=x.dtype)[None, None, :] * self.mlp(
            self.mlp_norm(x_out) * self.ln_scale_factor
        )
        return x_out


class ParameterGolfModel(nn.Module):
    def __init__(self, model_config: ModelConfig, vocab_size: int):
        super().__init__()
        self.config = copy.deepcopy(model_config)
        self.vocab_size = vocab_size
        self.tie_embeddings = model_config.tie_embeddings
        self.logit_softcap = model_config.logit_softcap
        self.tok_emb = nn.Embedding(vocab_size, model_config.model_dim)
        self.lower_replace_layers = model_config.lower_replace_layers
        self.use_unet_skips = model_config.use_unet_skips
        if self.lower_replace_layers > 0:
            # lower_replace_layers path: LocalMixerBlock lower stack (not used in standard config)
            # Kept for model compatibility but lower_replace_layers=0 by default
            self.lower_shared_blocks = nn.ModuleList()
            upper_layers = model_config.num_layers - self.lower_replace_layers
            self.upper_blocks = nn.ModuleList(
                [
                    TransformerBlock(
                        model_config,
                        layer_idx=self.lower_replace_layers + i,
                        use_xsa=(self.lower_replace_layers + i) >= model_config.num_layers - model_config.xsa_last_n,
                    )
                    for i in range(upper_layers)
                ]
            )
            self.num_encoder_layers = 0
            self.num_decoder_layers = 0
            self.num_skip_weights = 0
            self.register_buffer("skip_weights", torch.zeros(0, model_config.model_dim, dtype=torch.float32))
        else:
            self.lower_shared_blocks = nn.ModuleList()
            self.upper_blocks = nn.ModuleList(
                [
                    TransformerBlock(
                        model_config,
                        layer_idx=i,
                        use_xsa=i >= model_config.num_layers - model_config.xsa_last_n,
                    )
                    for i in range(model_config.num_layers)
                ]
            )
            self.num_encoder_layers = model_config.num_layers // 2
            self.num_decoder_layers = model_config.num_layers - self.num_encoder_layers
            self.num_skip_weights = min(self.num_encoder_layers, self.num_decoder_layers) if self.use_unet_skips else 0
            self.skip_weights = nn.Parameter(torch.ones(self.num_skip_weights, model_config.model_dim, dtype=torch.float32))
        kv_dim = model_config.num_kv_heads * (model_config.model_dim // model_config.num_heads)
        raw_ve_layers = tuple(layer for layer in model_config.ve_layers if layer >= self.lower_replace_layers)
        self.ve_layer_indices = raw_ve_layers if model_config.ve_enabled else tuple()
        if self.ve_layer_indices:
            self.ve_shared = ValueEmbedding(vocab_size, model_config.ve_dim, kv_dim)
            self.ve_layer_scales = nn.ParameterList(
                [nn.Parameter(torch.ones(1, dtype=torch.float32)) for _ in self.ve_layer_indices]
            )
        else:
            self.ve_shared = None
            self.ve_layer_scales = nn.ParameterList()
        self.final_norm = RMSNorm()
        self.lm_head = None if self.tie_embeddings else CastedLinear(model_config.model_dim, vocab_size, bias=False)
        if self.lm_head is not None:
            self.lm_head._zero_init = True
        self._init_weights()

    def _init_weights(self) -> None:
        if self.tie_embeddings:
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=self.config.tied_embed_init_std)
        num_layers = max(len(self.upper_blocks), 1)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if getattr(module, "_zero_init", False):
                    nn.init.zeros_(module.weight)
                elif module.weight.ndim == 2 and module.weight.shape[0] >= 64 and module.weight.shape[1] >= 64:
                    nn.init.orthogonal_(module.weight, gain=1.0)
                    if ".proj" in name:
                        with torch.no_grad():
                            module.weight.mul_(1.0 / math.sqrt(2 * num_layers))

    @classmethod
    def from_exported_state(
        cls,
        state_dict: dict[str, Tensor],
        model_config: ModelConfig,
        vocab_size: int,
        device: torch.device,
    ) -> "ParameterGolfModel":
        model = cls(model_config, vocab_size).to(device).bfloat16()
        for module in model.modules():
            if isinstance(module, CastedLinear):
                module.float()
        restore_low_dim_params_to_fp32(model)
        model.load_state_dict(state_dict, strict=True)
        return model

    def artifact_state_dict(self) -> dict[str, Tensor]:
        return self.state_dict()

    def parameter_breakdown(self) -> dict[str, int]:
        breakdown: dict[str, int] = defaultdict(int)
        for name, param in self.named_parameters():
            subsystem, _ = classify_tensor(name)
            breakdown[subsystem] += int(param.numel())
        return dict(sorted(breakdown.items()))

    def _get_ve(self, logical_layer_idx: int, input_ids: Tensor, cache: dict[str, Tensor]) -> Tensor | None:
        if self.ve_shared is None or logical_layer_idx not in self.ve_layer_indices:
            return None
        if "ve" not in cache:
            cache["ve"] = self.ve_shared(input_ids)
        ve_idx = self.ve_layer_indices.index(logical_layer_idx)
        return cache["ve"] * self.ve_layer_scales[ve_idx].to(dtype=cache["ve"].dtype)

    def _stem(self, input_ids: Tensor) -> Tensor:
        x = self.tok_emb(input_ids)
        return F.rms_norm(x, (x.size(-1),))

    def _run_control_stack(self, x: Tensor, input_ids: Tensor) -> Tensor:
        x0 = x
        skips: list[Tensor] = []
        cache: dict[str, Tensor] = {}
        for idx in range(self.num_encoder_layers):
            ve = self._get_ve(idx, input_ids, cache)
            x = self.upper_blocks[idx](x, x0, v_embed=ve)
            if self.use_unet_skips:
                skips.append(x)
        for idx in range(self.num_decoder_layers):
            logical_idx = self.num_encoder_layers + idx
            if self.use_unet_skips and skips:
                x = x + self.skip_weights[idx].to(dtype=x.dtype)[None, None, :] * skips.pop()
            ve = self._get_ve(logical_idx, input_ids, cache)
            x = self.upper_blocks[logical_idx](x, x0, v_embed=ve)
        return x

    def _hidden(self, input_ids: Tensor) -> Tensor:
        x = self._stem(input_ids)
        x = self._run_control_stack(x, input_ids)
        return self.final_norm(x)

    def forward_logits(self, input_ids: Tensor, temperature: float = 1.0) -> Tensor:
        hidden = self._hidden(input_ids)
        bsz, sl, dim = hidden.shape
        hidden_flat = hidden.reshape(-1, dim)
        if self.tie_embeddings:
            logits_proj = F.linear(hidden_flat, self.tok_emb.weight)
        else:
            if self.lm_head is None:
                raise RuntimeError("lm_head is required when tie_embeddings=False")
            logits_proj = self.lm_head(hidden_flat)
        logits_proj = logits_proj.view(bsz, sl, self.vocab_size)
        if temperature != 1.0:
            logits_proj = logits_proj / temperature
        if self.logit_softcap > 0:
            logits = self.logit_softcap * torch.tanh(logits_proj / self.logit_softcap)
        else:
            logits = logits_proj
        return logits

    def forward(self, input_ids: Tensor, target_ids: Tensor, temperature: float = 1.0) -> Tensor:
        # Fast path: fused linear + CE when Liger is available and no softcap interference
        if (
            _liger_available
            and self.logit_softcap <= 0
            and temperature == 1.0
            and self.tie_embeddings
        ):
            hidden = self._hidden(input_ids)
            hidden_flat = hidden.reshape(-1, hidden.size(-1))
            targets = target_ids.reshape(-1)
            return LigerFusedLinearCrossEntropyFunction.apply(
                hidden_flat, self.tok_emb.weight, targets, None, 0, 0, 0.0, True, "mean",
            )
        logits = self.forward_logits(input_ids, temperature=temperature).reshape(-1, self.vocab_size)
        targets = target_ids.reshape(-1)
        return F.cross_entropy(logits.float(), targets, reduction="mean")


BOS_ID = 1


def _build_sliding_segments(total_tokens: int, seq_len: int, stride: int) -> list[tuple[int, int, int, int, int, int]]:
    """Build the exact scored token ranges used by sliding-window evaluation.

    Each tuple is:
        (window_start, valid_len, local_score_start, local_score_end, target_start, target_end)
    where target positions are end-exclusive raw-token indices.
    """
    if total_tokens <= 0:
        return []
    segments: list[tuple[int, int, int, int, int, int]] = []
    first_valid_len = min(seq_len, total_tokens)
    segments.append((0, first_valid_len, 0, first_valid_len, 1, first_valid_len + 1))

    next_target_start = first_valid_len + 1
    while next_target_start <= total_tokens:
        target_end = min(next_target_start + stride, total_tokens + 1)
        window_end = target_end - 1
        window_start = max(0, window_end - seq_len)
        valid_len = window_end - window_start
        local_score_start = next_target_start - window_start - 1
        local_score_end = target_end - window_start - 1
        segments.append((window_start, valid_len, local_score_start, local_score_end, next_target_start, target_end))
        next_target_start = target_end

    if segments[-1][5] != total_tokens + 1:
        raise ValueError(
            f"Sliding segments ended at {segments[-1][5]}, expected {total_tokens + 1}"
        )
    return segments


def eval_standard(
    config: ExperimentConfig,
    model: nn.Module,
    rank: int,
    world_size: int,
    device: torch.device,
    grad_accum_steps: int,
    val_tokens: Tensor,
    luts: tuple[Tensor, Tensor, Tensor],
    *,
    eval_seq_len: int | None = None,
) -> EvalResult:
    seq_len = eval_seq_len or config.eval.eval_seq_len or config.train.train_seq_len
    local_batch_tokens = config.train.val_batch_size // (world_size * grad_accum_steps)
    if local_batch_tokens < seq_len:
        raise ValueError("VAL_BATCH_SIZE must provide at least one sequence per rank")
    local_batch_seqs = local_batch_tokens // seq_len
    total_seqs = (val_tokens.numel() - 1) // seq_len
    seq_start = (total_seqs * rank) // world_size
    seq_end = (total_seqs * (rank + 1)) // world_size
    val_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    val_token_count = torch.zeros((), device=device, dtype=torch.float64)
    val_byte_count = torch.zeros((), device=device, dtype=torch.float64)
    was_training = model.training
    start = time.perf_counter()
    model.eval()
    with torch.inference_mode():
        for batch_seq_start in range(seq_start, seq_end, local_batch_seqs):
            batch_seq_end = min(batch_seq_start + local_batch_seqs, seq_end)
            raw_start = batch_seq_start * seq_len
            raw_end = batch_seq_end * seq_len + 1
            local = val_tokens[raw_start:raw_end].to(device=device, dtype=torch.int64, non_blocking=True)
            x = local[:-1].reshape(-1, seq_len)
            y = local[1:].reshape(-1, seq_len)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                batch_loss = model(x, y).detach()
            token_count = float(y.numel())
            val_loss_sum += batch_loss.to(torch.float64) * token_count
            val_token_count += token_count
            token_bytes = _score_token_bytes(x.reshape(-1), y.reshape(-1), luts)
            val_byte_count += token_bytes.to(torch.float64).sum()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_token_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_byte_count, op=dist.ReduceOp.SUM)
    if was_training:
        model.train()
    val_loss = float((val_loss_sum / val_token_count).item())
    bits_per_token = val_loss / math.log(2.0)
    tokens_per_byte = val_token_count.item() / val_byte_count.item()
    return EvalResult(
        val_loss=val_loss,
        val_bpb=float(bits_per_token * tokens_per_byte),
        eval_ms=1000.0 * (time.perf_counter() - start),
        eval_seq_len=seq_len,
    )


def eval_sliding(
    config: ExperimentConfig,
    model: nn.Module,
    device: torch.device,
    val_tokens: Tensor,
    luts: tuple[Tensor, Tensor, Tensor],
    *,
    stride: int | None = None,
    eval_seq_len: int | None = None,
) -> EvalResult:
    seq_len = eval_seq_len or config.eval.eval_seq_len or config.train.train_seq_len
    stride = stride or config.eval.sliding_stride
    total_tokens = val_tokens.numel() - 1
    segments = _build_sliding_segments(total_tokens, seq_len, stride)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    token_count = torch.zeros((), device=device, dtype=torch.float64)
    byte_count = torch.zeros((), device=device, dtype=torch.float64)
    was_training = model.training
    start = time.perf_counter()
    model.eval()
    # Use the model's forward_logits directly — if model was already torch.compile'd
    # by ensure_export_eval_model(), this goes through the compiled path automatically.
    # No need for a separate compilation of forward_logits.
    forward_logits = model.forward_logits
    with torch.inference_mode():
        for batch_idx in range(0, len(segments), config.eval.eval_batch_seqs):
            batch_segments = segments[batch_idx : batch_idx + config.eval.eval_batch_seqs]
            batch_size = len(batch_segments)
            x_batch = torch.zeros(batch_size, seq_len, dtype=torch.int64, device=device)
            y_batch = torch.zeros(batch_size, seq_len, dtype=torch.int64, device=device)
            for row_idx, (window_start, valid_len, _, _, _, _) in enumerate(batch_segments):
                end = min(window_start + seq_len, total_tokens)
                chunk = val_tokens[window_start : end + 1].to(device=device, dtype=torch.int64)
                x_batch[row_idx, :valid_len] = chunk[:-1]
                y_batch[row_idx, :valid_len] = chunk[1:]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = forward_logits(x_batch)
            for row_idx, (_, _, score_start, score_end, _, _) in enumerate(batch_segments):
                nll = F.cross_entropy(
                    logits[row_idx, score_start:score_end].float(),
                    y_batch[row_idx, score_start:score_end],
                    reduction="sum",
                )
                count = score_end - score_start
                loss_sum += nll.to(torch.float64)
                token_count += count
                token_bytes = _score_token_bytes(
                    x_batch[row_idx, score_start:score_end].reshape(-1),
                    y_batch[row_idx, score_start:score_end].reshape(-1),
                    luts,
                )
                byte_count += token_bytes.to(torch.float64).sum()
    if was_training:
        model.train()
    val_loss = float((loss_sum / token_count).item())
    bits_per_token = val_loss / math.log(2.0)
    tokens_per_byte = token_count.item() / byte_count.item()
    return EvalResult(
        val_loss=val_loss,
        val_bpb=float(bits_per_token * tokens_per_byte),
        eval_ms=1000.0 * (time.perf_counter() - start),
        stride=stride,
        eval_seq_len=seq_len,
    )


def classify_tensor(name: str) -> tuple[str, str]:
    if name.startswith("tok_emb"):
        return "lexical", "embedding"
    if name.startswith("bigram"):
        if ".embed" in name:
            return "lexical", "embedding"
        return "lexical", "control"
    if name.startswith("smear"):
        return "lexical", "control"
    if name.startswith("ve_shared"):
        if ".embed" in name:
            return "value_embedding", "embedding"
        return "value_embedding", "control"
    if name.startswith("ve_layer_scales"):
        return "value_embedding", "control"
    if name.startswith("skip_weights"):
        return "skip", "control"
    if name.startswith("lower_shared_blocks"):
        if "dw_weight" in name or "mix_proj" in name:
            return "local_lower", "local_mixer"
        if ".mlp." in name:
            return "local_lower", "mlp"
        return "local_lower", "control"
    if name.startswith("upper_blocks"):
        if ".attn." in name:
            return "upper_global", "attention"
        if ".mlp." in name:
            return "upper_global", "mlp"
        return "upper_global", "control"
    if name.startswith("final_norm"):
        return "output", "control"
    if name.startswith("lm_head"):
        return "output", "embedding"
    return "other", "other"


def _quant_bounds(bits: int) -> tuple[int, int]:
    qmax = (1 << (bits - 1)) - 1
    return -qmax, qmax


def _quantize_int8_per_row(tensor: Tensor, clip_percentile: float) -> tuple[Tensor, Tensor, dict[str, Any]]:
    t32 = tensor.float()
    clip_q = clip_percentile / 100.0
    if t32.ndim == 2:
        clip_abs = torch.quantile(t32.abs(), clip_q, dim=1) if t32.numel() else torch.empty((t32.shape[0],))
        clipped = torch.maximum(torch.minimum(t32, clip_abs[:, None]), -clip_abs[:, None])
        scale = (clip_abs / 127.0).clamp_min(1.0 / 127.0).to(torch.float16)
        quant = torch.clamp(torch.round(clipped / scale.float()[:, None]), -127, 127).to(torch.int8)
        return quant.contiguous(), scale.contiguous(), {"clip_percentile": clip_percentile}
    clip_abs = float(torch.quantile(t32.abs().flatten(), clip_q).item()) if t32.numel() else 0.0
    scale = torch.tensor(clip_abs / 127.0 if clip_abs > 0 else 1.0, dtype=torch.float16)
    quant = torch.clamp(torch.round(torch.clamp(t32, -clip_abs, clip_abs) / scale.float()), -127, 127).to(torch.int8)
    return quant.contiguous(), scale, {"clip_percentile": clip_percentile}


def _quantize_int6_per_row(tensor: Tensor, clip_percentiles: tuple[float, ...]) -> tuple[Tensor, Tensor, dict[str, Any]]:
    t32 = tensor.float()
    if t32.ndim == 2:
        best_quant: Tensor | None = None
        best_scale: Tensor | None = None
        best_error = float("inf")
        best_percentile: float | None = None
        for percentile in clip_percentiles:
            row_clip = torch.quantile(t32.abs(), percentile, dim=1) if percentile < 1.0 else t32.abs().amax(dim=1)
            scale = (row_clip / 31.0).clamp_min(1.0 / 31.0)
            quant = torch.clamp(torch.round(t32 / scale[:, None]), -31, 31).to(torch.int8)
            recon = quant.float() * scale[:, None]
            error = (t32 - recon).pow(2).mean().item()
            if error < best_error:
                best_error = error
                best_percentile = percentile
                best_quant = quant.contiguous()
                best_scale = scale.to(torch.float16).contiguous()
        if best_quant is None or best_scale is None or best_percentile is None:
            raise RuntimeError("int6 quantization failed")
        return best_quant, best_scale, {"clip_histogram": {f"{best_percentile:.6f}": int(best_scale.numel())}}
    amax = t32.abs().max().item()
    scale = torch.tensor(amax / 31.0 if amax > 0 else 1.0, dtype=torch.float16)
    quant = torch.clamp(torch.round(t32 / scale.float()), -31, 31).to(torch.int8)
    return quant.contiguous(), scale, {"clip_histogram": {"1.000000": 1}}


def _reconstruct_tensor(storage: str, quant: Tensor | None, scale: Tensor | None, passthrough: Tensor | None, dtype: torch.dtype) -> Tensor:
    if storage.startswith("passthrough"):
        if passthrough is None:
            raise ValueError("passthrough tensor missing")
        out = passthrough
        if out.dtype != dtype:
            out = out.to(dtype=dtype)
        return out.contiguous()
    if quant is None or scale is None:
        raise ValueError("quantized tensor missing")
    if scale.ndim > 0:
        return (quant.float() * scale.float().view(quant.shape[0], *([1] * (quant.ndim - 1)))).to(dtype=dtype).contiguous()
    return (quant.float() * float(scale.item())).to(dtype=dtype).contiguous()


def _torch_save_bytes(obj: Any) -> bytes:
    buf = io.BytesIO()
    torch.save(obj, buf)
    return buf.getvalue()


def _merge_grouped_payload(grouped_payload: dict[str, dict[str, Tensor]]) -> dict[str, Tensor]:
    merged: dict[str, Tensor] = {}
    for subsystem in sorted(grouped_payload):
        for name in sorted(grouped_payload[subsystem]):
            merged[name] = grouped_payload[subsystem][name]
    return merged


def quantize_for_export(
    state_dict: dict[str, Tensor],
    config: ExportConfig,
) -> tuple[dict[str, dict[str, Tensor]], dict[str, Any], dict[str, Any]]:
    grouped_payload: dict[str, dict[str, Tensor]] = defaultdict(dict)
    tensor_manifest: dict[str, dict[str, Any]] = {}
    stats: dict[str, Any] = {
        "raw_bytes_by_subsystem": defaultdict(int),
        "raw_bytes_by_tensor_class": defaultdict(int),
        "source_bytes": 0,
        "stored_bytes": 0,
        "tensor_stats": {},
    }

    for name, tensor in state_dict.items():
        tensor_cpu = tensor.detach().cpu().contiguous()
        subsystem, tensor_class = classify_tensor(name)
        if subsystem == "other" or tensor_class == "other":
            raise ValueError(f"Unclassified tensor in export path: {name}")
        stats["source_bytes"] += tensor_nbytes(tensor_cpu)
        storage = "passthrough"
        quant: Tensor | None = None
        scale: Tensor | None = None
        passthrough: Tensor | None = None
        quant_stats: dict[str, Any] = {}

        if not tensor_cpu.is_floating_point():
            passthrough = tensor_cpu
            storage = "passthrough_int"
        elif any(pattern in name for pattern in config.fp32_name_patterns):
            passthrough = tensor_cpu.float()
            storage = "passthrough_fp32"
        elif any(pattern in name for pattern in config.fp16_name_patterns):
            passthrough = tensor_cpu.to(torch.float16)
            storage = "passthrough_fp16"
        elif tensor_cpu.numel() <= config.keep_float_max_numel:
            passthrough = tensor_cpu.to(torch.float16)
            storage = "passthrough_small"
        elif tensor_class in config.int6_tensor_classes and config.export_quantizer == "rowclip_int6":
            quant, scale, quant_stats = _quantize_int6_per_row(tensor_cpu, config.int6_clip_percentiles)
            storage = "int6_per_row"
        else:
            quant, scale, quant_stats = _quantize_int8_per_row(tensor_cpu, config.int8_clip_percentile)
            storage = "int8_per_row"

        stored_bytes = 0
        if passthrough is not None:
            grouped_payload[subsystem][name] = passthrough
            stored_bytes += tensor_nbytes(passthrough)
        else:
            grouped_payload[subsystem][name + ".q"] = quant
            grouped_payload[subsystem][name + ".scale"] = scale
            stored_bytes += tensor_nbytes(quant) + tensor_nbytes(scale)

        recon = _reconstruct_tensor(storage, quant, scale, passthrough, tensor_cpu.dtype)
        if tensor_cpu.numel() == 0:
            mse = 0.0
            cosine = 1.0
        else:
            mse = (
                float((tensor_cpu.float() - recon.float()).pow(2).mean().item()) if tensor_cpu.is_floating_point() else 0.0
            )
            denom = tensor_cpu.float().norm() * recon.float().norm()
            cosine = float(((tensor_cpu.float() * recon.float()).sum() / denom).item()) if float(denom.item()) > 0 else 1.0
        tensor_manifest[name] = storage
        stats["stored_bytes"] += stored_bytes
        stats["raw_bytes_by_subsystem"][subsystem] += stored_bytes
        stats["raw_bytes_by_tensor_class"][tensor_class] += stored_bytes
        stats["tensor_stats"][name] = {
            "storage": storage,
            "mse": mse,
            "cosine": cosine,
            "stored_bytes": stored_bytes,
            "subsystem": subsystem,
            "tensor_class": tensor_class,
            "quant_stats": quant_stats,
        }

    metadata = {
        "format": "parameter_golf_research_export_v3_compact",
        "tensor_manifest": tensor_manifest,
    }
    stats["raw_bytes_by_subsystem"] = dict(sorted(stats["raw_bytes_by_subsystem"].items()))
    stats["raw_bytes_by_tensor_class"] = dict(sorted(stats["raw_bytes_by_tensor_class"].items()))
    return dict(grouped_payload), metadata, stats


def _compress_subsystem(subsystem: str, tensors: dict[str, Tensor], config: ExportConfig) -> tuple[str, int]:
    payload = {name: tensors[name] for name in sorted(tensors)}
    compressed = _compress_bytes(_torch_save_bytes({"payload": payload}), config)
    return subsystem, len(compressed)


def serialize_export_blob(
    grouped_payload: dict[str, dict[str, Tensor]],
    metadata: dict[str, Any],
    config: ExportConfig,
) -> tuple[bytes, dict[str, Any]]:
    compressed_bytes_by_subsystem: dict[str, int] = {}
    subsystems = sorted(grouped_payload)
    if len(subsystems) > 1:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        with ThreadPoolExecutor(max_workers=min(len(subsystems), os.cpu_count() or 4)) as pool:
            futures = {
                pool.submit(_compress_subsystem, sub, grouped_payload[sub], config): sub
                for sub in subsystems
            }
            for future in as_completed(futures):
                sub, nbytes = future.result()
                compressed_bytes_by_subsystem[sub] = nbytes
    else:
        for subsystem in subsystems:
            _, nbytes = _compress_subsystem(subsystem, grouped_payload[subsystem], config)
            compressed_bytes_by_subsystem[subsystem] = nbytes
    projected_artifact_bytes = int(sum(compressed_bytes_by_subsystem.values()))
    projected_limit = config.submission_cap_bytes - config.projected_size_margin_bytes
    if config.fail_fast_projected_size and projected_artifact_bytes > projected_limit:
        raise ValueError(
            "Projected compressed model exceeds submission cap margin: "
            f"{projected_artifact_bytes} > {projected_limit} "
            f"(cap={config.submission_cap_bytes} margin={config.projected_size_margin_bytes})"
        )
    merged_payload = _merge_grouped_payload(grouped_payload)
    blob = _compress_bytes(_torch_save_bytes({"payload": merged_payload}), config)
    artifact_stats = {
        "artifact_bytes": len(blob),
        "compressed_bytes_by_subsystem": dict(sorted(compressed_bytes_by_subsystem.items())),
        "projected_artifact_bytes": projected_artifact_bytes,
        "submission_cap_bytes": config.submission_cap_bytes,
        "projected_size_margin_bytes": config.projected_size_margin_bytes,
        "outer_metadata_bytes": 0,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    return blob, artifact_stats


def deserialize_export_blob(blob: bytes, config: ExportConfig) -> tuple[dict[str, dict[str, Tensor]], dict[str, Any], dict[str, Any]]:
    outer: dict[str, Any] | None = None
    raw_loaded = False
    try:
        candidate = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
        if isinstance(candidate, dict) and "subsystem_blobs" in candidate:
            outer = candidate
            raw_loaded = True
    except Exception:
        outer = None

    if raw_loaded and outer is not None:
        grouped_payload: dict[str, dict[str, Tensor]] = {}
        compressor = str(outer.get("compressor", config.normalized_compressor()))
        for subsystem, compressed in outer["subsystem_blobs"].items():
            inner = torch.load(
                io.BytesIO(_decompress_bytes(compressed, config, compressor=compressor)),
                map_location="cpu",
                weights_only=False,
            )
            grouped_payload[subsystem] = inner["payload"]
        artifact_stats = {
            "artifact_bytes": len(blob),
            "compressed_bytes_by_subsystem": {
                subsystem: len(compressed) for subsystem, compressed in outer["subsystem_blobs"].items()
            },
            "outer_metadata_bytes": len(blob) - sum(len(compressed) for compressed in outer["subsystem_blobs"].values()),
            "sha256": hashlib.sha256(blob).hexdigest(),
        }
        return grouped_payload, outer["metadata"], artifact_stats

    outer = torch.load(io.BytesIO(_decompress_bytes(blob, config)), map_location="cpu", weights_only=False)
    merged_payload = outer["payload"]
    grouped_payload = defaultdict(dict)
    for name, tensor in merged_payload.items():
        base_name = name.removesuffix(".q").removesuffix(".scale")
        subsystem, tensor_class = classify_tensor(base_name)
        if subsystem == "other" or tensor_class == "other":
            raise ValueError(f"Unclassified tensor in export artifact: {base_name}")
        grouped_payload[subsystem][name] = tensor

    compressed_bytes_by_subsystem: dict[str, int] = {}
    for subsystem in sorted(grouped_payload):
        payload = {name: grouped_payload[subsystem][name] for name in sorted(grouped_payload[subsystem])}
        compressed_bytes_by_subsystem[subsystem] = len(_compress_bytes(_torch_save_bytes({"payload": payload}), config))
    payload_only_blob = _compress_bytes(_torch_save_bytes({"payload": _merge_grouped_payload(grouped_payload)}), config)
    artifact_stats = {
        "artifact_bytes": len(blob),
        "compressed_bytes_by_subsystem": dict(sorted(compressed_bytes_by_subsystem.items())),
        "projected_artifact_bytes": len(payload_only_blob),
        "outer_metadata_bytes": 0,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    return dict(grouped_payload), {"format": outer.get("format", "parameter_golf_research_export_v2_compact")}, artifact_stats


def dequantize_export(
    grouped_payload: dict[str, dict[str, Tensor]],
    metadata: dict[str, Any],
    template_state: dict[str, Tensor],
) -> dict[str, Tensor]:
    merged = _merge_grouped_payload(grouped_payload)
    output: dict[str, Tensor] = {}
    for name, template in template_state.items():
        if name in merged:
            output[name] = _reconstruct_tensor("passthrough", None, None, merged[name], template.dtype)
            continue
        quant_key = name + ".q"
        scale_key = name + ".scale"
        if quant_key in merged and scale_key in merged:
            output[name] = _reconstruct_tensor("quantized", merged[quant_key], merged[scale_key], None, template.dtype)
            continue
        raise KeyError(f"Missing exported tensor payload for {name}")
    return output


def partition_named_parameters(model: nn.Module) -> dict[str, list[tuple[str, nn.Parameter]]]:
    token_params: list[tuple[str, nn.Parameter]] = []
    matrix_params: list[tuple[str, nn.Parameter]] = []
    scalar_params: list[tuple[str, nn.Parameter]] = []
    head_params: list[tuple[str, nn.Parameter]] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("lm_head."):
            head_params.append((name, param))
            continue
        if name.startswith("tok_emb.") or name.startswith("bigram.embed.") or name.startswith("ve_shared.embed."):
            token_params.append((name, param))
            continue
        if param.ndim == 2 and not any(pattern in name for pattern in CONTROL_NAME_PATTERNS):
            matrix_params.append((name, param))
            continue
        scalar_params.append((name, param))
    return {
        "token": token_params,
        "matrix": matrix_params,
        "scalar": scalar_params,
        "head": head_params,
    }

# ===== END GENERATED SECTION: CORE =====


# ===== BEGIN GENERATED SECTION: TRAIN =====


import copy
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import sys as _sys
core_module = _sys.modules[__name__]

PUBLIC_WINNER_GIT_REF = ""
PUBLIC_WINNER_COMMIT = ""
PUBLIC_WINNER_URL = ""


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_cuda() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if torch.cuda.is_available():
        from torch.backends.cuda import enable_cudnn_sdp, enable_flash_sdp, enable_math_sdp, enable_mem_efficient_sdp

        enable_cudnn_sdp(False)
        enable_flash_sdp(True)
        enable_mem_efficient_sdp(False)
        enable_math_sdp(False)


def _build_logger(run_id: str, out_dir: str, master_process: bool):
    logfile = None
    if master_process:
        os.makedirs(out_dir, exist_ok=True)
        logfile = os.path.join(out_dir, f"{run_id}.txt")
        print(logfile)

    def log0(msg: str, console: bool = True) -> None:
        if not master_process:
            return
        if console:
            print(msg)
        if logfile is not None:
            with open(logfile, "a", encoding="utf-8") as handle:
                print(msg, file=handle)

    return log0, logfile


def _lr_mul(config: ExperimentConfig, step: int, elapsed_ms: float) -> float:
    if config.train.warmdown_iters <= 0:
        return 1.0
    max_wallclock_ms = 1000.0 * config.train.max_wallclock_seconds if config.train.max_wallclock_seconds > 0 else None
    if max_wallclock_ms is None or config.train.iterations > 0:
        warmdown_start = max(config.train.iterations - config.train.warmdown_iters, 0)
        if warmdown_start <= step < config.train.iterations:
            return max((config.train.iterations - step) / max(config.train.warmdown_iters, 1), 0.0)
        return 1.0
    step_ms = elapsed_ms / max(step, 1)
    warmdown_ms = config.train.warmdown_iters * step_ms
    remaining_ms = max(max_wallclock_ms - elapsed_ms, 0.0)
    if remaining_ms <= warmdown_ms:
        return remaining_ms / max(warmdown_ms, 1e-9)
    return 1.0


def _measure_phase_ms(phase_timings: dict[str, Any], key: str, fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    result = fn()
    torch.cuda.synchronize()
    phase_timings[key] = 1000.0 * (time.perf_counter() - start)
    return result


def main() -> None:
    config = ExperimentConfig.from_env()
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 0:
        raise ValueError(f"WORLD_SIZE must be positive, got {world_size}")
    if 8 % world_size != 0:
        raise ValueError(f"WORLD_SIZE={world_size} must divide 8 so grad_accum_steps stays integral")
    if distributed and config.train.enable_compile and config.train.qat_mode != "off":
        raise RuntimeError(
            "QAT_MODE!=off with ENABLE_COMPILE=1 under DDP is currently unsupported. "
            "Use QAT_MODE=off for the record run, or rerun with ENABLE_COMPILE=0 to debug QAT safely."
        )
    grad_accum_steps = 8 // world_size
    grad_scale = 1.0 / grad_accum_steps
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for research/train.py")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    master_process = rank == 0
    _configure_cuda()
    log0, logfile = _build_logger(config.train.run_id, config.train.out_dir, master_process)

    code = Path(__file__).read_text(encoding="utf-8")
    log0(code, console=False)
    log0("=" * 100, console=False)
    log0(f"Running Python {sys.version}", console=False)
    log0(f"Running PyTorch {torch.__version__}", console=False)
    log0(f"Public winner ref: {PUBLIC_WINNER_GIT_REF}", console=False)
    log0(f"Public winner commit: {PUBLIC_WINNER_COMMIT}", console=False)
    log0(f"Public winner URL: {PUBLIC_WINNER_URL}", console=False)
    log0(
        subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False).stdout,
        console=False,
    )
    log0("=" * 100, console=False)
    log0(config.to_json(), console=False)

    _seed_everything(config.train.seed)
    if config.train.enable_compile:
        core_module.zeropower_via_newtonschulz5 = torch.compile(
            core_module.zeropower_via_newtonschulz5,
            dynamic=False,
            fullgraph=True,
        )
    sp = spm.SentencePieceProcessor(model_file=config.data.tokenizer_path)
    if int(sp.vocab_size()) != config.data.vocab_size:
        raise ValueError(
            f"VOCAB_SIZE={config.data.vocab_size} does not match tokenizer vocab_size={int(sp.vocab_size())}"
        )
    effective_eval_seq_len = max(config.train.train_seq_len, config.eval.eval_seq_len)
    val_tokens = load_validation_tokens(
        config.data.val_glob,
        effective_eval_seq_len,
        max_seqs=config.eval.val_max_seqs,
    )
    luts = build_sentencepiece_luts(sp, config.data.vocab_size, device)
    log0(f"val_bpb:enabled tokenizer_kind=sentencepiece tokenizer_path={config.data.tokenizer_path}")
    log0(f"train_loader:dataset:{Path(config.data.data_path).resolve().name}")
    log0(f"val_loader:shards pattern={config.data.val_glob} tokens:{val_tokens.numel() - 1}")
    if config.eval.val_max_seqs > 0:
        log0(f"val_loader:max_seqs:{config.eval.val_max_seqs}")

    CastedLinear._qat_mode = config.train.qat_mode
    CastedLinear._qat_enabled = config.train.qat_enabled and config.train.qat_start_threshold <= 0
    base_model = ParameterGolfModel(config.model, config.data.vocab_size).to(device).bfloat16()
    for module in base_model.modules():
        if isinstance(module, CastedLinear):
            module.float()
    restore_low_dim_params_to_fp32(base_model)
    model: torch.nn.Module = base_model
    if config.train.enable_compile:
        model = torch.compile(base_model, dynamic=False, fullgraph=True)
    if distributed:
        model = DDP(model, device_ids=[local_rank], broadcast_buffers=False)

    partitions = partition_named_parameters(base_model)
    token_params = [param for _, param in partitions["token"]]
    matrix_params = [param for _, param in partitions["matrix"]]
    scalar_params = [param for _, param in partitions["scalar"]]
    head_params = [param for _, param in partitions["head"]]
    optimizer_tok = torch.optim.AdamW(
        [{"params": token_params, "lr": config.train.tied_embed_lr, "base_lr": config.train.tied_embed_lr}],
        betas=(config.train.beta1, config.train.beta2),
        eps=config.train.adam_eps,
        weight_decay=config.train.adam_wd,
        fused=True,
    )
    optimizer_muon = Muon(
        matrix_params,
        lr=config.train.matrix_lr,
        momentum=config.train.muon_momentum,
        backend_steps=config.train.muon_backend_steps,
        weight_decay=config.train.muon_wd,
        banking_enabled=config.train.muon_banking_enabled,
        bank_min_tensors=config.train.muon_bank_min_tensors,
    )
    for group in optimizer_muon.param_groups:
        group["base_lr"] = config.train.matrix_lr
    optimizer_scalar = torch.optim.AdamW(
        [{"params": scalar_params, "lr": config.train.scalar_lr, "base_lr": config.train.scalar_lr}],
        betas=(config.train.beta1, config.train.beta2),
        eps=config.train.adam_eps,
        weight_decay=config.train.adam_wd,
        fused=True,
    )
    optimizers: list[torch.optim.Optimizer] = [optimizer_tok, optimizer_muon, optimizer_scalar]
    if head_params:
        optimizer_head = torch.optim.Adam(
            [{"params": head_params, "lr": config.train.head_lr, "base_lr": config.train.head_lr}],
            betas=(config.train.beta1, config.train.beta2),
            eps=config.train.adam_eps,
            fused=True,
        )
        optimizers.insert(1, optimizer_head)

    log0(f"model_params:{sum(p.numel() for p in base_model.parameters())}")
    log0(f"param_breakdown:{json.dumps(base_model.parameter_breakdown(), sort_keys=True)}")
    log0(f"world_size:{world_size} grad_accum_steps:{grad_accum_steps}")
    log0(f"flash_attn_3_loaded:{core_module.flash_attn_3_func is not None}")
    log0("sdp_backends:cudnn=False flash=True mem_efficient=False math=False")
    log0(
        f"train_batch_tokens:{config.train.train_batch_tokens} train_seq_len:{config.train.train_seq_len} "
        f"iterations:{config.train.iterations} warmup_steps:{config.train.warmup_steps} "
        f"max_wallclock_seconds:{config.train.max_wallclock_seconds:.3f}"
    )
    log0(
        f"activation_mode:{config.model.activation_mode} "
        f"export_quantizer:{config.export.export_quantizer}"
    )
    log0(
        f"muon:banking_enabled:{config.train.muon_banking_enabled} "
        f"bank_min_tensors:{config.train.muon_bank_min_tensors}"
    )
    if master_process:
        log0(f"muon_banks:{json.dumps(optimizer_muon.describe_banks(), sort_keys=True)}", console=False)
    log0(
        f"moonshot lower_replace_layers:{config.model.lower_replace_layers} "
        f"local_shared_blocks:{config.model.local_shared_blocks} "
        f"use_unet_skips:{config.model.use_unet_skips}"
    )
    log0(f"seed:{config.train.seed}")

    train_loader = DistributedTokenLoader(config.data.train_glob, rank, world_size, device)

    def zero_grad_all() -> None:
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)

    if config.train.warmup_steps > 0:
        initial_model_state = {name: tensor.detach().cpu().clone() for name, tensor in base_model.state_dict().items()}
        initial_optimizer_states = [copy.deepcopy(optimizer.state_dict()) for optimizer in optimizers]
        model.train()
        for warmup_step in range(config.train.warmup_steps):
            zero_grad_all()
            for micro_step in range(grad_accum_steps):
                if distributed:
                    model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
                x, y = train_loader.next_batch(
                    config.train.train_batch_tokens,
                    config.train.train_seq_len,
                    grad_accum_steps,
                )
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                    loss = model(x, y)
                (loss * grad_scale).backward()
            for optimizer in optimizers:
                optimizer.step()
            zero_grad_all()
            if config.train.warmup_steps <= 20 or warmup_step + 1 == config.train.warmup_steps:
                log0(f"warmup_step:{warmup_step + 1}/{config.train.warmup_steps}")
        base_model.load_state_dict(initial_model_state, strict=True)
        for optimizer, state in zip(optimizers, initial_optimizer_states, strict=True):
            optimizer.load_state_dict(state)
        zero_grad_all()
        if distributed:
            model.require_backward_grad_sync = True
        train_loader = DistributedTokenLoader(config.data.train_glob, rank, world_size, device)

    sample_probe_batch: torch.Tensor | None = None
    qat_runtime_blocked = False
    training_time_ms = 0.0
    stop_after_step: int | None = None
    phase_timings: dict[str, Any] = {
        "quantize_ms": 0.0,
        "serialize_ms": 0.0,
        "roundtrip_eval_ms": 0.0,
        "sliding_eval_ms": 0.0,
        "skipped": {
            "export": bool(config.train.skip_export),
            "roundtrip_eval": bool(config.train.skip_export or config.train.skip_roundtrip_eval),
            "sliding_eval": bool(config.train.skip_export or config.train.skip_sliding_eval),
        },
    }
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    step = 0
    while True:
        last_step = step == config.train.iterations or (stop_after_step is not None and step >= stop_after_step)
        should_validate = last_step or (
            config.train.val_loss_every > 0 and step % config.train.val_loss_every == 0
        )
        if should_validate:
            torch.cuda.synchronize()
            training_time_ms += 1000.0 * (time.perf_counter() - t0)
            result = eval_standard(
                config,
                model,
                rank,
                world_size,
                device,
                grad_accum_steps,
                val_tokens,
                luts,
                eval_seq_len=config.eval.eval_seq_len,
            )
            log0(
                f"step:{step}/{config.train.iterations} val_loss:{result.val_loss:.4f} "
                f"val_bpb:{result.val_bpb:.4f} train_time:{training_time_ms:.0f}ms "
                f"step_avg:{training_time_ms / max(step, 1):.2f}ms"
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()

        if last_step:
            if stop_after_step is not None and step < config.train.iterations:
                log0(
                    f"stopping_early: wallclock_cap train_time:{training_time_ms:.0f}ms "
                    f"step:{step}/{config.train.iterations}"
                )
            break

        elapsed_ms = training_time_ms + 1000.0 * (time.perf_counter() - t0)
        scale = _lr_mul(config, step, elapsed_ms)
        if (
            config.train.qat_mode != "off"
            and config.train.late_qat_threshold > 0
            and scale < config.train.late_qat_threshold
            and not CastedLinear._qat_enabled
            and not qat_runtime_blocked
        ):
            if sample_probe_batch is not None:
                probe = probe_qat_activation(base_model, sample_probe_batch)
                runtime_probe = probe_qat_runtime(model, sample_probe_batch)
                log0(f"late_qat_probe:{json.dumps(probe, sort_keys=True)}")
                log0(f"late_qat_runtime_probe:{json.dumps(runtime_probe, sort_keys=True)}")
                if config.train.enable_compile and runtime_probe["runtime_loss_abs_diff"] == 0.0:
                    log0(f"late_qat:compile_blocks_qat disabling_compile_for_qat mode:{config.train.qat_mode}")
                    # Unwrap to base_model (skip DDP re-wrap to avoid NCCL state conflict)
                    model = base_model
                CastedLinear._qat_enabled = True
                log0(f"late_qat:enabled step:{step} scale:{scale:.4f} mode:{config.train.qat_mode}")
            else:
                CastedLinear._qat_enabled = True
                log0(f"late_qat:enabled step:{step} scale:{scale:.4f} mode:{config.train.qat_mode}")
        if CastedLinear._qat_mode == "soft_round" and CastedLinear._qat_enabled:
            qat_progress = max(0.0, 1.0 - scale / max(config.train.late_qat_threshold, 0.01))
            CastedLinear._soft_round_alpha = 1.0 + 15.0 * qat_progress
        zero_grad_all()
        train_loss = torch.zeros((), device=device)
        for micro_step in range(grad_accum_steps):
            if distributed:
                model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
            x, y = train_loader.next_batch(
                config.train.train_batch_tokens,
                config.train.train_seq_len,
                grad_accum_steps,
            )
            if sample_probe_batch is None:
                sample_probe_batch = x[:1].detach()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                loss = model(x, y)
            train_loss += loss.detach()
            (loss * grad_scale).backward()
        train_loss /= grad_accum_steps
        frac = min(step / config.train.muon_momentum_warmup_steps, 1.0) if config.train.muon_momentum_warmup_steps > 0 else 1.0
        muon_momentum = (
            (1.0 - frac) * config.train.muon_momentum_warmup_start + frac * config.train.muon_momentum
        )
        for group in optimizer_muon.param_groups:
            group["momentum"] = muon_momentum
        for optimizer in optimizers:
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale
        if config.train.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), config.train.grad_clip_norm)
        for optimizer in optimizers:
            optimizer.step()
        zero_grad_all()

        step += 1
        approx_training_time_ms = training_time_ms + 1000.0 * (time.perf_counter() - t0)
        should_log_train = (
            config.train.train_log_every > 0
            and (step <= 10 or step % config.train.train_log_every == 0 or stop_after_step is not None)
        )
        if should_log_train:
            log0(
                f"step:{step}/{config.train.iterations} train_loss:{train_loss.item():.4f} "
                f"train_time:{approx_training_time_ms:.0f}ms step_avg:{approx_training_time_ms / step:.2f}ms"
            )
        reached_cap = (
            config.train.max_wallclock_seconds > 0
            and approx_training_time_ms >= 1000.0 * config.train.max_wallclock_seconds
        )
        if distributed and config.train.max_wallclock_seconds > 0:
            reached_cap_tensor = torch.tensor(int(reached_cap), device=device)
            dist.all_reduce(reached_cap_tensor, op=dist.ReduceOp.MAX)
            reached_cap = bool(reached_cap_tensor.item())
        if stop_after_step is None and reached_cap:
            stop_after_step = step

    log0(
        f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
        f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB"
    )

    state_dict = base_model.artifact_state_dict()
    artifact_stats_rt: dict[str, Any] | None = None
    compiled_eval_model: torch.nn.Module | None = None
    roundtrip = None
    sliding = None

    def ensure_export_eval_model() -> tuple[torch.nn.Module, dict[str, Any]]:
        nonlocal compiled_eval_model, artifact_stats_rt
        if compiled_eval_model is None or artifact_stats_rt is None:
            with open(config.export.export_name, "rb") as handle:
                export_blob_disk = handle.read()
            payload_rt, metadata_rt, artifact_stats_rt_local = deserialize_export_blob(export_blob_disk, config.export)
            roundtrip_state = dequantize_export(payload_rt, metadata_rt, state_dict)
            eval_model = ParameterGolfModel.from_exported_state(roundtrip_state, config.model, config.data.vocab_size, device)
            compiled_eval_model = eval_model
            if config.train.enable_compile:
                compiled_eval_model = torch.compile(eval_model, dynamic=False, fullgraph=True)
            artifact_stats_rt = artifact_stats_rt_local
        return compiled_eval_model, artifact_stats_rt

    if config.train.skip_export:
        log0("export skipped")
        log0("final_research_export_roundtrip skipped")
        log0("final_research_export_sliding skipped")
    else:
        payload, metadata, export_stats = _measure_phase_ms(
            phase_timings,
            "quantize_ms",
            lambda: quantize_for_export(state_dict, config.export),
        )
        export_blob, compressed_stats = _measure_phase_ms(
            phase_timings,
            "serialize_ms",
            lambda: serialize_export_blob(payload, metadata, config.export),
        )
        export_stats.update(compressed_stats)
        export_stats["public_winner_ref"] = PUBLIC_WINNER_GIT_REF
        export_stats["public_winner_commit"] = PUBLIC_WINNER_COMMIT
        if master_process:
            with open(config.export.export_name, "wb") as handle:
                handle.write(export_blob)
            code_bytes = len(code.encode("utf-8"))
            log0(f"Serialized model research_export: {compressed_stats['artifact_bytes']} bytes")
            log0(f"Code size: {code_bytes} bytes")
            log0(f"Total submission size research_export: {compressed_stats['artifact_bytes'] + code_bytes} bytes")
            log0(f"artifact_stats:{json.dumps(export_stats, sort_keys=True)}", console=False)

        if distributed:
            dist.barrier()

        forced_skip_roundtrip = config.train.skip_roundtrip_eval
        forced_skip_sliding = config.train.skip_sliding_eval

        if forced_skip_roundtrip:
            log0("final_research_export_roundtrip skipped")
        else:
            artifact_stats_rt, roundtrip = _measure_phase_ms(
                phase_timings,
                "roundtrip_eval_ms",
                lambda: (
                    lambda model_and_stats: (
                        model_and_stats[1],
                        eval_standard(
                            config,
                            model_and_stats[0],
                            rank,
                            world_size,
                            device,
                            grad_accum_steps,
                            val_tokens,
                            luts,
                            eval_seq_len=config.eval.eval_seq_len,
                        ),
                    )
                )(ensure_export_eval_model()),
            )
            log0(
                f"final_research_export_roundtrip val_loss:{roundtrip.val_loss:.4f} "
                f"val_bpb:{roundtrip.val_bpb:.4f} eval_time:{roundtrip.eval_ms:.0f}ms"
            )

        if forced_skip_sliding:
            log0("final_research_export_sliding skipped")
        else:
            artifact_stats_rt, sliding = _measure_phase_ms(
                phase_timings,
                "sliding_eval_ms",
                lambda: (
                    lambda model_and_stats: (
                        model_and_stats[1],
                        eval_sliding(
                            config,
                            model_and_stats[0],
                            device,
                            val_tokens,
                            luts,
                            stride=config.eval.sliding_stride,
                            eval_seq_len=config.eval.eval_seq_len,
                        ),
                    )
                )(ensure_export_eval_model()),
            )
            log0(
                f"final_research_export_sliding val_loss:{sliding.val_loss:.4f} val_bpb:{sliding.val_bpb:.4f} "
                f"stride:{sliding.stride} eval_time:{sliding.eval_ms:.0f}ms"
            )

        if master_process and roundtrip is not None:
            log0(f"final_research_export_exact val_loss:{roundtrip.val_loss:.8f} val_bpb:{roundtrip.val_bpb:.8f}")
        if master_process and sliding is not None:
            log0(f"final_research_export_sliding_exact val_loss:{sliding.val_loss:.8f} val_bpb:{sliding.val_bpb:.8f}")
        if master_process and artifact_stats_rt is not None:
            log0(f"roundtrip_artifact_stats:{json.dumps(artifact_stats_rt, sort_keys=True)}", console=False)

    log0(f"phase_timings:{json.dumps(phase_timings, sort_keys=True)}")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

# ===== END GENERATED SECTION: TRAIN =====
