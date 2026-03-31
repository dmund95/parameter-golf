"""
Training speed profiler for train_gpt.py.

Usage (single GPU, for DGX Spark / local profiling):
    python profile_training.py

Usage (with nsys for system-level trace):
    nsys profile --trace=cuda,nvtx,osrt --output=profile_out python profile_training.py

The script runs a short training loop (~30 steps) and produces:
  - profile_trace/          Chrome/Perfetto JSON traces (open in chrome://tracing)
  - profile_trace.txt       Human-readable op summary sorted by CUDA time

Set PROFILE_STEPS (default 20) and WARMUP_STEPS (default 5) via env vars.
"""

from __future__ import annotations

import copy
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile, record_function, schedule

# Pull everything from the training script so we're profiling the exact same code paths.
sys.path.insert(0, str(Path(__file__).parent))
import train_gpt
from train_gpt import (
    GPT,
    Hyperparameters,
    DistributedTokenLoader,
    Muon,
    CastedLinear,
    Rotary,
    CONTROL_TENSOR_NAME_PATTERNS,
    restore_low_dim_params_to_fp32,
    zeropower_via_newtonschulz5,
    zeropower_via_newtonschulz5_batched,
)

# -----------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------
PROFILE_STEPS   = int(os.environ.get("PROFILE_STEPS",  "20"))
WARMUP_STEPS    = int(os.environ.get("WARMUP_STEPS",   "5"))   # profiler skip steps
ACTIVE_STEPS    = int(os.environ.get("ACTIVE_STEPS",   "10"))  # profiler record steps
REPEAT_CYCLES   = int(os.environ.get("REPEAT_CYCLES",  "1"))
OUT_DIR         = os.environ.get("PROFILE_OUT_DIR",     "cudagraph_trace")

os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------------------------------------------------------
# Distributed / device setup (mirrors train_gpt.py exactly)
# -----------------------------------------------------------------------
distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
rank        = int(os.environ.get("RANK", "0"))
world_size  = int(os.environ.get("WORLD_SIZE", "1"))
local_rank  = int(os.environ.get("LOCAL_RANK", "0"))

if not torch.cuda.is_available():
    raise RuntimeError("CUDA required")

device = torch.device("cuda", local_rank)
torch.cuda.set_device(device)

if distributed:
    dist.init_process_group(backend="nccl", device_id=device)
    dist.barrier()

master = rank == 0

grad_accum_steps = 8 // world_size
grad_scale       = 1.0 / grad_accum_steps

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torch.backends.cuda import (
    enable_cudnn_sdp, enable_flash_sdp, enable_mem_efficient_sdp, enable_math_sdp,
)
enable_cudnn_sdp(False);  enable_flash_sdp(True)
enable_mem_efficient_sdp(False);  enable_math_sdp(False)

# -----------------------------------------------------------------------
# Hyperparameters (use defaults, override for speed)
# -----------------------------------------------------------------------
args = Hyperparameters()
# Override iterations/wallclock so we don't hit those limits
args.iterations = PROFILE_STEPS + WARMUP_STEPS + 5
args.max_wallclock_seconds = 0.0   # disable wallclock cap during profiling
args.val_loss_every = 0            # skip validation

# -----------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------
train_gpt.zeropower_via_newtonschulz5 = torch.compile(zeropower_via_newtonschulz5, mode="reduce-overhead")
train_gpt.zeropower_via_newtonschulz5_batched = torch.compile(zeropower_via_newtonschulz5_batched, mode="reduce-overhead")

base_model = GPT(
    vocab_size=args.vocab_size,
    num_layers=args.num_layers,
    model_dim=args.model_dim,
    num_heads=args.num_heads,
    num_kv_heads=args.num_kv_heads,
    mlp_mult=args.mlp_mult,
    tie_embeddings=args.tie_embeddings,
    tied_embed_init_std=args.tied_embed_init_std,
    logit_softcap=args.logit_softcap,
    rope_base=args.rope_base,
    qk_gain_init=args.qk_gain_init,
).to(device).bfloat16()

for module in base_model.modules():
    if isinstance(module, CastedLinear):
        module.float()
    if isinstance(module, Rotary):
        module.inv_freq.data = module.inv_freq.data.float()
restore_low_dim_params_to_fp32(base_model)

# Pre-populate Rotary cos/sin cache on the base model before torch.compile so that
# _cos_cached / _sin_cached are plain tensors (not cudagraph outputs).  This prevents
# the "overwritten by a subsequent run" aliasing error when replaying graphs across
# gradient-accumulation microbatches.
for module in base_model.modules():
    if isinstance(module, Rotary):
        module(args.train_seq_len, device, torch.bfloat16)

compiled_model = torch.compile(base_model, dynamic=False, fullgraph=True, mode="reduce-overhead")
model: nn.Module = (
    nn.parallel.DistributedDataParallel(
        compiled_model, device_ids=[local_rank], broadcast_buffers=False
    )
    if distributed
    else compiled_model
)

# -----------------------------------------------------------------------
# Optimizers (same groups as train_gpt.py)
# -----------------------------------------------------------------------
block_named_params = list(base_model.blocks.named_parameters())
matrix_params = [
    p for name, p in block_named_params
    if p.ndim == 2 and not any(pat in name for pat in CONTROL_TENSOR_NAME_PATTERNS)
]
scalar_params = [
    p for name, p in block_named_params
    if p.ndim < 2 or any(pat in name for pat in CONTROL_TENSOR_NAME_PATTERNS)
]
if base_model.skip_weights.numel() > 0:
    scalar_params.append(base_model.skip_weights)

token_lr = args.tied_embed_lr if args.tie_embeddings else args.embed_lr
optimizer_tok = torch.optim.Adam(
    [{"params": [base_model.tok_emb.weight], "lr": token_lr, "base_lr": token_lr}],
    betas=(args.beta1, args.beta2), eps=args.adam_eps, fused=True,
)
optimizer_muon = Muon(
    matrix_params, lr=args.matrix_lr, momentum=args.muon_momentum,
    backend_steps=args.muon_backend_steps,
)
for group in optimizer_muon.param_groups:
    group["base_lr"] = args.matrix_lr
optimizer_scalar = torch.optim.Adam(
    [{"params": scalar_params, "lr": args.scalar_lr, "base_lr": args.scalar_lr}],
    betas=(args.beta1, args.beta2), eps=args.adam_eps, fused=True,
)
optimizers = [optimizer_tok, optimizer_muon, optimizer_scalar]

# -----------------------------------------------------------------------
# Data loader
# -----------------------------------------------------------------------
train_loader = DistributedTokenLoader(args.train_files, rank, world_size, device)

def zero_grad_all():
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)

# -----------------------------------------------------------------------
# JIT warmup (prime compile + GPU kernels before profiling)
# -----------------------------------------------------------------------
if master:
    print(f"[profile] Warming up {args.warmup_steps} steps to prime torch.compile...")

model.train()
for _ in range(args.warmup_steps):
    zero_grad_all()
    torch.compiler.cudagraph_mark_step_begin()
    for micro_step in range(grad_accum_steps):
        if distributed:
            model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
        x, y = train_loader.next_batch(args.train_batch_tokens, args.train_seq_len, grad_accum_steps)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            with record_function("forward"):
                loss = model(x, y)
        with record_function("backward"):
            (loss * grad_scale).backward()
    with record_function("optimizer_step"):
        for opt in optimizers:
            opt.step()
    zero_grad_all()

torch.cuda.synchronize()
if master:
    print("[profile] Warmup done. Starting profiled steps...")

# -----------------------------------------------------------------------
# Profiled training loop
# -----------------------------------------------------------------------
prof_schedule = schedule(
    skip_first=0,
    wait=0,
    warmup=2,           # let profiler warm up its own buffers
    active=ACTIVE_STEPS,
    repeat=REPEAT_CYCLES,
)

def on_trace_ready(p):
    if not master:
        return
    # Chrome/Perfetto trace (open in chrome://tracing or ui.perfetto.dev)
    trace_file = f"{OUT_DIR}/trace_rank{rank}.json"
    p.export_chrome_trace(trace_file)
    print(f"[profile] Chrome trace written: {trace_file}")

    # Human-readable table grouped by op, sorted by CUDA time
    key_averages = p.key_averages(group_by_input_shape=True)
    table = key_averages.table(
        sort_by="self_cuda_time_total",
        row_limit=40,
        max_name_column_width=60,
    )
    summary_file = f"{OUT_DIR}/summary_rank{rank}.txt"
    with open(summary_file, "w") as f:
        f.write(table)
    print(f"[profile] Summary written: {summary_file}")
    print("\n--- Top CUDA ops (self time) ---")
    print(key_averages.table(sort_by="self_cuda_time_total", row_limit=20))

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=prof_schedule,
    on_trace_ready=on_trace_ready,
    record_shapes=True,
    profile_memory=True,
    with_stack=False,   # True gives better attribution but slows profiling a lot
    with_flops=True,
) as prof:
    for step in range(PROFILE_STEPS):
        zero_grad_all()

        with record_function("data_load"):
            x_batches, y_batches = [], []
            for micro_step in range(grad_accum_steps):
                x, y = train_loader.next_batch(
                    args.train_batch_tokens, args.train_seq_len, grad_accum_steps
                )
                x_batches.append(x)
                y_batches.append(y)

        train_loss = torch.zeros((), device=device)
        torch.compiler.cudagraph_mark_step_begin()
        for micro_step in range(grad_accum_steps):
            if distributed:
                model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                with record_function("forward"):
                    loss = model(x_batches[micro_step], y_batches[micro_step])
            train_loss += loss.detach()
            with record_function("backward"):
                (loss * grad_scale).backward()
        train_loss /= grad_accum_steps

        with record_function("muon_step"):
            optimizer_muon.step()
        with record_function("adam_step"):
            optimizer_tok.step()
            optimizer_scalar.step()
        zero_grad_all()

        prof.step()

        if master and (step + 1) % 5 == 0:
            torch.cuda.synchronize()
            print(f"[profile] step {step + 1}/{PROFILE_STEPS}")

torch.cuda.synchronize()
if master:
    print(f"\n[profile] Done. Artifacts in: {OUT_DIR}/")
    print("[profile] View trace: open chrome://tracing -> Load -> trace_rank0.json")
    print("[profile] Or:        https://ui.perfetto.dev -> Open trace file")

    # Quick memory summary
    print(f"\n[profile] Peak GPU memory: "
          f"{torch.cuda.max_memory_allocated() // 1024 // 1024} MiB allocated, "
          f"{torch.cuda.max_memory_reserved() // 1024 // 1024} MiB reserved")

if distributed:
    dist.destroy_process_group()
