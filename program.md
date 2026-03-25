# parameter-golf autoresearch

Autonomous experimentation loop for the OpenAI parameter-golf competition.

## Competition Summary

**Goal**: Achieve the lowest val_bpb (bits per byte) on the FineWeb validation set.
**Metric**: val_bpb — lower is better. Tokenizer-agnostic compression quality.
**Model size cap**: 16,000,000 bytes total (code + compressed model weights, decimal MB).
**Training budget**: Under 10 minutes on 8×H100 SXM GPUs.

## Setup

To set up a new experiment session, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar24`). The branch `parameter-golf/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b parameter-golf/<tag>` from current `main`.
3. **Read the in-scope files** for full context:
   - `README.md` — leaderboard, competition rules, current records.
   - `train_gpt.py` — the only file you modify. Model architecture, optimizer, quantization, training loop.
4. **Verify data exists**: Check that `./data/` contains validation token shards. If not, tell the human to run the data preparation script.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**.

## Experimentation

All local experiments run on the **DGX Spark** (single GB200 GPU). This is not the competition hardware (8×H100), so wall-clock time is not directly comparable. Compare ideas by **val_bpb at a fixed token count**, not by time.

**The only file you edit is `train_gpt.py`.**

**DO NOT ASK FOR PERMISSIONS FOR TRIVIAL THINGS LIKE github access, git commit, write to file etc. The human may be away**

**What you CAN do:**
- Modify model architecture: depth, width, attention heads, MLP design, activations, normalization, positional encodings.
- Modify the optimizer: learning rate, schedule, weight decay, momentum, gradient clipping.
- Modify the quantization/serialization scheme to fit more model into 16MB.
- Modify training strategy: sequence length, batch size, gradient accumulation, mixed precision.
- Add or change evaluation logic (sliding window eval, etc.).

**What you CANNOT do:**
- Access validation data during training.
- Download external data or weights at eval time.
- Modify the scoring metric (`val_bpb` computation).
- Exceed 16,000,000 bytes total for the final compressed submission (code + model).
- Use external packages not already importable in the environment.

**The goal is simple: get the lowest val_bpb.** Everything in `train_gpt.py` is fair game. The 16MB size constraint is hard — always check model size after architectural changes.

**Simplicity criterion**: All else equal, simpler is better. A 0.001 bpb improvement that adds 500 lines of fragile code is probably not worth it. Removing code and getting equal or better results is a win.

**The first run**: Always establish the baseline first — run the script unmodified and record the result.

## Running an experiment

# Enter venv
```bash
source .venv/bin/activate
```

Launch with a fixed iteration count (not wall-clock time) so comparisons are token-count-normalized:

```bash
RUN_ID=<experiment_name> MAX_WALLCLOCK_SECONDS=1800 ITERATIONS=2000 TRAIN_BATCH_TOKENS=65536 VAL_LOSS_EVERY=0 VAL_BATCH_SIZE=65536 python3 train_gpt.py
```

`MAX_WALLCLOCK_SECONDS=1800` should be enough time to run 2000 iterations which is enough to differentiate ideas without taking too long locally. To ensure fair comparison across experiments, DO NOT change TRAIN_BATCH_TOKENS and VAL_BATCH_SIZE. Use the above args as is, feel free to change values for other arguments.

Extract results:

At the end of each run, extract the two numbers that matter:

```bash
less logs/{RUN_ID}.txt | grep "final_int8_zlib_roundtrip_exact\|Total submission size int8\|step:2000/2000 val_loss" | grep -v log0
```

Example output:
```
step:2000/2000 val_loss:2.4822 val_bpb:1.4701 train_time:749328ms step_avg:374.66ms
Total submission size int8+zlib: 15558219 bytes
final_int8_zlib_roundtrip_exact val_loss:2.48435655 val_bpb:1.47137589
```

First line contains val_bpb for original unquantized model. Extract the number, it goes in results.tsv
Second line contains the total submission size in bytes. Extract the number, it goes in results.tsv
Third line contains val_bpb for quantized model. Extract the number, it goes in results.tsv

## Logging results

Log every completed run to `results.tsv` (tab-separated, NOT comma-separated).

Header and columns:

```
commit	original_val_bpb    quantized_val_bpb   Submission_bytes status  description
```

1. `commit` — short git hash (7 chars)
2. `original_val_bpb` — val_bpb at end of run (use 0.000000 for crashes)
3. `quantized_val_bpb` — val_bpb at end of run (use 0.000000 for crashes)
3. `Submission_bytes` — Submissions= size in bytes, use 0 for crashes
4. `status` — `keep`, `discard`, or `crash`
5. `description` — short description of what was changed

Example:

```
commit	original_val_bpb	quantized_val_bpb    Submission_bytes	status	description
a1b2c3d	    1.224400            1.2345              14200000	    keep	baseline
b2c3d4e	    1.218300            1.2245              14150000	    keep	10 layers + dim 480
c3d4e5f	    1.231000            1.3412              14200000	    discard	SwiGLU activation
d4e5f6g	    0.000000	        0.0000	            crash	        depth   recurrence OOM
```

Do NOT commit results.tsv — leave it untracked.

## Deciding to promote to 8×H100

Local DGX Spark runs are for **ranking ideas**, not for final scores. Promote an idea to a full 8×H100 run only when:

1. val_bpb improves by **at least 0.05 bpb** over the current best local result (noise floor is ~0.001-0.002).
2. The final compressed model size is **under 15.8MB** (leave headroom for code size).
3. The idea does not dramatically increase per-step compute (verify step time hasn't doubled).

Tell the human when an idea meets the promotion threshold — do not attempt to launch 8×H100 runs yourself.

## The experiment loop

LOOP FOREVER:

1. Check git state: current branch and last commit.
2. Review `results.tsv` to understand what has been tried and what the current best is.
3. Propose and implement one experimental change in `train_gpt.py`.
4. `git commit` the change.
5. Run: `RUN_ID=<experiment_name> MAX_WALLCLOCK_SECONDS=1800 ITERATIONS=2000 TRAIN_BATCH_TOKENS=65536 VAL_LOSS_EVERY=0 VAL_BATCH_SIZE=65536 python3 train_gpt.py`
6. Extract results: `less logs/{RUN_ID}.txt | grep "final_int8_zlib_roundtrip_exact\|Total submission size int8\|step:2000/2000 val_loss" | grep -v log0`
7. If empty output, the run crashed. Read `tail -n 50 logs/{RUN_ID}.txt` for the traceback. Fix if trivial; otherwise log as crash, `git reset --hard HEAD~1`, and move on.
8. Log the result to `results.tsv`.
9. If val_bpb improved → keep the commit, advance.
10. If val_bpb is equal or worse → `git reset --hard HEAD~1`, discard.

**NEVER STOP**: Once the loop begins, do NOT pause to ask the human if you should continue. The human may be away. Run indefinitely until manually interrupted. If you run out of ideas, re-read the leaderboard records in `README.md`, look at commits in the records directory for inspiration, or try combining previous near-misses.

**Timeout**: If a run exceeds 20 minutes locally, kill it (`Ctrl+C`) and treat as a failure.

**Crashes**: Fix trivial bugs (typos, shape errors) and re-run. Discard fundamentally broken ideas.

**16MB budget tracking**: After every kept change, recheck compressed model size. If it creeps above 15.8MB, the next experiment must focus on reducing model size (better quantization, pruning, fewer parameters) before adding new features.

## Idea bank

https://github.com/openai/parameter-golf/issues/140 This webpage contains information regarding the top submissions and their techniques. It also contains some idea you can try to improve val_bpb value. 

Draw from this prioritized list. Cross off ideas as they are tried (update this section).

**Proven on leaderboard (high confidence):**
- [ ] 10 layers + smaller dim (e.g. dim=480) — current SOTA uses this
- [ ] Weight decay in Muon optimizer
- [ ] Spectral embedding initialization
- [ ] Longer sequence length (2048, 4096)
- [ ] Sliding window attention for training

**Architecture changes (medium confidence):**
- [ ] SwiGLU/GeGLU activation (already attempted — re-try with mlp_mult=3 for fair comparison)
- [ ] Reduce KV heads to 2 (MQA-style, free up params for more layers)
- [ ] Depth recurrence (shared block weights, N unique × M loops)
- [ ] Larger MLP multiplier (mlp_mult=3 or 4) with fewer layers

**Training strategy (low risk):**
- [ ] Extend warmdown to 20% of total steps
- [ ] Muon momentum warmup tuning
- [ ] Stochastic weight averaging (SWA) near end of training
- [ ] Gradient clipping tuning

**Quantization / compression (affects 16MB budget):**
- [ ] Increase magnitude pruning threshold (currently 3%)
- [ ] INT4 for MLP weights (currently INT5)
- [ ] zstandard compression (install zstandard package first)
- [ ] Per-channel scale granularity for attention weights
