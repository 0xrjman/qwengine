# qwengine

A C++20 / CUDA inference engine for **Qwen4-35B-A3B** ([`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated), built on Hessian-calibrated [`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4); companion imatrix GGUFs at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF)) on a single **NVIDIA RTX 5090** (Blackwell `sm_120a`, 32 GB VRAM) and system RAM.

Loads Hugging Face safetensors checkpoints directly with zero offline pack conversion, keeps all 40 layers of NVFP4 routed experts + FP8-row dense weights + MTP draft layer in VRAM (~21 GiB), and serves the 20.5 GB FP8-E4M3 per-layer n-gram embedding (PLE) table directly from `mmap`'d host RAM.

## Highlights

- **Direct Hugging Face safetensors loading**: ~4.0 s cold load from `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` (no repack step), keeping `embed_tokens` in VRAM when `>= 4 GiB` headroom is available.
- **100% GPU-resident NVFP4 MoE**: All 40 layers × 256 routed experts (top-8 softmax routing, `H=2048`, `I=512`) stay in VRAM (`16.88 GiB`, plus `0.42 GiB` for on-GPU-quantized MTP experts), decoded with native Blackwell `cvt.rn.bf16x2.e2m1x2` + `HMUL2.BF16`.
- **FP8-row dense weights & L2-resident draft head**: Dense linear projections quantized BF16 → FP8-E4M3 row-scaled on GPU at startup (`2.26 GiB` VRAM; `--dense bf16` validation mode available), plus an auto-built 32,768-row (64 MiB) L2-resident MTP draft head.
- **RAM/mmap FP8 PLE n-gram table**: 128-shard `160M × 128` FP8-E4M3 table (`19.07 GiB`) `mmap`'d directly from the safetensors shards and gathered into pinned device-mapped staging (`2 KiB/token`).
- **Full 128K context in 32 GB VRAM**: `22.48 GiB` total VRAM at `--ctx 131072 --prefill-chunk 4096 --kv k8v8 --spec auto`.
- **CUDA-graphed decode & verify (`T = 1..8`)**: Cost-model speculation over MTP (up to 3 drafts) and prompt lookup (up to 7 drafts), with exact speculative acceptance.
- **OpenAI-compatible HTTP server (`qwengine-serve`)**: Streaming `/v1/chat/completions`, `/v1/models`, `/health`, reasoning splitting (`xhigh` / `high` / `low` / `off`), thinking-budget control, XML tool-call parsing, and multi-turn KV/state prefix snapshots.

## Measured Performance (RTX 5090)

Measured on NVIDIA GeForce RTX 5090 (`sm_120a`, CUDA 13.4) with `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated`, `--kv k8v8`, `--dense fp8`, `--prefill-chunk 4096`:

| Workload | `--spec none` Prefill | `--spec none` Decode | `--spec auto` / `mtp` Prefill | `--spec auto` / `mtp` Decode | Spec Acceptance |
|---|---:|---:|---:|---:|---|
| `coding-turn1` (512 tok) | 1,684–1,696 tok/s | **395.8 tok/s** | 1,696 tok/s | **765.8 tok/s** (`auto`) | 1.52 MTP a/r |
| `coding-turn2` (512 tok) | 6,719–6,864 tok/s | **402.4 tok/s** | 6,864 tok/s | **624.8 tok/s** (`auto`) | 1.00 MTP / 0.50 lkp |
| `pp1024+tg256` | 12,392 tok/s | **402.4 tok/s** | 11,966 tok/s | **661.3 tok/s** (`mtp`) | 1.55 MTP a/r |
| `pp4096+tg256` | 14,189 tok/s | **381.3 tok/s** | 13,456 tok/s | **655.5 tok/s** (`mtp`) | 1.47 MTP a/r |
| `pp16384+tg256` | — | — | 14,085 tok/s | **1,453.0 tok/s** (`auto`) | 6.53 lkp a/r |
| `pp32768+tg256` | 13,264 tok/s | **364.6 tok/s** | 13,126 tok/s | **1,346.0 tok/s** (`auto`) | 6.53 lkp a/r |

- CUDA-graph step latency (`qwengine-profile`): **2,795–2,933 us** (`T=1`), **3,372–3,476 us** (`T=4 verify+MTP`, down from `5,231 us` baseline), **3,795–3,822 us** (`T=5 verify+MTP`).
- Cold startup time: **4.1–5.1 s** (from page cache / NVMe; supports both fused BF16 and per-expert FP8 block-128 MTP experts)
- VRAM usage: **20.55–21.41 GiB** at 4K–33K ctx, **~23.4 GiB** at 131K ctx (`k8v8`, `prefill-chunk 4096`, MTP on, VRAM-resident `embed_tokens`)

## Quick Install (RTX 5090, Linux x86_64)

No system CUDA toolkit or Python setup required — the installer pulls a private CUDA 13.4 toolkit via `uv`, builds `qwengine`, installs the P0 NVIDIA profile, and downloads & SHA-256-verifies `satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` (`46.1 GB`):

```bash
curl -fsSL https://raw.githubusercontent.com/satellitedown/qwengine/main/get.sh | bash
```

In the menu:
1. Choose **1** to install software, build `qwengine`, and download the model (set `QWENGINE_MODEL_DIR=/path/to/existing` beforehand to reuse an existing download).
2. Choose **5** to install the `qwengine` CLI (`~/.local/bin/qwengine`), then manage the server with:
   ```bash
   qwengine start    # starts systemd user unit on http://127.0.0.1:8004/v1 (256K ctx)
   qwengine status   # /health, /v1/models, GPU memory
   qwengine logs -f  # follow server logs
   qwengine stop     # stop and release VRAM
   qwengine update   # pull updates, rebuild, and check model revision
   ```

## Requirements

- NVIDIA Blackwell GPU (`sm_120a`, e.g. RTX 5090, >= 32 GB VRAM, driver >= 580)
- >= 32 GB system RAM (64 GB recommended so the 20.5 GB PLE table stays hot in the Linux page cache)
- Linux x86_64, `git`, `curl`, C++20 compiler (GCC <= 16 for CUDA 13.4)

## Manual Build (Developers)

```bash
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j
```

To build and run the unit & GPU kernel tests:

```bash
cmake --preset dev -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j
ctest --preset dev --output-on-failure
```

## Download Checkpoint

```bash
# NVFP4 checkpoint used by qwengine (KL divergence < 0.03 vs base)
hf download satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated --local-dir /path/to/qwen4-nvfp4
```

Companion imatrix GGUF quantizations (`Q4_K_M`, `Q6_K`, `Q8_0` + `mmproj`) for llama.cpp / Ollama / LM Studio are available at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF).

## Usage

### CLI (`qwengine`)

```bash
./build/apps/qwengine \
  --model-dir /path/to/qwen4-nvfp4 \
  --prompt "Explain how Gated DeltaNet differs from softmax attention." \
  --reasoning-effort low \
  --max-new 512 \
  --stats
```

Disable thinking with `--no-thinking` or `--reasoning-effort off`. Supported Qwen4 reasoning efforts: `xhigh`, `high` (default), `low`, `off`.

### OpenAI-Compatible Server (`qwengine-serve`)

```bash
./build/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --host 127.0.0.1 \
  --port 8002 \
  --ctx 131072
```

Exposes:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE, `reasoning_effort`, `enable_thinking`, `tools`, `timings_per_token`)

### Benchmark (`qwengine-bench`)

```bash
# Two-turn coding chat
./build/apps/qwengine-bench --model-dir /path/to/qwen4-nvfp4 --coding-chat -n 512 -r 3 --spec auto

# Prompt-processing + token-generation sweep
./build/apps/qwengine-bench --model-dir /path/to/qwen4-nvfp4 -p 1024,4096,32768 -n 256 -r 3 --spec auto
```

## Architecture Notes (`Qwen4-35B-A3B`)

- `hidden_size = 2048`, `hc_count = 4` gated-residual streams (`stream_hidden = 8192`, `gr_lowrank = 256`), `vocab_size = 248320`
- 40 decoder layers: 30 Gated DeltaNet layers (`16` QK heads, `32` V heads, `head_dim = 128`, `conv_kernel = 4`) interleaved 3:1 with 10 Qwen Sparse Attention (QSA) layers (`16` Q heads, `2` KV heads, `head_dim = 256`, `rotary_dim = 64`, 4-head block-4 indexer with top-512 blocks)
- MoE in every layer: 256 NVFP4 routed experts (`top_k = 8`, `inter = 512`, softmax renormalized) + BF16→FP8 shared expert (`inter = 512`) with sigmoid gate
- PLE n-gram injection at layer 1 (`16` heads = 8 bigram + 8 trigram × `128` FP8-E4M3, single `weight_scale`, dilated depthwise conv `[t-9, t-6, t-3, t]`)
- 1-layer QSA + MoE MTP head for speculative drafting

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
