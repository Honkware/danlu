<div align="center">

# Athanor

<b>Fast local LLM inference and serving in Rust</b>

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](Cargo.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/Honkware/Athanor/ci.yml?branch=main&label=CI)](https://github.com/Honkware/Athanor/actions/workflows/ci.yml)

| <a href="#about"><b>About</b></a> | <a href="#getting-started"><b>Getting Started</b></a> | <a href="#contributing"><b>Contributing</b></a> |

</div>

---

## About

Athanor is a fast, single-binary Rust engine for local LLM inference and serving, with runtime-emitted CUDA PTX and Apple Silicon Metal MSL kernels plus a CPU fallback.

Athanor is built for speed with:

- Runtime CUDA PTX code generation targeting NVIDIA Ampere through Blackwell (`sm_80`, `sm_89`, `sm_90a`, `sm_120a`) with full CUDA Graph capture, Tensor Core MMA quantized GEMM/MoE kernels, and Programmatic Dependent Launch (`PDL`), with no `nvcc` build dependency
- Zero-dependency pure Rust + raw MSL runtime for Apple Silicon via dynamic `libobjc` and `Metal.framework` loading (no Xcode build dependency), featuring `simdgroup_matrix` prefill MMA and native fused gated FFN
- GGUF (`Q4_0`, `Q4_K`, `Q5_0`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `F16`, `BF16`, `F32`, including native Metal `Q4_K`/`IQ4_XS` MMA and fused gated FFN), Hugging Face Safetensors (`BF16`, on-the-fly `FP8` and `NVFP4`), EXL3 2-8 bpw trellis GEMV/GEMM/MoE on Metal, plus `BF16`, `Int8`, `K8V4`, and TurboQuant `TQ5`/`TQ6` KV caches
- Speculative decoding (lossless `SuffixDrafter` + built-in MTP/EAGLE-3, standalone `--draft`, and DFlash2 heads), paged radix prefix caching, continuous batching with chunked prefill, and exact vocabulary screening for greedy decode

Athanor is simple to run and deploy with:

- Single Rust binary with no Python runtime, dynamically loading `libcuda.so.1` on NVIDIA GPUs, `libobjc`/`Metal.framework` on Apple Silicon (`--backend auto|metal|cuda|cpu`), or running on CPUs (`AVX2`+`FMA` / scalar)
- Support for dense Transformers, Mixture-of-Experts, hybrid attention / Gated DeltaNet (`qwen35`), and `Qwen4MetalEngine` (`RadixArk/Qwen4-35B-A3B-NVFP4`), with direct Hugging Face resolution (`org/repo`, `:Q4_K_M`, or URLs) into the shared hub cache
- Native Jinja chat templates, interactive `athanor chat`, and built-in anti-looping (DRY-C, thinking-block loop breaking, and cycle stopping)
- OpenAI, Anthropic, WebSocket, and Prometheus (`/metrics`) serving with continuous batching, chunked prefill, constrained JSON Schema output, multi-format tool-call streaming (`tool_choice`), opt-in API key auth and CORS, and live model switching

## Getting Started

Clone and build from source with Rust (1.85+):

```bash
git clone https://github.com/Honkware/Athanor
cd Athanor
cargo build --release
```

Run single-shot generation, interactive chat, backend selection, or constrained JSON output from a local path or Hugging Face repo:

```bash
./target/release/athanor run Qwen/Qwen3-4B --prompt "Hello" --max-tokens 128
./target/release/athanor run Qwen/Qwen3-4B --backend metal --kv-cache tq5 --prompt "Hello"

./target/release/athanor chat Qwen/Qwen3-4B --draft Qwen/Qwen3-0.6B

./target/release/athanor run /path/to/model \
  --prompt "Return status ok as JSON." \
  --schema '{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"],"additionalProperties":false}'
```

Start the OpenAI/Anthropic-compatible API server (`127.0.0.1:8080` by default) with continuous batching and chunked prefill:

```bash
./target/release/athanor serve Qwen/Qwen3-4B --host 127.0.0.1 --port 8080
```

You can also pull or manage cached checkpoints (`athanor pull <owner>/<repo>:Q4_K_M`, `athanor cache list`, `athanor cache rm`), inspect VRAM/unified-memory layout (`athanor tune /path/to/model`), probe local CPU/CUDA/Metal hardware (`athanor doctor`), or run local speed and parity checks (`athanor bench`, `athanor parity`).

## Contributing

Contributions and pull requests are welcome. Run the workspace tests and kernel checks before opening a PR:

```bash
cargo test --workspace
cargo test -p athanor-quant --test ptx_oracle
cargo test -p athanor-quant --test msl_oracle
./target/release/athanor kernel-check
./target/release/athanor kernel-check --only msl,metal
```

Licensed under the [Apache-2.0 License](Cargo.toml).
