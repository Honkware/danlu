<div align="center">

English | [中文](https://github.com/Honkware/danlu/blob/main/README_ZH.md)

# danlu

<b>danlu: fast local LLM inference and serving in pure Rust</b>

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/Honkware/danlu/blob/main/Cargo.toml)
[![Crates.io](https://img.shields.io/crates/v/danlu.svg)](https://crates.io/crates/danlu)
[![CI](https://img.shields.io/github/actions/workflow/status/Honkware/danlu/ci.yml?branch=main&label=CI)](https://github.com/Honkware/danlu/actions/workflows/ci.yml)

| <a href="#about"><b>About</b></a> | <a href="#getting-started"><b>Getting Started</b></a> | <a href="#contributing"><b>Contributing</b></a> |

</div>

---

## About

`danlu` is a single-binary pure Rust engine for local LLM inference and serving. It generates native CUDA PTX and Apple Silicon Metal MSL kernels directly at runtime with no external GPU SDKs (`nvcc` or Xcode) required, alongside a full CPU fallback.

It supports quantized GGUF dense and routed MoE models (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`, `Q4_0`, `Q5_0`, `F16`, `BF16`, `F32`), Hugging Face Safetensors (`BF16`, on-the-fly `FP8`, and `NVFP4`), and streaming 2-8 bpw EXL3 checkpoints across Qwen, GLM, Gemma, Llama, Mistral, and DeepSeek/Kimi architectures, paired with compressed KV caches (`BF16`, `Int8`, `K8V4`, `TQ5`/`TQ6`).

For low-latency local workflows and coding agents, `danlu` ships lossless DFlash2 and MTP speculative decoding, paged radix prefix caching, continuous batching, native Jinja2 chat templating with `--raw` opt-out, built-in repetition guards, and an OpenAI, Anthropic, Ollama, and WebSocket compatible server with Prometheus `/metrics` and `danlu top`.

## Getting Started

Install from [crates.io](https://crates.io/crates/danlu) with Cargo (Rust `1.85+`), download prebuilt release binaries from [GitHub Releases](https://github.com/Honkware/danlu/releases), or build from source:

```bash
cargo install danlu
```

Or build from source:

```bash
git clone https://github.com/Honkware/danlu
cd danlu
cargo build --release
```

Pull checkpoints from Hugging Face (with branch or quant selectors, `--mirror cn` or `HF_ENDPOINT` support, `ms://org/repo` ModelScope URIs, and optional MTP sidecars via `--with-mtp`) and probe local hardware:

```bash
danlu doctor
danlu ls
danlu models scan
danlu models add ~/Models
danlu pull RadixArk/Qwen4-35B-A3B-NVFP4
danlu pull turboderp/Qwen3.8-27B-exl3:4bpw
danlu pull z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M
```

Already have GGUF, Safetensors, or EXL3 weights on disk (or in Ollama / LM Studio / Hugging Face cache)? `danlu ls` auto-discovers existing caches, `danlu models add <path> --as <alias>` remembers checkpoints or folders with an optional short alias, and `danlu chat` (with no model argument) opens a local model picker.

Run single-shot generation, tune sampling or context flags, disable formatting with `--raw`, or chat interactively:

```bash
danlu run RadixArk/Qwen4-35B-A3B-NVFP4 --prompt "Explain radix KV caching." -n 256
danlu run unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M -p "Design a work-stealing deque." -n 512 --temp 0.6 --min-p 0.05 -c 32768 --kv-cache k8v4
danlu run turboderp/Qwen3.8-27B-exl3:4bpw --draft z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M --prompt "Write a Rust merge helper."
danlu run unsloth/GLM-4.7-Flash-GGUF:Q6_K --raw --prompt "def fib(n):"

danlu chat
danlu chat unsloth/gemma-4-26B-A4B-it-GGUF:Q8_0
```

Run `danlu run --help` or `danlu serve --help` for the full set of sampling, context, and server options. Start the server (`127.0.0.1:8080` by default) or run benchmarks and cache inspection:

```bash
danlu serve unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --host 127.0.0.1 --port 8080
danlu bench turboderp/Qwen3.8-27B-exl3:4bpw --draft z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M --ceiling
danlu cache list
```

Use `danlu serve` out of the box with **OpenCode** (`@ai-sdk/openai-compatible` with `stream_options.include_usage`, streaming `tool_calls`, `tool_choice`, and `reasoning_content`), **Claude Code / Cline**, **Cherry Studio**, and **LobeChat** (`http://127.0.0.1:8080/v1` or `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "danlu": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": { "unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M": {} }
    }
  }
}
```

## Contributing

Contributions are welcome. Run the workspace tests and kernel checks before opening a PR:

```bash
cargo test --workspace
cargo test -p danlu-quant --test ptx_oracle
cargo test -p danlu-quant --test msl_oracle
danlu kernel-check
danlu kernel-check --only msl,metal
```

Licensed under the [Apache-2.0 License](https://github.com/Honkware/danlu/blob/main/Cargo.toml).
