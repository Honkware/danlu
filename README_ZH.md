<div align="center">

[English](https://github.com/Honkware/danlu/blob/main/README.md) | 中文

# danlu (丹炉)

<b>纯 Rust 编写的高性能本地大模型推理与服务引擎</b>

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](https://github.com/Honkware/danlu/blob/main/Cargo.toml)
[![Crates.io](https://img.shields.io/crates/v/danlu.svg)](https://crates.io/crates/danlu)
[![CI](https://img.shields.io/github/actions/workflow/status/Honkware/danlu/ci.yml?branch=main&label=CI)](https://github.com/Honkware/danlu/actions/workflows/ci.yml)

| <a href="#关于丹炉"><b>关于丹炉</b></a> | <a href="#快速开始"><b>快速开始</b></a> | <a href="#参与贡献"><b>参与贡献</b></a> |

</div>

---

## 关于丹炉

**danlu（丹炉）** 是一个基于纯 Rust 构建的单二进制本地大模型推理与服务引擎。它不依赖任何外部 GPU SDK（无需 `nvcc` 或 Xcode 工具链），在运行时直接生成并发射原生 CUDA PTX 与 Apple Silicon Metal MSL 内核，同时提供完整的 CPU 回退路径。

在权重格式与架构支持方面，丹炉原生支持 GGUF 稠密与 MoE 路由模型（`Q4_K`、`Q5_K`、`Q6_K`、`Q8_0`、`IQ4_XS`、`IQ4_NL`、`Q4_0`、`Q5_0`、`F16`、`BF16`、`F32`）、Hugging Face Safetensors（`BF16` 及按需 `FP8` / `NVFP4`）以及 Metal 平台 2-8 bpw EXL3 流式量化权重，覆盖 Qwen、GLM、Gemma、Llama、Mistral 以及 DeepSeek/Kimi 等架构，并支持 `BF16`、`Int8`、`K8V4` 与 `TQ5`/`TQ6` 压缩 KV Cache。

面向低延迟本地推理与编程代理场景，丹炉内置 DFlash2 与 MTP 无损投机采样、分块预填充与连续批处理、Radix 前缀复用、默认开启的模型原生 Jinja2 对话模板（可用 `--raw` 切换原始补全）、防复读循环守卫，以及兼容 OpenAI、Anthropic、Ollama 和 WebSocket 的服务接口（含 `/metrics`、`danlu top` 与 `danlu.toml` 配置）。

## 快速开始

可通过 [crates.io](https://crates.io/crates/danlu) 使用 Cargo（Rust `1.85+`）直接安装，从 [GitHub Releases](https://github.com/Honkware/danlu/releases) 下载预编译二进制，或从源码编译：

```bash
cargo install danlu
```

或从源码编译：

```bash
# 如在国内编译 Rust 依赖，可按需配置 rsproxy.cn 镜像（CARGO_REGISTRIES_CRATES_IO_PROTOCOL=sparse）
git clone https://github.com/Honkware/danlu
cd danlu
cargo build --release
```

检测本机硬件并拉取模型权重（支持 Hugging Face 量化或分支后缀、`HF_ENDPOINT=https://hf-mirror.com` 或 `--mirror cn` 国内镜像、`ms://org/repo` 魔搭 ModelScope 拉取、`HTTP_PROXY`/`HTTPS_PROXY` 代理，以及 `--with-mtp` 自动拉取 MTP 伴随权重）：

```bash
danlu doctor
danlu pull RadixArk/Qwen4-35B-A3B-NVFP4
danlu pull --mirror cn unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M
danlu pull ms://Qwen/Qwen3-4B-GGUF:Q4_K_M
danlu pull turboderp/Qwen3.8-27B-exl3:4bpw
danlu pull z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M
danlu pull unsloth/gemma-4-26B-A4B-it-GGUF:Q8_0
danlu pull unsloth/GLM-4.7-Flash-GGUF:Q6_K
```

如果本地已有 GGUF、Safetensors 或 EXL3 模型文件（包括 Ollama、LM Studio 或 Hugging Face 缓存），可以直接扫描、记住并用短名称或别名运行：

```bash
danlu ls                         # 自动发现 Ollama、LM Studio、HF 缓存与已记住的模型
danlu models scan                # 扫描 ~/Models、~/Downloads、~/Documents 中的本地权重
danlu models add ~/Models        # 记住模型目录（或为单个权重指定别名：--as mymodel）
```

单次推理、常用采样与上下文参数调优、DFlash2 投机加速、原始续写（`--raw`）与交互式对话：

```bash
danlu run RadixArk/Qwen4-35B-A3B-NVFP4 --prompt "用 Rust 实现一个线程安全的 LRU 缓存。" -n 512
danlu run unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M -p "实现一个无锁工作窃取队列。" -n 512 --temp 0.6 --min-p 0.05 -c 32768 --kv-cache k8v4
danlu run turboderp/Qwen3.8-27B-exl3:4bpw --draft z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M --prompt "Write a Rust function to merge two sorted slices."
danlu run unsloth/GLM-4.7-Flash-GGUF:Q6_K --thinking-budget 1024 --prompt "解释 Radix 前缀缓存的设计要点。"
danlu run unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --raw --prompt "fn binary_search(nums: &[i32], target: i32) -> Option<usize> {"

danlu chat
danlu chat unsloth/gemma-4-26B-A4B-it-GGUF:Q8_0
```

运行 `danlu run --help` 或 `danlu serve --help` 查看完整采样、上下文与服务参数。启动服务或管理本地缓存：

```bash
danlu serve unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_M --host 127.0.0.1 --port 8080
danlu bench turboderp/Qwen3.8-27B-exl3:4bpw --draft z-lab/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M --ceiling
danlu cache list
```

### 一键接入常用客户端

启动 `danlu serve` 后，服务默认在 `http://127.0.0.1:8080` 暴露兼容 OpenAI 与 Anthropic 的接口（`/v1/models` 会自动返回上下文窗口长度，且内置 `<think>` 到 `reasoning_content` 的流式拆分、`stream_options.include_usage`、流式 `tool_calls` 与 `tool_choice`）：

- **OpenCode（`opencode.json`）**：直接配置 `@ai-sdk/openai-compatible` 指向本地地址即可使用工具调用与推理内容：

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

- **Cherry Studio / LobeChat**：模型供应商选择 **OpenAI**，API 地址填写 `http://127.0.0.1:8080/v1`，API Key 可留空或填写任意占位符（如配置了 `--api-key` 则填入对应密钥），点击拉取模型即可直接对话并展示思考过程。
- **Claude Code / Cline**：`ANTHROPIC_BASE_URL=http://127.0.0.1:8080`（或 OpenAI Base URL `http://127.0.0.1:8080/v1`），无需改动工作流即可调用工具与结构化 JSON 输出。

## 参与贡献

欢迎提交 Issue 与 Pull Request。在提交 PR 前请先运行完整测试与内核校验：

```bash
cargo test --workspace
cargo test -p danlu-quant --test ptx_oracle
cargo test -p danlu-quant --test msl_oracle
danlu kernel-check
danlu kernel-check --only msl,metal
```

本项目基于 [Apache-2.0 许可证](https://github.com/Honkware/danlu/blob/main/Cargo.toml) 开源。
