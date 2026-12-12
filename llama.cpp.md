# llama.cpp

The reference LLM runtime, and the tool to measure on. ollama and LocalAI wrap this code.

| | |
|---|---|
| **Role in the stack** | LLM runtime on top of ggml |
| **Use it for** | Comparing models, tuning flags, benchmarking, and serving an OpenAI-compatible API directly |
| **Fork and branch** | [`maximosipov/llama.cpp`, `macbook-pro-2019-radeon-5500m-4gb`](https://github.com/maximosipov/llama.cpp/tree/macbook-pro-2019-radeon-5500m-4gb) |
| **Upstream** | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) |
| **Source changes** | 10 commits: the [ggml fixes](ggml.md#changes-on-this-branch) plus diagnostic switches |
| **Used by** | [ollama](ollama.md) and [LocalAI](localai.md), which cherry-pick these commits onto their own pinned versions |
| **Runbook on the branch** | [RUNBOOK-macbook-pro-2019-radeon-5500m-4gb.md](https://github.com/maximosipov/llama.cpp/blob/macbook-pro-2019-radeon-5500m-4gb/RUNBOOK-macbook-pro-2019-radeon-5500m-4gb.md) |

Complete the [shared setup](README.md#shared-setup) first. Terms are defined in the [glossary](glossary.md).

## Overview

A toolbox rather than a single binary. What ships in `tools/`:

- **`llama-cli`** — one-shot or interactive generation, full control of sampling, and [GBNF](https://github.com/ggml-org/llama.cpp/blob/master/grammars/README.md) grammar-constrained output.
- **`llama-server`** — an [OpenAI-compatible](glossary.md#g-openai-api) HTTP server (`/v1/chat/completions`, `/completion`, `/embedding`, `/tokenize`) with a built-in web UI, parallel request slots, context shifting, speculative decoding, tool calling and multimodal support.
- **`llama-bench`** — the [pp512 and tg128](glossary.md#g-pp512) microbenchmark used throughout this repository. `llama-batched-bench` sweeps batch sizes.
- **`llama-quantize`** and **`llama-imatrix`** — convert an f16 GGUF to [Q4_K_M](glossary.md#g-quant) and similar, optionally guided by an importance matrix.
- **`llama-perplexity`** — [perplexity](glossary.md#g-ppl), KL divergence against a reference, and multiple-choice evaluation.
- **`llama-mtmd-cli`** — multimodal inference: an LLM plus an [`mmproj`](glossary.md#g-vlm) vision or audio encoder.
- **Smaller tools** — `llama-tokenize`, `llama-gguf-split`, `llama-export-lora`, `llama-tts`, and `llama-rpc-server`.

Measure here first: `llama-bench` is the only reliable way to compare models on this machine, and the flags that make a 4 GB card work — [layer offload](glossary.md#g-ngl), [KV cache quantization](glossary.md#g-kv-quant), [flash attention](glossary.md#g-flash-attn) — all live here.

## Changes on this branch

The [same nine Vulkan changes as ggml](ggml.md#changes-on-this-branch), since llama.cpp vendors a synced copy, plus one commit adding diagnostic environment switches.

The [ollama](ollama.md#build) and [LocalAI](localai.md#build) builds apply exactly this list to their own pinned commits, from patch copies their branches ship:

```
70eba8d88  matmul subgroup correctness (RDNA1 and older Intel GPUs)
4e95db0af  NaN from SSM_SCAN and GATED_DELTA_NET
eed919072  diagnostic environment switches
b89dfc7d9  disable subgroup clustered operations (the q8_1 activation quantizer)
06cacfa2b  emulated integer dot for matmul: +68% prefill
6cb05e920  GGML_VK_FA_NO_SUBGROUPS diagnostic switch
46dd694fb  run flash attention on the GPU
8f9c65cec  guard the broken q8_0 mul_mat_vecq path
ee68acdb2  trust MoltenVK subgroups from 1.4.2 onwards
35955f2b3  keep q8_0 off the flash-attention MMQ path
```

The SHAs are from the rebased branch, which sits directly on `2fff9e6ba`, LocalAI's current pin. The same ten also apply cleanly to ollama's pin `b13085` ([ollama.md](ollama.md#build)).

**Rebased onto upstream again on 12 December 2026**, about 1,100 commits on. Four commits needed hand ports:

- `SSM_SCAN` was reorganised into `BLOCK_SIZE`-wide workgroups of several subgroups. The fix keeps its idea: in the shared-memory variant, derive the subgroup and lane from `gl_LocalInvocationID.x`.
- `GATED_DELTA_NET` gained packed rows and replay. The fix's invocation-ID macro sits beside the new `row_index()`.
- Upstream split the integer-dot flag into `integer_dot_signed` and `integer_dot_mixed`, and MMQ, `quantize_y` and flash-attention MMQ now key on the signed one. The emulated-integer-dot commit and the `GGML_VK_FORCE_INTEGER_DOT` switch set both `integer_dot_product` and `integer_dot_signed`.
- The q8_0 flash-attention guard and the 1.4.2 subgroup gate needed only context merges.

Re-verified on the rebased branch:

| Check | Result |
|---|---|
| `test-backend-ops -b Vulkan0` | `MUL_MAT` 2916/2916, `MUL_MAT_ID` 1468/1468, `FLASH_ATTN_EXT` 6099/6099, `SSM_SCAN` 42/42, `GATED_DELTA_NET` 98/98 |
| `llama-bench`, pp512 / tg128, cool, integer dot on (the branch default) | Gemma-4-E2B 459–462 / 51.5–52.1; Qwen3-4B-2507 66–68 / 37.6 |
| The same, `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` | Gemma-4-E2B **1451–1457** / 51.8–52.7; Qwen3-4B-2507 **246–285** / 26–38, decode varying with heat |
| `test-backend-ops` with integer dot off | `MUL_MAT`, `MUL_MAT_ID` and `FLASH_ATTN_EXT` all pass |
| One-shot answer | Gemma-4-E2B: `54` for 20+34 |

**The emulated integer dot is now a loss: turn it off.** `06cacfa2b` was worth +68% prefill on the July base. Upstream has since sped up the float matmul path so much that the emulation is 3.2× slower for Gemma-4-E2B at 512 tokens and 1.5× slower at 11K (`pp11264` 267–271 tok/s off, 182 on). For Qwen3-4B it is about 4× slower. Decode does not change. Set `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` (the [shared setup](README.md#shared-setup) now does), and drop `06cacfa2b` at the next branch update. Its q8_0 guards (`8f9c65cec`, `35955f2b3`) only matter while the emulation is on. Older numbers elsewhere in this repository were measured with it on, or before it existed.

The rebased branch is **not yet on GitHub**: llama.cpp's `AGENTS.md` asks agents to confirm every push. It is kept as a patch series in [`patches/llama.cpp/`](patches/README.md) (`git am` onto `2fff9e6ba`), and the `llama.cpp` submodule stays on the published 4 November rebase below until it is pushed.

The 4 November 2026 rebase picked up llama.cpp's native [decision model](decision-models.md) support. One commit, the diagnostic switches, needed a hand merge in `ggml-vulkan.cpp`. It was verified the same way:

| Check | Result |
|---|---|
| `test-backend-ops -b Vulkan0` | `MUL_MAT` 2426/2426, `MUL_MAT_ID` 1109/1109, `FLASH_ATTN_EXT` 5368/5368, `SSM_SCAN` 12/12, `GATED_DELTA_NET` 43/43 |
| `llama-bench`, pp512 / tg128 | Qwen3-4B-2507 60.0 / 40.1, Qwen3.5-4B 60.7 / 33.4, Granite-4.0-H-Micro 87.4 / 41.7, LFM2.5-2.6B 122.5 / 57.2: all within noise of [models.md](models.md#speed-and-fit). Gemma-4-E2B 455.2 / 51.9: prefill is 3× the documented 148.8, an upstream gain not yet reflected in models.md |
| Chat answer, three architectures | Correct and coherent on Qwen3-4B-2507, Qwen3.5-4B and Gemma-4-E2B |

The branch before that rebase is kept as the tag `radeon-pre-rebase-2026-11-04`.

## Build

The fork is a submodule of this repository, already on the right branch:

```bash
git submodule update --init llama.cpp     # about 540 MB
cd llama.cpp
```

To build it on its own instead:

```bash
git clone --branch macbook-pro-2019-radeon-5500m-4gb https://github.com/maximosipov/llama.cpp.git
cd llama.cpp
```

Then, in either case:

```bash
P="$(brew --prefix)"
cmake -B build -DGGML_VULKAN=1 -DGGML_METAL=OFF -DLLAMA_CURL=1 \
  -DVulkan_INCLUDE_DIR="$P/opt/vulkan-headers/include" \
  -DVulkan_LIBRARY="$P/opt/vulkan-loader/lib/libvulkan.dylib" \
  -DVulkan_GLSLC_EXECUTABLE="$P/opt/shaderc/bin/glslc" \
  -DVulkan_GLSLANG_VALIDATOR_EXECUTABLE="$P/opt/glslang/bin/glslangValidator" \
  -DOpenMP_ROOT="$P/opt/libomp" \
  -DCMAKE_CXX_FLAGS="-I$P/opt/spirv-headers/include" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j"$(sysctl -n hw.ncpu)"
```

`-DGGML_METAL=OFF` is required, not optional ([known issue](README.md#ki-metal)).

## Run

Use `--flash-attn on` everywhere: it runs on the GPU on this branch ([known issue](README.md#ki-flash-attention)). `-st` makes `llama-cli` answer once and exit; without it, current builds open a chat UI.

```bash
# One-shot generation
./build/bin/llama-cli -m models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  -ngl 99 --flash-attn on --ctx-size 4096 -st --temp 0 \
  -p "How much is 20+34? Answer with just the number."

# OpenAI-compatible server
./build/bin/llama-server -m models/Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 --flash-attn on --ctx-size 8192 --host 127.0.0.1 --port 8080

# Long context on 4 GB: a quantized KV cache needs flash attention, and costs about 4%
./build/bin/llama-server -m models/Qwen3.5-4B-Q4_K_M.gguf \
  -ngl 99 --flash-attn on -ctk q4_0 -ctv q4_0 --ctx-size 32768

# Vision: an LLM plus its projector
./build/bin/llama-mtmd-cli -m models/Qwen3VL-4B-Thinking-Q4_K_M.gguf \
  --mmproj models/mmproj-Qwen3VL-4B-Thinking-Q8_0.gguf \
  -ngl 99 --flash-attn on --ctx-size 2048 --image photo.png -p "What does the sign say?"
```

Which model to load, and how much context each one can hold: [models.md](models.md).

## Verify

The startup banner must show `Vulkan0` as the Radeon with `warp size: 32` ([shared setup](README.md#shared-setup)). Confirm the weights are in a Vulkan buffer with no CPU buffer for offloaded layers:

```bash
./build/bin/llama-server -m model.gguf -ngl 99 -fa on --ctx-size 8192 2>&1 | grep -E "buffer size|KV"
```

Independently, read VRAM use from IOKit while generating — a 4B Q4_K_M model shows about 3.4 GiB:

```bash
ioreg -r -d 1 -w 0 -c IOAccelerator | grep -o '"inUseVidMemoryBytes"=[0-9]*'
```

## Performance

### Reproducing the measurements

```bash
# Throughput and prompt processing: one configuration per process
./build/bin/llama-bench -m model.gguf -ngl 99 -fa 1 -p 512 -n 128 -r 3

# GPU against CPU
./build/bin/llama-bench -m model.gguf -ngl 99 -fa 1 -n 128 -r 3
./build/bin/llama-bench -m model.gguf -ngl 0  -fa 1 -n 128 -r 3

# Context ceiling: raise --ctx-size until the load log shows a CPU buffer appearing
./build/bin/llama-server -m model.gguf -ngl 99 -fa on --ctx-size 40960 2>&1 | grep -E "KV|buffer size"
```

Branch tip, Qwen3-4B-Instruct-2507 Q4_K_M, `-ngl 99 -fa 1 -r 3`, CPU unthrottled: **pp512 59.65 ± 0.51, tg128 40.44 ± 0.11**.

Read [benchmarking.md](benchmarking.md) before trusting any number these commands print: the same binary, model and flags produced 10.5, 24.9 and 33.9 tok/s across three sessions.

### KV cache precision

Measured on Qwen3.5-4B. This is the setting that decides your [context length](glossary.md#g-ctx):

| [KV precision](glossary.md#g-kv-quant) | Bytes per token | Max context with no [CPU spill](glossary.md#g-spill) | Correct on this stack? |
|---|---|---|---|
| f16 | 32.0 KiB | ~41K | Yes |
| q8_0 | 17.0 KiB | ~82K | Yes on this branch; wrong on builds without the [q8_0 flash-attention guard](README.md#ki-q8-0) |
| q4_0 | 9.0 KiB | **128K** | Yes |

A quantized KV cache requires flash attention and costs about 4%: `-ctk q4_0 -ctv q4_0` measures 36.7 tg128 against 38.1 for f16. Prefer q4_0.

### Flash attention

`-fa on` wins for generation and loses for long-context prefill: pp8192 measures 24.3 with a q4_0 cache against 31.5 with f16 and flash attention off. Turn it on for generation-heavy work and wherever a quantized KV cache is needed.

Per-model speed, VRAM and context ceilings are in [models.md](models.md).

## Troubleshooting

**Output is gibberish.** If `warp size` reads 64, upgrade MoltenVK ([known issue](README.md#ki-subgroup-size)). For hybrid models (Mamba-2, Gated DeltaNet), confirm you are on this branch. Then run [`test-backend-ops`](ggml.md#run).

**Generation is far slower than expected.** Check Metal was not compiled in (`otool -L build/bin/llama-cli | grep -i metal` prints nothing), that `-ngl 99` was accepted, and that no CPU buffer appears in the load log.

**`vk::DeviceLostError` part-way through a run.** Unrecoverable in-process; restart the runtime. It follows hours of continuous GPU work, and a benchmark warm-up pass can trigger it on Qwen3.5-4B.

**Orphaned benchmark processes.** One can survive a `pkill` of its parent script and hold the machine at `CPU_Speed_Limit=36` while the next run waits to cool.

## Reference

Key flags on this hardware:

| Flag | Use |
|---|---|
| `-ngl 99` | Put every layer on the GPU. `0` is CPU-only. |
| `--flash-attn on` | Flash attention. Required for a quantized KV cache. |
| `-ctk q4_0 -ctv q4_0` | Quantize the KV cache: about 4% slower, and 3.5× more context |
| `--ctx-size N` | Context window. Size it from [models.md](models.md). |
| `-st`, `--temp 0` | Single-turn output, deterministic sampling |

Diagnostic environment switches added by this branch, all opt-in:

| Variable | Effect |
|---|---|
| `GGML_VK_FORCE_ARCH` | Override ggml's AMD architecture detection, which falls through to `OTHER` on macOS |
| `GGML_VK_FORCE_INTEGER_DOT` | Force the integer-dot matmul path on |
| `GGML_VK_RM_KQ`, `GGML_VK_RM_STDQ` | Select matmul shader variants |
| `GGML_VK_FA_NO_SUBGROUPS` | Force the subgroup-free flash-attention path |

The ggml-level variables listed in [ggml.md](ggml.md#reference) work here too.
