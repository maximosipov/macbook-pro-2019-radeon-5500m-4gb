# LocalAI

One OpenAI-compatible endpoint for text and images, packaged as a menu-bar app. One source patch plus the app, but most of the work is composing the Vulkan build by hand.

| | |
|---|---|
| **Role in the stack** | OpenAI-compatible server that supervises backend processes |
| **Use it for** | Pointing a coding agent or any OpenAI SDK at this machine |
| **Fork and branch** | [`maximosipov/LocalAI`, `macbook-pro-2019-radeon-5500m-4gb`](https://github.com/maximosipov/LocalAI/tree/macbook-pro-2019-radeon-5500m-4gb) |
| **Upstream** | [mudler/LocalAI](https://github.com/mudler/LocalAI) |
| **Source changes** | 3 commits: VRAM detection, the menu-bar app with its packaging script, and an Intel-Mac link fix for the image backend. Plus build composition and wrapper scripts. |
| **Pinned llama.cpp** | `2fff9e6ba`, upstream LocalAI's own pin (see `backend/cpp/llama-cpp/Makefile`). It was `4c4ca5b18` on v4.12, and `785322d17` before 2026-11-10, which prefilled three times slower ([Performance](#performance)) |
| **Verified with** | LocalAI fork branch `radeon-rebased-2026-12-11` (upstream master `d867d0361`, v5.2.0 plus 452 commits), gRPC 1.86.0, protobuf 36.2, abseil 20260817.0, Go 1.27.5, Node 24.11, CMake 4.5.1, MoltenVK 1.4.2, macOS 26.7.3, on 12 December 2026: chat, decisions, images and OpenCode end to end, through both the dev build and the packaged app's binaries ([v5 update](#update-to-v5)). Earlier measurements in [Performance](#performance) date from LocalAI `ecdb321` on macOS 14.8.2 |
| **Decision models** | Kev-4B over `/v1/systemone` on the Radeon; see [Decision models](#decision-models) |
| **Runbook on the branch** | [RUNBOOK-macbook-pro-2019-radeon-5500m-4gb.md](https://github.com/maximosipov/LocalAI/blob/macbook-pro-2019-radeon-5500m-4gb/RUNBOOK-macbook-pro-2019-radeon-5500m-4gb.md) |

Complete the [shared setup](README.md#shared-setup) first. Terms are defined in the [glossary](glossary.md).

## Overview

Many inference backends behind one OpenAI-compatible endpoint:

- **An API well beyond chat** — chat and text completions, embeddings, image generation, audio transcription and text-to-speech, a realtime speech API, vision, reranking and object detection. From v4.11, typed [decisions](decision-models.md) too, and on the `llama-cpp` backend from v4.12.
- **Backends as separate processes** — llama.cpp, vLLM, transformers, diffusers, whisper, piper and others, each a [gRPC server](glossary.md#g-grpc) that LocalAI starts and supervises. That indirection is the whole story of this build.
- **Galleries** — a model gallery and a backend gallery that installs backends as [OCI images](glossary.md#g-oci), with a web UI over both.
- **Agent-side features** — constrained grammars, tool calling, MCP support and built-in agents.

Only the llama.cpp and stable-diffusion backends are worth building here; the rest target Python and CUDA and find no accelerator. It is the only tool here that gives a drop-in OpenAI endpoint plus model management without being a desktop chat app.

## Changes on this branch

**One patch: VRAM detection.** `GetGPUMemoryUsage` tries `nvidia-smi`, `rocm-smi`, `clinfo` and an Apple probe that filters on a vendor string containing `apple`. On an Intel Mac with a discrete AMD card every path misses, so LocalAI logs `GPU vendor=""` and `Total available VRAM 0` and sizes its defaults as if the machine had no GPU. The patch adds a `system_profiler` fallback that reads `spdisplays_vram`, so the Radeon reports its 4 GB. Proposed upstream; see [Upstream submissions](#upstream-submissions).

The rest is not source but composition. LocalAI's macOS build targets Apple Silicon and Metal, so a Vulkan build is assembled from two pieces:

1. The llama backend is a separate gRPC server process built from a pinned llama.cpp; substitute one built from that pin with the [ten Vulkan fix commits](llama.cpp.md#changes-on-this-branch) cherry-picked on.
2. The backend is a child process, so a wrapper script must carry the MoltenVK environment into it.

**One build fix: the image backend on Intel Macs.** From v5, `libgosd.so` failed to link on x86_64 because ggml-rpc enables Apple's RDMA transport whenever it finds `librdma`, which the macOS 26 SDK ships for arm64 only. The branch's Makefile turns RDMA off on Darwin x86_64.

Two Makefile traps silently produce a Metal build instead; both are covered in [Build](#build). The branch also adds the menu-bar app and its packaging script, in `contrib/macos-radeon-app/` (see [Package the app](#package-the-app)).

## Build

```bash
brew install go node cmake grpc protobuf abseil zlib jpeg-turbo

git clone https://github.com/maximosipov/LocalAI.git && cd LocalAI
make build                          # Go server + React UI -> ./local-ai
```

The server built this way must be started with `--addons-enabled=false`. Otherwise it exits at startup with `addon runtime unavailable or invalid protocol`: the add-ons (v4.12 and v5) need a runtime that `make build` doesn't appear to produce. Nothing here uses add-ons.

> If you cloned this repository recursively, the LocalAI fork is already at `LocalAI/` on the right branch: `cd LocalAI && make build`, and skip the clone. The `llama.cpp/` submodule does **not** replace the backend checkout below.

### The llama.cpp backend

The backend's llama.cpp source must be LocalAI's pinned commit with the ten fix commits cherry-picked on, not the fork's branch tip: `grpc-server.cpp` is written against that exact commit, and master drifts within days.

```bash
PIN="$(sed -n 's/^LLAMA_VERSION?=//p' backend/cpp/llama-cpp/Makefile)"
git clone https://github.com/maximosipov/llama.cpp.git backend/cpp/llama-cpp/llama.cpp
cd backend/cpp/llama-cpp/llama.cpp
# Fetch the pin by SHA: it is a plain master commit, not a tag, and not necessarily an
# ancestor of the fork's branch, so a fork-only clone will not have it.
git fetch https://github.com/ggml-org/llama.cpp.git "$PIN"
git checkout -b build "$PIN"
git cherry-pick 70eba8d88 4e95db0af eed919072 b89dfc7d9 06cacfa2b \
                6cb05e920 46dd694fb 8f9c65cec ee68acdb2 35955f2b3   # = the fork's 3db5ddbbf, minus docs
git submodule update --init --recursive --depth 1
cd ../../../..

# Graft LocalAI's grpc-server into llama.cpp/tools/. Run once: it is not idempotent.
# The touch stops `make grpc-server` from running prepare.sh a second time.
( cd backend/cpp/llama-cpp && mkdir -p llama.cpp/tools/grpc-server && bash prepare.sh \
  && touch llama.cpp/tools/grpc-server )
```

`CMAKE_ARGS` must be passed through the environment, not the make command line: the Makefile does `CMAKE_ARGS?=` then `CMAKE_ARGS+=…`, and a command-line variable overrides those appends and drops `-DGGML_VULKAN=1`.

```bash
P="$(brew --prefix)"
export BUILD_TYPE=vulkan
export CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_OPENMP=OFF \
  -DVulkan_INCLUDE_DIR=$P/opt/vulkan-headers/include \
  -DVulkan_LIBRARY=$P/opt/vulkan-loader/lib/libvulkan.dylib \
  -DVulkan_GLSLC_EXECUTABLE=$P/opt/shaderc/bin/glslc \
  -DVulkan_GLSLANG_VALIDATOR_EXECUTABLE=$P/opt/glslang/bin/glslangValidator \
  -DOpenMP_ROOT=$P/opt/libomp \
  -DCMAKE_CXX_FLAGS=-I$P/opt/spirv-headers/include \
  -DCMAKE_BUILD_TYPE=Release"
make -C backend/cpp/llama-cpp grpc-server
```

`-DGGML_METAL=OFF` is required because `BUILD_TYPE=vulkan` and the Darwin branch are arms of one if/else chain: choosing vulkan on macOS skips the Darwin arm that would have set `GGML_METAL=OFF`.

`-DGGML_OPENMP=OFF` was needed with Apple clang 21 (the Command Line Tools, without Xcode) and Homebrew's `libomp` 16.0.6. That clang emits `__kmpc_dispatch_deinit`, which libomp 16 does not export, and the link fails with an undefined symbol from `libggml-base.a`. Homebrew's `libomp` 23.1.7 exports it, so the flag is now optional; it is kept because ggml's own thread pool loses nothing measurable when the model runs on the GPU.

If `prepare.sh` runs twice, `patch` takes LocalAI's patches (about fifty on v5, none of which touch the Vulkan backend) as already applied and reverses them, and the build fails. `make grpc-server` re-runs `prepare.sh` whenever `llama.cpp/` is newer than `llama.cpp/tools/grpc-server/`, which is what the `touch` above prevents. To recover, run `patch -d llama.cpp -p1 --forward < patches/0001-add-server-task-type-score.patch` in `backend/cpp/llama-cpp`, then copy `server-context.cpp` and `server-task.h` from `llama.cpp/tools/server/` to `llama.cpp/tools/grpc-server/` again.

Check the result: `otool -L backend/cpp/llama-cpp/grpc-server | grep -i metal` must print nothing.

### The image backend

The `stablediffusion-ggml` backend wraps [stable-diffusion.cpp](stable-diffusion.cpp.md), so image models are reachable over the OpenAI images API without a second server. The same Makefile trap repeats, with the same fix:

```bash
export BUILD_TYPE=vulkan
export CMAKE_ARGS="-DGGML_METAL=OFF \
  -DVulkan_INCLUDE_DIR=$(brew --prefix)/opt/vulkan-headers/include \
  -DVulkan_LIBRARY=$(brew --prefix)/opt/vulkan-loader/lib/libvulkan.dylib \
  -DVulkan_GLSLC_EXECUTABLE=$(brew --prefix)/opt/shaderc/bin/glslc \
  -DVulkan_GLSLANG_VALIDATOR_EXECUTABLE=$(brew --prefix)/opt/glslang/bin/glslangValidator \
  -DOpenMP_ROOT=$(brew --prefix)/opt/libomp \
  -DCMAKE_CXX_FLAGS=-I$(brew --prefix)/opt/spirv-headers/include \
  -DCMAKE_BUILD_TYPE=Release"
make -C backend/go/stablediffusion-ggml JOBS="$(sysctl -n hw.ncpu)" stablediffusion-ggml
```

Check: `otool -L backend/go/stablediffusion-ggml/libgosd-fallback.so` must list libvulkan and no `Metal.framework`.

Two v5 traps here. The Makefile clones stable-diffusion.cpp only when `backend/go/stablediffusion-ggml/sources/` is missing, so delete a checkout left over from an older build, or it silently builds the old pin. And on an Intel Mac the link fails on every `ibv_*` symbol unless RDMA is off: ggml-rpc enables its Apple RDMA transport whenever it finds `librdma`, and the macOS 26 SDK ships that library for arm64 only. The fork branch's Makefile passes `-DGGML_RPC_RDMA=OFF` on Darwin x86_64.

### Package the app

The branch adds a menu-bar (`NSStatusItem`) app with no Dock icon, in [`contrib/macos-radeon-app/`](https://github.com/maximosipov/LocalAI/tree/macbook-pro-2019-radeon-5500m-4gb/contrib/macos-radeon-app), that owns the server process: it starts the server with the MoltenVK environment and device pin set, polls `/readyz` for its status line, and offers Open WebUI, Copy API Base URL, Open Models Folder, Show Log, Restart and Quit.

Two things fail silently if wrong:

- **Pass the storage paths explicitly.** LocalAI resolves its data, backends and configuration directories *relative to the working directory*. An app bundle launches with `cwd=/`, so the data path becomes `//data` and the server exits with `read-only file system`, with nothing in the UI to say why. The app passes `--backends-path`, `--localai-config-dir`, `--generated-content-path` and `LOCALAI_DATA_PATH` under `~/Library/Application Support/LocalAI/`.
- **Make the bundle self-contained.** `grpc-server` links **107 Homebrew dylibs**, against two for the ollama DMG. The packaging script walks that dependency closure with `otool`, copies each library into `Contents/Frameworks/`, rewrites every install name to `@rpath`, and adds the matching rpaths. The bundled ICD JSON points at `../../Frameworks/libMoltenVK.dylib` so the app stays relocatable. The acceptance test is that no Homebrew path survives anywhere in the bundle.

The app also passes `--addons-enabled=false`, which v4.12 needs to start (see [Build](#build)).

Build `./local-ai` and both Vulkan backends first, then:

```bash
MODELS_SEED=../localai-models contrib/macos-radeon-app/build-app.sh   # -> dist/macos-app/LocalAI-M.dmg
```

`MODELS_SEED` points at a directory of [model configs](localai-models/) to seed into the app; it is optional. `LOCALAI_DIR` packages builds from another LocalAI tree. To seed only the three models kept here rather than the whole catalogue:

```bash
SEED="$(mktemp -d)" && cp ../localai-models/{gemma-4-e2b-coding,kev-4b,sd-turbo}.yaml "$SEED/"
MODELS_SEED="$SEED" contrib/macos-radeon-app/build-app.sh
```

The app seeds only while the models folder holds no YAML, that is on first run, so a model you delete stays deleted. Builds before [LocalAI#2](https://github.com/maximosipov/LocalAI/pull/2) copied every missing seed on each launch and brought deleted models back.

The result is a 367 MB `.app` and a 142 MB DMG, ad-hoc signed — not notarized, so the quarantine bit must be cleared on first launch. Rebuilt on v4.12 on 4 November 2026 (109 bundled dylibs, 143 MB DMG) and checked through the app: a correct chat answer from Qwen3-4B-2507, a Kev-4B decision on `/v1/systemone`, and a recognisable SD-Turbo image, 37.6 s for the first call. Weights are not bundled; on first run the app seeds model YAML files into `~/Library/Application Support/LocalAI/models` and symlinks weights from a development checkout if present. On this machine the models folder holds the three kept models as real files, not symlinks.

Installing it: [quick start](README.md#quick-start-localai-and-opencode).

## Run

Ready-made model configs for the recommended models are in [localai-models/](localai-models/) — copy them into your models folder instead of writing the YAML by hand.

Register the Vulkan `grpc-server` as an external backend, wrapped in a script that carries the MoltenVK environment into the child process:

```bash
cat > backend/cpp/llama-cpp/run-vulkan.sh <<'EOF'
#!/usr/bin/env bash
P="$(brew --prefix)"
export VK_ICD_FILENAMES="$P/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json"
export DYLD_LIBRARY_PATH="$P/opt/molten-vk/lib:$P/opt/vulkan-loader/lib:$DYLD_LIBRARY_PATH"
export GGML_VK_VISIBLE_DEVICES=0
export GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1   # 1.5-3x faster prefill on current llama.cpp
exec "$(dirname "$0")/grpc-server" "$@"
EOF
chmod +x backend/cpp/llama-cpp/run-vulkan.sh
```

The GGUF must live **inside** `--models-path`. LocalAI rejects a path outside it as an invalid file path, and the model then silently doesn't appear in `/v1/models`. A symlink satisfies it:

```bash
mkdir -p models && ln -s /path/to/Qwen3-4B-Instruct-2507-Q4_K_M.gguf models/

cat > models/qwen3-4b.yaml <<'EOF'
name: qwen3-4b
backend: llama-cpp
parameters:
  model: Qwen3-4B-Instruct-2507-Q4_K_M.gguf
context_size: 4096
f16: true
gpu_layers: 99
flash_attention: "true"
EOF

./local-ai run --address 127.0.0.1:8085 --models-path ./models --addons-enabled=false \
  --external-grpc-backends "llama-cpp:$PWD/backend/cpp/llama-cpp/run-vulkan.sh"
```

```bash
curl -s http://127.0.0.1:8085/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "qwen3-4b",
  "messages": [{"role":"user","content":"How much is 20+34? Answer with just the number."}]
}' | python3 -m json.tool
```

### Images

[`diffusion_conv_direct`](README.md#ki-diffusion-noise) is mandatory, and is set per model. The image backend is also a child process, so it needs its own wrapper, and it resolves the library it loads through `SD_LIBRARY`:

```bash
cat > backend/go/stablediffusion-ggml/run-vulkan.sh <<'WRAP'
#!/usr/bin/env bash
P="$(brew --prefix)"
D="$(cd "$(dirname "$0")" && pwd)"
export VK_ICD_FILENAMES="$P/opt/molten-vk/etc/vulkan/icd.d/MoltenVK_icd.json"
export DYLD_LIBRARY_PATH="$D/lib:$P/opt/molten-vk/lib:$P/opt/vulkan-loader/lib:$DYLD_LIBRARY_PATH"
export GGML_VK_VISIBLE_DEVICES=0
export SD_LIBRARY="$D/libgosd-fallback.so"
exec "$D/stablediffusion-ggml" "$@"
WRAP
chmod +x backend/go/stablediffusion-ggml/run-vulkan.sh

cat > models/sd-turbo.yaml <<'EOF'
name: sd-turbo
backend: stablediffusion-ggml
parameters:
  model: sd_turbo.safetensors
step: 4
cfg_scale: 1
options:
- "sampler:euler"
- "diffusion_conv_direct:true"
- "wtype:q8_0"
EOF

./local-ai run --address 127.0.0.1:8080 --models-path ./models --addons-enabled=false \
  --external-grpc-backends "llama-cpp:$PWD/backend/cpp/llama-cpp/run-vulkan.sh,stablediffusion-ggml:$PWD/backend/go/stablediffusion-ggml/run-vulkan.sh"

curl -s http://127.0.0.1:8080/v1/images/generations -H 'Content-Type: application/json' -d '{
  "model": "sd-turbo", "prompt": "a red apple on a wooden table, studio lighting",
  "size": "512x512", "n": 1
}'
```

Open the returned URL. A recognisable apple means the whole path is correct; colourful noise means `diffusion_conv_direct` never reached the backend.

SDXL-Turbo additionally needs `"keep_vae_on_cpu:true"` and sits at 3.8 GB, the edge of the card.

### Use with a coding agent

The default `context_size: 4096` is useless for a coding agent: OpenCode's opening request carries 12 tool schemas, 38 KB of JSON, rendering to 11,132 prompt tokens. The server reports it:

```
{"error":{"message":"request (11132 tokens) exceeds the available context size (4096 tokens), try increasing it"}}
```

Use [`gemma-4-e2b-coding.yaml`](localai-models/gemma-4-e2b-coding.yaml): Gemma-4-E2B at 64K with an f16 KV cache and one slot, its thinking parsed out of `content` ([why not off](#update-to-v5)). It was chosen over six other models in [Coding agents](models.md#coding-agents) and is the only coding model the install here keeps. The OpenCode side, end-to-end results and latency are in [opencode.md](opencode.md).

Two backend facts shape that profile:

- **Use an f16 KV cache for Gemma at agent depth.** With 12K tokens in context a q4_0 cache cuts Gemma-4-E2B's decode from 39.6 to 22.6 tok/s. Thanks to the sliding window, f16 still fits: 2.17 GB resident at 64K with an 11.5K-token prompt.
- **`flash_attention` takes `on`, `off` or `auto`.** The backend ignores any other value, so the `"true"` used in older configs here silently means `auto`. For Gemma-4-E2B both resolve to on, with identical prefill.

The first turn of a session is slow on this backend: see [Performance](#performance).

## Decision models

LocalAI serves [decision models](decision-models.md) through `/v1/systemone`, the request shape Kev and Ollama use, from v4.11. v4.12 adds an OpenAI-style `/v1/decisions` and decisions in the `llama-cpp` backend. The decision code itself is llama.cpp's (`server-decision.cpp`, upstream since 2 October 2026); LocalAI's backend forwards to it.

> **Tested 4 November 2026** on the fork branch at `98a562d33`, upstream LocalAI `v4.12.0-548` plus the VRAM patch.

A server and backend built as in [Build](#build) are all it needs: the branch is on v4.12, and its pinned llama.cpp `4c4ca5b18` includes native decisions. `prepare.sh` stages the decision bridge (`decision_compat.h`, `decision_images.h`) beside `grpc-server.cpp`, and the bridge is why the backend now needs zlib and libjpeg. A backend built from an older pin answers decision requests with `501`.

### Run

```bash
ln -s /path/to/Kev-4B-Q4_K_M.gguf models/     # ggml-org/Kev-4B-GGUF

cat > models/kev-4b.yaml <<'EOF'
name: kev-4b
backend: llama-cpp
context_size: 8192
gpu_layers: 99
flash_attention: "true"
known_usecases:
  - decisions
parameters:
  model: Kev-4B-Q4_K_M.gguf
EOF

./local-ai run --address 127.0.0.1:8086 --models-path ./models --addons-enabled=false \
  --external-grpc-backends "llama-cpp:$PWD/backend/cpp/llama-cpp/run-vulkan.sh"
```

Declare `known_usecases: [decisions]`. LocalAI never guesses it, and a model that declares other usecases without it gets a `400` from the decision endpoints.

```bash
curl -s http://127.0.0.1:8086/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "kev-4b",
  "state": "My order arrived broken and I want my money back. This is the second time.",
  "questions": {
    "team": {"type": "choice", "instructions": "Which team should handle this ticket?",
             "criteria": {"billing": "Payments, invoices and refunds",
                          "shipping": "Delivery and damaged goods",
                          "product": "Questions about how the product works"}},
    "refund": {"type": "noul", "instructions": "The customer explicitly asks for a refund"},
    "urgency": {"type": "score", "instructions": "How urgent is this ticket?",
                "criteria": ["not urgent", "somewhat urgent", "urgent", "critical"]}
  }
}' | python3 -m json.tool
```

Measured:

| Check | Result |
|---|---|
| `/v1/systemone`, three questions (choice, noul, score) | shipping 0.67, refund 0.96, urgency 2.11; 128 input tokens, 0 output |
| `/v1/decisions`, the OpenAI-style contract | Typed answers in question order |
| First request, including model load | 10.6 s |
| GPU placement | `n_gpu_layers=99` applied. All 33 layers on the Radeon, about 3.7 GB of 4080 MiB, and the probabilities match a direct `llama-server` run with every layer offloaded, digit for digit |
| VRAM detection | `/api/resources` reports the Radeon Pro 5500M with 4 GB; the patch still works on v4.12 |

Kev-4B's accuracy and calibration on this path are in [decision-models.md](decision-models.md#results): 0.745 on JevBench, with the best calibration measured.

### LFM3 and d1-2B

The [LFM3-1.7B](localai-models/lfm3-1.7b.yaml) and [d1-2B](localai-models/d1-2b.yaml) profiles use the official Q4_K_M GGUFs. Copy the profiles and link their weights as described in [model configs](localai-models/README.md#install). Both start at 8K context; that is not a measured ceiling. On LocalAI v4.12 with the fork's llama-cpp backend, a text chat request to LFM3 and a text `/v1/systemone` request to d1 succeeded with GPU offload configured. The LocalAI smoke test did not independently measure GPU residency. Use a generous output budget for LFM3: its reasoning can consume the budget before visible text appears.

d1 is a decision model; send `model: "d1-2b"` to `/v1/systemone` with typed questions, as in the example above. The tested LocalAI default batch is 512 tokens, and d1 processes each question in one physical batch. Keep each rendered question and state within that limit; larger batches increase compute memory and need a separate fit test. Liquid AI's [GGUF card](https://huggingface.co/LiquidAI/d1-2B-GGUF) documents supported question types and media; image and video have passed small CPU-only llama-server smoke tests ([results](decision-models.md#d1-2b-results-and-batch-limit)), and one chart image also passed through a separate CPU-only LocalAI server. The Radeon media path has not been tested. The [CPU image profile](localai-models/d1-vision-cpu.yaml) uses the official F16 projector, batch 1024 and 2K context; install both GGUF files and send image data in `images` with `model: "d1-vision-cpu"`. The normal `d1-2b` profile remains text-only. **Do not use LocalAI’s `/v1/systemone` for video on this build.** The model-card `files` request exceeded its 64 KiB body limit for the sample video. A valid 4.7 KiB video sent with nonempty state returned the same probabilities and 48 input tokens as the identical request with no `files`, indicating the video was silently ignored. Direct CPU llama-server did process the sample video with a 4096-token batch.

What doesn't work here:

- **Jeva-4B.** Neither LocalAI nor llama.cpp supports it.
- **The `vllm-cpp` backend.** On macOS it is packaged only for Apple Silicon, and its Vulkan engine keeps weights in system RAM on a discrete card. See [Runtime paths](decision-models.md#runtime-paths).

## Verify

LocalAI's hardware probe reports `GPU vendor=""` and `Total available VRAM 0` on macOS and does not forward the backend's ggml banner, so its logs cannot confirm placement. Ask IOKit:

```bash
curl -s http://127.0.0.1:8085/readyz -o /dev/null -w '%{http_code}\n'   # 200
curl -s http://127.0.0.1:8085/v1/models | python3 -m json.tool
ioreg -r -d 1 -w 0 -c IOAccelerator | grep -o '"inUseVidMemoryBytes"=[0-9]*'
```

A 4B Q4_K_M model resident on the Radeon shows about 3.4 GiB. If that stays near idle during generation the model is on the CPU: check [`gpu_layers`](glossary.md#g-ngl) survived the load, and set `LOCALAI_DISABLE_HARDWARE_DEFAULTS=true` if auto-tuning overrides it.

## Performance

Qwen3-4B-Instruct-2507 Q4_K_M, context 4096, f16 KV cache, `gpu_layers: 99`:

| Measure | Flash attention off | Flash attention on |
|---|---|---|
| Correctness battery over `/v1/chat/completions` | **4/4** | `20+34` → `54` |
| Generation, 128 tokens, 3 runs | **27.1 / 27.9 / 28.4 tok/s** | 21.3 / **30.9 / 30.7** tok/s |
| VRAM resident during generation | 3.35–3.50 GiB of 4080 MiB | **3.06 GiB** |
| GPU utilisation during generation | 82% | — |
| Model load to first token | ~0.9 s for a short prompt | — |

The flash-attention-off column is the more careful measurement and the tightest spread in this repository, which is why [benchmarking.md](benchmarking.md) prefers sustained serving to micro-benchmarks. The flash-attention-on column was taken while a compile saturated all 16 cores; read it as a lower bound.

Granite-4.0-H-Micro, served from the same stack at context 8192:

| Measure | Result |
|---|---|
| Generation, 128 tokens, 3 warm runs | **27.8 / 32.5 / 32.3 tok/s** |
| VRAM resident during generation | **2.77 GB** of 4080 MiB, no CPU spill |

The most reliable model measured here is also among the fastest served.

**Prefill: the backend's llama.cpp pin decides it.** Gemma-4-E2B, same GGUF, same VRAM (2.17 GB), same MoltenVK 1.4.2:

| Server | Prefill | Generation at 11.5K context |
|---|---|---|
| LocalAI's backend, llama.cpp `785322d17` plus the fixes (before 2026-11-10) | **79 tok/s** at 10K tokens, 74.5 at 11.5K | 36–38 tok/s |
| LocalAI's backend, llama.cpp `4c4ca5b18` plus the same fixes | **258 tok/s** at 9K tokens, 226–229 at 11.5K | 34–39 tok/s |
| `llama-server` from the [llama.cpp fork](llama.cpp.md)'s branch tip (`821a0ad27`) | **247 tok/s** at 10K tokens, 224–229 at 11.5K | 36–39 tok/s |

It was not a setting. The standalone server was run with each of the backend's differing defaults first: flash attention `auto`, `-b 512 -ub 512`, and a unified KV cache. All three gave 246–247 tok/s. Rebuilding the backend on `4c4ca5b18`, the fork branch's upstream base, with the same ten fixes ([The llama.cpp backend](#the-llamacpp-backend)) brought it level with `llama-server`. `grpc-server.cpp` compiled against it unchanged, and decisions and images gave the same results as before. For OpenCode the first turn of a session dropped from about 2.5 minutes to about a minute ([opencode.md](opencode.md#the-backend-pin)).

All of these start from a cool machine. Sustained prefills throttle this laptop within a request or two, to 164–208 tok/s prefill and 16–27 tok/s generation ([opencode.md](opencode.md#heat)).

**Images from the same server:** SD-Turbo q8_0, 4 steps, 512×512 — about 2 GB resident, **3.04 GB peak** (the peak is [VAE decoding](glossary.md#g-vae), not sampling), about 50 s for the first call including model load and quantization, and about 44 s after. SD 1.5 fp16 at 20 steps also works, at 88 s.

## Update to v5

On 12 December 2026 the fork branch moved from v4.12 to upstream master `d867d0361` (v5.2.0 plus 452 commits), rebased as `radeon-rebased-2026-12-11` ([LocalAI#4](https://github.com/maximosipov/LocalAI/pull/4)). The VRAM patch and the app applied unchanged. The backend's llama.cpp is now upstream LocalAI's own pin, `2fff9e6ba`, with the [ten fixes](llama.cpp.md#changes-on-this-branch) rebased onto it. Three things needed work: the image backend's Intel-Mac link (see [The image backend](#the-image-backend)), the coding model's thinking settings, and the fork's emulated integer dot, which now slows prefill. The app and the wrapper above set `GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1` ([why](llama.cpp.md#changes-on-this-branch)). With it off, an 11K-token OpenCode-sized prompt prefills at about 260 tok/s through LocalAI, and `llama-bench` measures 267–271 against 182 at that depth.

| Check, dev build and packaged app | Result |
|---|---|
| Chat, Gemma-4-E2B | Correct answers |
| Long prompt, Gemma-4-E2B, 6,044 tokens | 25.2 s including 48 decoded tokens, about 240 tok/s (v4.12: 226–258) |
| `/v1/systemone`, Kev-4B | shipping 0.66, refund 0.96, urgency 2.12, 128 input tokens: within 0.01 of v4.12 |
| `/v1/images/generations`, SD-Turbo q8_0 | Recognisable image, 37.5 s for the first call |
| VRAM detection | `/api/resources` reports the Radeon Pro 5500M with 4 GB |
| App bundle | 156 MB DMG, no Homebrew paths. Its binaries, run with a stripped environment, served chat and images. Installed over the v4.12 app (kept as a backup), it served chat, tool calls, Kev-4B decisions, SD-Turbo images and an OpenCode bug fix (63 s from cold) with the user's own model configs |
| [OpenCode](opencode.md) 1.19.6 end to end | Installed app, integer dot off: **6/6**, warm turns 2.7–5.4 s. An earlier run on a test server, integer dot on: 5/6, the failure being the model undoing its own correct fix |

**Thinking can no longer be switched off from the model YAML.** Two v4 settings now backfire on Gemma 4:

- `chat_template_kwargs: {enable_thinking: false}` is overridden. LocalAI fills `reasoning.disable` from the GGUF when the YAML leaves it unset (`core/config/gguf.go`), then forwards it as `enable_thinking=true` request metadata, which outranks the YAML map (`core/backend/options.go`).
- `reasoning_budget:0` now switches reasoning *parsing* off (`enable_reasoning=0`), but Gemma still thinks on some turns. Those thoughts then arrive in `content`: on 5 of 5 prompts with the old coding config. `reasoning: {disable: true}` behaves the same way on 2 of 6.

With none of these set, Gemma thinks on about two turns in three, the parser moves the thinking into `reasoning`, and `content` stayed clean on 6 of 6. Under v4.12 the old config produced that same result in practice. [`gemma-4-e2b-coding.yaml`](localai-models/gemma-4-e2b-coding.yaml) now sets none of them. A standalone `llama-server` on the same commit honours `--reasoning off` and the kwarg, so this is LocalAI's precedence, not llama.cpp.

## Troubleshooting

**Load one model per server session.** This is the one rule that matters on a 4 GB card, and getting it wrong produces a failure with no error message:

> A model loaded **after another model has been loaded in the same session** returns an *empty completion* for a large prompt: `finish_reason: "stop"`, zero completion tokens, after paying the full prefill cost. LocalAI logs only `Backend returned empty response, retrying`, five times. The client hangs through the retries and prints nothing.

Reproduced four times, and it is none of the things it resembles. Not context overflow (the same 11,132-token prompt succeeds at `context_size: 16384`), not streaming (the same request succeeds when streamed), not the model (two models both do it, and both work when loaded first), and not a cancelled request. The predictor is whether another model was loaded first: 3 of 3 clean sessions succeeded, 4 of 4 sessions with a prior load failed.

The cause is a 4 GB card being asked for more than it has. Two resident models measure **3.47 GB** of the 4.28 GB usable, *before* the 11K-token KV cache is allocated:

```bash
$ ioreg -r -d 1 -w 0 -c IOAccelerator | grep -o '"inUseVidMemoryBytes"=[0-9]*'
2295623680   # Granite alone
3467935744   # Granite and Qwen both resident
```

The hardware limit is real. The software defect is that nothing says so: the shortfall surfaces as an empty completion instead of an out-of-memory error.

`--max-active-backends=1` (this machine's `runtime_settings.json` already sets it) prevents two models being resident at once, so it does rule out the empty-completion path above. What it does not do is make switching safe under load. Measured over the OpenAI API:

| Request pattern spanning a model switch | Result |
|---|---|
| Sequential — one request at a time | Reliable. Three models in one session, every answer correct. |
| Concurrent — three requests at once | **Exactly one of the three fails** with `rpc error: code = Unavailable`, reproduced in 3 of 3 trials, both switch directions. |

The eviction window is the whole story: the first request tears down one backend and starts another, and anything arriving during that gap hits a dead socket. So a **single-threaded** client can route across models freely, while a client that opens parallel requests — OpenCode starts a session with three — will lose one per switch. **Point a parallel client at one model and leave it there; to change models, quit and relaunch first.** A serialised caller can switch at will.

**`content` is empty and `reasoning` is full.** That's a [thinking model](glossary.md#g-thinking) behaving normally over an OpenAI-compatible API. `content` only fills once the model closes its think block, so an empty `content` with `finish_reason: "length"` is a token-budget problem, not the MoltenVK corruption it resembles.

**The model doesn't appear in `/v1/models`.** Its weights are outside `--models-path`. Symlink them in.

**The server exits at startup with `read-only file system`.** Storage paths were resolved relative to a working directory of `/`. Pass them explicitly, as the app bundle does.

**The server exits at startup with `addon runtime unavailable or invalid protocol`.** That's v4.12's add-ons, whose runtime a plain `make build` doesn't seem to produce. Pass `--addons-enabled=false`.

**Images come back as noise.** `diffusion_conv_direct:true` didn't reach the backend. Check the model YAML's `options` list.

## Upstream submissions

Four changes are candidates for [mudler/LocalAI](https://github.com/mudler/LocalAI). The first and last are part of the build described above; the other two sit on their own branches off `upstream/master` and are not compiled into the binary this guide produces.

| Change | Branch | In this build |
|---|---|---|
| Detect non-Apple GPUs on macOS via `system_profiler`, so a discrete AMD card reports its VRAM instead of 0. Still needed on v5, where it applies without conflicts | `macbook-pro-2019-radeon-5500m-4gb` | Yes |
| Make img2img `strength` configurable on the stable-diffusion backend, instead of hardcoding 0.75 | `feat/sd-img2img-strength` | No |
| Honour cloud-proxy passthrough on `/v1/images/generations`, which already works for chat | `feat/images-cloud-proxy` | No |
| Build `stablediffusion-ggml` without Apple RDMA on Intel Macs, where `librdma` has no x86_64 slice | `macbook-pro-2019-radeon-5500m-4gb` (`5fe30b865`) | Yes |

## Reference

| Setting | Where | Use |
|---|---|---|
| `gpu_layers: 99` | Model YAML | Put every layer on the GPU |
| `flash_attention: "true"` | Model YAML | Required for a quantized KV cache |
| `cache_type_k`, `cache_type_v` | Model YAML | KV cache precision. `q4_0` is the best trade here. |
| `context_size` | Model YAML | Context window. 16384 for agent use. |
| `diffusion_conv_direct:true` | Model YAML `options` | Required for image models |
| `keep_vae_on_cpu:true` | Model YAML `options` | Required for SDXL |
| `known_usecases: [decisions]` | Model YAML | Serve a decision model on `/v1/systemone` and `/v1/decisions` |
| `--external-grpc-backends` | Command line | Register the wrapper scripts |
| `--addons-enabled=false` | Command line | Required to start v4.12 built with `make build` |
| `--models-path` | Command line | Weights and YAML files must live inside it |
| `LOCALAI_DISABLE_HARDWARE_DEFAULTS=true` | Environment | Stop LocalAI auto-tuning over your settings |

| Path | What |
|---|---|
| `http://127.0.0.1:8085` | API and web UI |
| `~/Library/Application Support/LocalAI/models` | Models and YAML configs (app install) |
| `~/Library/Application Support/LocalAI/logs/local-ai.log` | Log (app install) |
