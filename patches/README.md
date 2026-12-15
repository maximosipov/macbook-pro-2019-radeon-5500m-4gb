# Rebased fork series

On 12 December 2026 the llama.cpp, ggml and stable-diffusion.cpp forks were rebased onto
current upstream and verified on the Radeon, but their branches on GitHub still hold the
previous rebase. Those projects ask agents to leave commits and pushes to a human, so the
new series is kept here instead. Each directory is the whole fork branch as
`git format-patch` output, oldest first, on the upstream base below.

| Directory | Upstream base | Commits | Verified |
|---|---|---|---|
| `llama.cpp/` | ggml-org/llama.cpp `2fff9e6ba` (LocalAI's pin) | 10 Vulkan fixes + 3 docs | `test-backend-ops` `MUL_MAT`, `MUL_MAT_ID`, `FLASH_ATTN_EXT`, `SSM_SCAN`, `GATED_DELTA_NET` all pass on Vulkan0; see [llama.cpp.md](../llama.cpp.md#changes-on-this-branch) |
| `ggml/` | ggml-org/ggml `4b326040` | 9 Vulkan fixes + 4 docs | `SSM_SCAN` 42/42, `GATED_DELTA_NET` 98/98; same code as the llama.cpp series |
| `stable-diffusion.cpp/` | leejet/stable-diffusion.cpp `af25402` | 1 docs (the runbook) | SD-Turbo images correct; see [stable-diffusion.cpp.md](../stable-diffusion.cpp.md#changes-on-this-branch) |

To rebuild a branch, for example llama.cpp:

```bash
git clone https://github.com/ggml-org/llama.cpp.git && cd llama.cpp
git checkout -b macbook-pro-2019-radeon-5500m-4gb 2fff9e6ba
git am ../macbook-pro-2019-radeon-5500m-4gb/patches/llama.cpp/*.patch
```

To publish it, force-push that branch over the fork's `macbook-pro-2019-radeon-5500m-4gb`
(keep the old tip as a tag), then point the submodule at it.

The LocalAI and ollama builds do not need any of this: their branches carry the ten
llama.cpp fixes as patches of their own (`backend/cpp/llama-cpp/patches/0200-*` in LocalAI,
`llama/radeon/` in ollama).
