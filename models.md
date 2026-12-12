# Models for a 4 GB GPU

Which models fit, how fast they run, how much context they hold, and how capable they are. All measurements come from this machine; see [benchmarking.md](benchmarking.md) for the methods and their caveats.

- [At a glance](#at-a-glance)
- [Who makes these models](#who-makes-these-models)
- [Speed and fit](#speed-and-fit)
- [Context ceilings](#context-ceilings)
- [Capability scores](#capability-scores)
- [Long-context retrieval](#long-context-retrieval)
- [Choosing a model for unattended work](#choosing-a-model-for-unattended-work)
- [Coding agents](#coding-agents)
- [Decision models](#decision-models)
- [Image models](#image-models)

## At a glance

Two views of the same measurements: position on the axes that decide a choice, and per-benchmark ranking.

### Reasoning against retrieval

Four measurements per model:

| Encoding | Meaning |
|---|---|
| **Horizontal** | Knowledge and reasoning — mean of GPQA-Diamond and MMLU-Pro, 0.10 to 0.60 |
| **Vertical** | Long-context retrieval — MRCR at ~19K tokens, 0.00 to 1.00 |
| **Dot size** | Generation speed — smallest dot 25 tok/s, largest 58 |
| **Dot colour** | Largest context that fits on this card — pale blue 24K through deep navy 128K |

LFM3-1.7B is omitted from this quadrant because its MMLU-Pro and GPQA scores have high unparsed rates and its 256K context is an allocation result, not a verified usable window. Its measured results appear in the tables and heatmap below.

Labels repeat both as `(context, speed)`. Context maxima are the q4_0 figures from the [ceilings table](#context-ceilings); several are the model's trained limit rather than the card's.

```mermaid
---
config:
  quadrantChart:
    chartWidth: 1000
    chartHeight: 640
    pointLabelFontSize: 10
    titleFontSize: 18
  themeVariables:
    quadrant1Fill: "#ffffff"
    quadrant2Fill: "#ffffff"
    quadrant3Fill: "#ffffff"
    quadrant4Fill: "#ffffff"
    quadrant1TextFill: "#555555"
    quadrant2TextFill: "#555555"
    quadrant3TextFill: "#555555"
    quadrant4TextFill: "#555555"
    quadrantInternalBorderStrokeFill: "#cccccc"
    quadrantExternalBorderStrokeFill: "#999999"
    quadrantPointTextFill: "#222222"
---
quadrantChart
    title Reasoning vs retrieval — dot size = speed, dot colour = max context
    x-axis "GPQA+MMLU mean 0.10" --> "0.60"
    y-axis "MRCR 0.00" --> "1.00"
    quadrant-1 Strong at both
    quadrant-2 Retrieves, reasons less
    quadrant-3 Weak at both
    quadrant-4 Reasons, cannot retrieve
    "Gemma-4-E4B (64K usable, 32 tok/s)": [0.83, 0.94] radius: 3, color: #4292c6, stroke-color: #4292c6, stroke-width: 1px
    "Qwen3-4B-2507 (24K, 41 tok/s)": [0.60, 0.68] radius: 4, color: #c6dbef, stroke-color: #c6dbef, stroke-width: 1px
    "Gemma-4-E2B (128K, 53 tok/s)": [0.67, 0.34] radius: 6, color: #08306b, stroke-color: #08306b, stroke-width: 1px
    "Phi-4-mini (56K, 42 tok/s)": [0.49, 0.30] radius: 4, color: #6baed6, stroke-color: #6baed6, stroke-width: 1px
    "SmolLM3-3B (64K, 51 tok/s)": [0.38, 0.18] radius: 6, color: #4292c6, stroke-color: #4292c6, stroke-width: 1px
    "Granite-4.0-H (128K, 35 tok/s)": [0.45, 0.11] radius: 3, color: #08306b, stroke-color: #08306b, stroke-width: 1px
    "Granite-4.2 (64K, 40 tok/s)": [0.31, 0.06] radius: 4, color: #4292c6, stroke-color: #4292c6, stroke-width: 1px
    "LFM2.5 (128K, 58 tok/s)": [0.14, 0.06] radius: 7, color: #08306b, stroke-color: #08306b, stroke-width: 1px
    "Qwen3.5-4B (96K, 34 tok/s)": [0.82, 0.06] radius: 3, color: #2171b5, stroke-color: #2171b5, stroke-width: 1px
    "Nanbeige4.3 (24K, 25 tok/s)": [0.98, 0.19] radius: 2, color: #c6dbef, stroke-color: #c6dbef, stroke-width: 1px
```

Gemma-4-E4B and Qwen3.5-4B differ by 0.005 on reasoning and 2 tok/s, and by the full height of the chart on retrieval. Short-prompt capability does not predict long-context behaviour.

Gemma-4-E4B is alone in the top right. Nanbeige4.3-3B sits furthest right of all, the strongest reasoner, but low on retrieval and the slowest decoder. Gemma-4-E2B trades some retrieval for 53 tok/s and the smallest footprint among the plotted models (1.65 GB). LFM2.5 is the fastest model and the weakest on both other axes.

Context capacity cuts across both axes: three models pass the sweep at the full 128K window, spread across three quadrants, because the ceiling follows [KV geometry](#context-ceilings) rather than model quality — though of those only Gemma-4-E4B has been tested under a real prompt load, and it holds 64K rather than the 128K it allocates. Nanbeige4.3-3B and Qwen3-4B-2507 are the most constrained at 24K, then Phi-4-mini at 56K — all three need a q4_0 cache for even that, reaching 4K, about 10K and about 14K at f16. SmolLM3-3B's 64K is its trained limit rather than the card's.

*The quadrant boundaries fall at reasoning 0.35 and MRCR 0.25. The retrieval axis is square-root scaled, because six of the ten models score within 0.04 of zero and would otherwise be one unreadable blob.*

### Ranking across every benchmark

```mermaid
block-beta
    columns 7
    h0["model"] h1["MATH-500"] h2["IFBench"] h3["MMLU-Pro"] h4["GPQA-D"] h5["BFCL"] h6["MRCR"]
    m0["Qwen3-4B-2507 · Alibaba"] c0_0["0.75"] c0_1["0.21"] c0_2["0.43"] c0_3["0.37"] c0_4["0.88"] c0_5["0.47"]
    m1["Qwen3.5-4B · Alibaba"] c1_0["0.81"] c1_1["0.26"] c1_2["0.46"] c1_3["0.56"] c1_4["0.75"] c1_5["0.00"]
    m2["Gemma-4-E2B · Google"] c2_0["0.29"] c2_1["0.24"] c2_2["0.43"] c2_3["0.44"] c2_4["0.84"] c2_5["0.11"]
    m3["Gemma-4-E4B · Google"] c3_0["0.15"] c3_1["0.24"] c3_2["0.54"] c3_3["0.49"] c3_4["0.85"] c3_5["1.00"]
    m4["Granite-4.0-H-Micro · IBM"] c4_0["0.63"] c4_1["0.19"] c4_2["0.39"] c4_3["0.26"] c4_4["0.86"] c4_5["0.01"]
    m5["Granite-4.2-3B · IBM"] c5_0["0.62"] c5_1["0.19"] c5_2["0.29"] c5_3["0.22"] c5_4["0.65"] c5_5["0.00"]
    m6["LFM2.5-2.6B · Liquid AI"] c6_0["0.68"] c6_1["0.23"] c6_2["0.14"] c6_3["0.22"] c6_4["0.69"] c6_5["0.00"]
    m7["LFM3-1.7B · Liquid AI"] c7_0["0.66‡‡"] c7_1["0.15"] c7_2["0.14††"] c7_3["0.27§"] c7_4["0.85"] c7_5["0.00"]
    m8["Phi-4-mini · Microsoft"] c8_0["0.67"] c8_1["0.10"] c8_2["0.39"] c8_3["0.30"] c8_4["n/a"] c8_5["0.10"]
    m9["SmolLM3-3B · Hugging Face"] c9_0["0.74"] c9_1["0.08"] c9_2["0.29"] c9_3["0.29"] c9_4["n/a"] c9_5["0.03"]
    m10["Nanbeige4.3-3B · Nanbeige"] c10_0["0.75"] c10_1["0.15"] c10_2["0.61"] c10_3["0.57"] c10_4["0.79"] c10_5["0.04"]
    style h0 fill:#ffffff,stroke:#ffffff,color:#333333,font-weight:bold
    style h1 fill:#ffffff,stroke:#ffffff,color:#333333,font-weight:bold
    style h2 fill:#ffffff,stroke:#ffffff,color:#333333,font-weight:bold
    style h3 fill:#ffffff,stroke:#ffffff,color:#333333,font-weight:bold
    style h4 fill:#ffffff,stroke:#ffffff,color:#333333,font-weight:bold
    style h5 fill:#ffffff,stroke:#ffffff,color:#333333,font-weight:bold
    style h6 fill:#ffffff,stroke:#ffffff,color:#333333,font-weight:bold
    style m0 fill:#ffffff,stroke:#ffffff,color:#333333
    style m1 fill:#ffffff,stroke:#ffffff,color:#333333
    style m2 fill:#ffffff,stroke:#ffffff,color:#333333
    style m3 fill:#ffffff,stroke:#ffffff,color:#333333
    style m4 fill:#ffffff,stroke:#ffffff,color:#333333
    style m5 fill:#ffffff,stroke:#ffffff,color:#333333
    style m6 fill:#ffffff,stroke:#ffffff,color:#333333
    style m7 fill:#ffffff,stroke:#ffffff,color:#333333
    style m8 fill:#ffffff,stroke:#ffffff,color:#333333
    style m9 fill:#ffffff,stroke:#ffffff,color:#333333
    style m10 fill:#ffffff,stroke:#ffffff,color:#333333
    style c0_0 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c1_0 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c2_0 fill:#c6dbef,stroke:#ffffff,color:#1a1a1a
    style c3_0 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c4_0 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c5_0 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c6_0 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c7_0 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c8_0 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c9_0 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c10_0 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c0_1 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c1_1 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c2_1 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c3_1 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c4_1 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c5_1 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c6_1 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c7_1 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c8_1 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c9_1 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c10_1 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c0_2 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c1_2 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c2_2 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c3_2 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c4_2 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c5_2 fill:#c6dbef,stroke:#ffffff,color:#1a1a1a
    style c6_2 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c7_2 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c8_2 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c9_2 fill:#c6dbef,stroke:#ffffff,color:#1a1a1a
    style c10_2 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c0_3 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c1_3 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c2_3 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c3_3 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c4_3 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c5_3 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c6_3 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c7_3 fill:#c6dbef,stroke:#ffffff,color:#1a1a1a
    style c8_3 fill:#c6dbef,stroke:#ffffff,color:#1a1a1a
    style c9_3 fill:#c6dbef,stroke:#ffffff,color:#1a1a1a
    style c10_3 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c0_4 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c1_4 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c2_4 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c3_4 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c4_4 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c5_4 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c6_4 fill:#c6dbef,stroke:#ffffff,color:#1a1a1a
    style c7_4 fill:#4292c6,stroke:#ffffff,color:#ffffff
    style c10_4 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c8_4 fill:#f2f2f2,stroke:#ffffff,color:#999999
    style c9_4 fill:#f2f2f2,stroke:#ffffff,color:#999999
    style c0_5 fill:#9ecae1,stroke:#ffffff,color:#1a1a1a
    style c1_5 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c2_5 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c3_5 fill:#08519c,stroke:#ffffff,color:#ffffff
    style c4_5 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c5_5 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c6_5 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c7_5 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c8_5 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c9_5 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
    style c10_5 fill:#eff3ff,stroke:#ffffff,color:#1a1a1a
```

*A dash means not measured; n/a marks an unsupported tool-call path. LFM3’s MATH-500, MMLU-Pro and GPQA scores have high unparsed rates; see [the caveat](#capability-scores). Colour is rank **within each column**, because the benchmarks have very different ranges — IFBench tops out at 0.26 while BFCL starts at 0.65, so one 0–1 scale would leave most of the grid uniformly pale. Read colour as "who is best at this benchmark" and the printed number as the score. Built with Mermaid's `block-beta`, which takes a per-cell fill; regenerate with [`scripts/score-heatmap.py`](scripts/score-heatmap.py).*

No row is uniformly strong. Nanbeige4.3-3B leads MMLU-Pro and GPQA and sits near the bottom on MRCR; Qwen3.5-4B leads MATH-500 and IFBench and is last on MRCR; Gemma-4-E4B leads MRCR and is last on MATH-500. BFCL is the flattest column (nine of eleven between 0.65 and 0.88), MRCR the steepest.

## Who makes these models

Release dates, parameter counts, context windows and licences come from the model cards and configuration files on Hugging Face, checked September 2026. Everything else on this page was measured on the test machine.

### Alibaba — Qwen

Apache-2.0 throughout. Two generations, with different architectures.

| Model | Released | Parameters | Architecture | Trained context |
|---|---|---|---|---|
| [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Aug 2025 | 4.0B | Dense, 36 layers, [GQA](glossary.md#g-arch) | 256K |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | Feb 2026 | 4.7B | [Gated DeltaNet](glossary.md#g-gdn) hybrid, 32 layers, multimodal | 256K (extensible to ~1M) |

**Qwen3-4B-Instruct-2507** — non-thinking instruct refresh, best tool caller measured here (0.88 BFCL). Its 144 KiB/token KV cache is the heaviest in the set, so context runs out before VRAM does.

**Qwen3.5-4B** replaces most attention layers with Gated DeltaNet, a linear-attention variant with fixed-size state. Leads MATH-500 and GPQA here. Natively multimodal, though the GGUF build used here is text-only. Its prefill is a sequential scan, cheap on a native driver and expensive through [MoltenVK](glossary.md#g-moltenvk): 1032 s per 12K-token LongBench item against 140 s for Granite-4.0-H-Micro.

### Google — Gemma

Gemma 4 (March 2026) spans E2B, E4B, 12B, 31B and a 26B-A4B mixture-of-experts; only the two "E" models fit. The card lists Apache-2.0 alongside Google's [Gemma terms](https://ai.google.dev/gemma/docs/gemma_4).

| Model | Released | Parameters | Architecture | Trained context |
|---|---|---|---|---|
| [Gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | Mar 2026 | 5.1B stored / ~2B effective | gemma4 [PLE](glossary.md#g-arch), 35 layers, multimodal | 128K |
| [Gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | Mar 2026 | 8.0B stored / ~4B effective | gemma4 PLE, 42 layers, multimodal | 128K |

**E** is *effective* parameters. Per-layer embeddings keep a large embedding table in host RAM while only the compute core occupies VRAM, so E2B stores 5.1B parameters and occupies 1.45 GB of VRAM — less than models with half the parameter count.

Google also publishes quantization-aware trained (QAT) q4_0 GGUFs. The E4B build is 4.8 GB and does not fit. The E2B build does, measured against the community Q4_K_M build:

| | Q4_K_M | QAT q4_0 |
|---|---|---|
| File size | 2.9 GB | 3.1 GB |
| VRAM resident (4K context) | 1652 MB | **1586 MB** |
| pp512 | **148.8** | 136.8 |
| tg128 | 53.1 | **54.8** |
| MATH-500 | 0.29 ¶ | 0.14 ¶ |
| IFBench strict | 0.24 | 0.22 |
| MMLU-Pro (n=28) | **0.43** | 0.29 |
| GPQA-Diamond | 0.44 | 0.43 |
| BFCL AST | 0.838 | 0.838 |

QAT buys nothing here. The builds tie on the largest samples — GPQA 0.43 against 0.44 (n=100) and BFCL identical (n=80) — and the MMLU-Pro gap is 8 correct answers against 12 at n=28, below that sample's resolution. QAT costs 8% of prefill for 3% of generation and 66 MB. Both MATH scores are the ¶ formatting artifact; QAT emits a parseable `\boxed{}` on 17 of 100 items against 33. Use the Q4_K_M build: smaller download, faster prefill, no measured quality cost.

### IBM — Granite

Apache-2.0. Three generations appear here.

| Model | Released | Parameters | Architecture | Trained context |
|---|---|---|---|---|
| [Granite-4.0-H-Micro](https://huggingface.co/ibm-granite/granite-4.0-h-micro) | Sep 2025 | 3.2B | [Mamba-2](glossary.md#g-ssm) hybrid, 40 layers (only 4 attention) | 128K |
| [Granite-4.1-3B](https://huggingface.co/ibm-granite/granite-4.1-3b) | Apr 2026 | 3.4B | Dense, 40 layers | 128K |
| [Granite-4.2-3B](https://huggingface.co/ibm-granite/granite-4.2-3b) | Aug 2026 | 3.7B | Dense GQA, 40 layers | 128K (512K with extension) |

**Granite-4.0-H-Micro** keeps 4 of 40 layers as attention, the rest holding fixed-size recurrent state, for a KV cache of 8 KiB/token — its entire trained context fits in VRAM. Best tool-calling reliability measured here.

The dense 4.1 and 4.2 models give up that memory advantage, and 4.2 scores at or below the 4.0 hybrid on every capability bench here. Granite-4.1-3B has speed and tool-call data only, so it has no row in the capability table.

### Liquid AI — LFM

| Model | Released | Parameters | Architecture | Trained context |
|---|---|---|---|---|
| [LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | Oct 2026 | 1.73B | Hybrid: short convolution, sliding-window and global attention | 256K |
| [LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B) | Jul 2026 | 2.7B | [LFM2 short-convolution](glossary.md#g-lfm2) hybrid, 30 layers | 128K |

**LFM2.5-2.6B** is built for on-device inference: the fastest decoder and smallest resident model among the previously measured set, fitting its whole 128K window without quantizing the cache. Most layers are gated short convolutions rather than attention. It scores 0.000 on MRCR.

**LFM3-1.7B**, Q4_K_M, measured 192.0 ± 11.5 pp512 and 50.1 ± 1.7 tg128 tok/s on the Radeon (three repetitions, llama.cpp `821a0ad27`, flash attention on). These are near-empty-context microbenchmarks, not sustained serving. Its 1.10 GB GGUF is smaller than LFM2.5. At 4K f16 context, llama.cpp reported 1,040.82 MiB of GPU model buffers and 1,227.86 MiB total model, KV and compute buffers. In LocalAI it answered 20 + 34 correctly, but used 76 output tokens including reasoning; a 32-token cap returned empty visible content. The 8K [profile](localai-models/lfm3-1.7b.yaml) is a starting point, not a maximum. On MATH-500 it scored 66/100; 33 answers were unparsed, and 66 of the 67 parsed answers were correct. IFBench scored 0.15 strict and 0.17 loose over 100 prompts. GPQA Diamond scored 27/100, with 48 unparsed responses, all reaching the 3,072-token output limit; this is not a reliable capability estimate. On the existing 28-item MMLU-Pro sample it scored 4/28 (0.14), but 15 answers were unparsed and counted as wrong; the short answer budget and reasoning make this a poor capability estimate. A separate rerun on the same 28 questions with 8K context and a 4,096-token output budget scored 10/28 (0.36), with five unparsed; 14 responses hit the output limit. Its settings differ, so it does not replace the comparison-table score. On BFCL-V4 single-turn AST, the existing local structural checker scored 68/80 (0.85), with no HTTP failures; this does not test tool execution or multi-turn use. The 24-case custom tool set scored 23/24, including three of four no-call cases. These samples used the existing 4K-context protocol, Q4_K_M, temperature zero and thinking disabled via the chat template. The reduced-context retrieval tests scored 0/3 on LongBench and 0.000 on both MRCR cases; neither MRCR response had the required prefix. A full-window retrieval test has not been run. Liquid AI advises against agentic coding and complex multi-step reasoning for this size.

Licence is **LFM Open License v1.0**, not Apache-2.0 — the only custom terms in the set. Liquid AI also publishes [Pipette](glossary.md#g-pipette), whose datasets this page reuses.

### Microsoft — Phi

| Model | Released | Parameters | Architecture | Trained context |
|---|---|---|---|---|
| [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | Feb 2025 | 3.8B | Dense GQA, 32 layers | 128K |

The oldest model in the set, MIT-licensed. Competitive on MATH-500 and MMLU-Pro, and with Nanbeige4.3-3B one of two models to score above zero on LongBench (0.333). Tightest fit at 3.04 GB. On this stack it answers tool prompts in prose rather than emitting `tool_calls`, which rules it out of agent loops.

### Nanbeige

| Model | Released | Parameters | Architecture | Trained context |
|---|---|---|---|---|
| [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | Dec 2026 | 4.17B total, ~3B non-embedding | Looped dense GQA: 22 layers run twice (`num_loops = 2`), 166K-token vocabulary | 512K |

Apache-2.0, fine-tuned from Nanbeige4.2-3B; the [official GGUFs](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) were used. Running every layer twice gives it the per-token compute of a much larger model on the weights of a 3B one, and llama.cpp reports 44 layers. Two costs follow on this card: the slowest decoder in the set, and the heaviest KV cache (176 KiB/token at f16, since each looped pass keeps its own cache).

**Nanbeige4.3-3B**, Q4_K_M, measured 45.2 ± 0.0 pp512 and 24.7 ± 0.0 tg128 tok/s on the Radeon, cooled (three repetitions, llama.cpp `821a0ad27`, flash attention on). A first run taken hot — GPU at 75 °C, thermal level 86 — measured 39.4 and 15.2; sustained serving at 4K held 23.4–24.4 tok/s. At 4K f16 context, llama.cpp reported 2,261 MiB of GPU model buffers and 3,147 MiB total with KV and compute buffers. It leads the set on MMLU-Pro (17/28, one unparsed) and GPQA Diamond (57/100, none unparsed), scored 75/100 on MATH-500 with 6 unparsed, 0.15 strict and 0.18 loose on IFBench, 63/80 (0.79) on BFCL AST and 22/24 on the custom tool set, with real `tool_calls` and no template override. All with thinking disabled through the chat template. Long-context results, at 24K rather than 32K, are under [Long-context retrieval](#long-context-retrieval): LongBench 1/3 and MRCR 0.038. Thinking is on by default and its `[Start thinking]` preamble used the whole 32-token budget on two of four short-answer battery checks, on both CPU and GPU, as with LFM3. The vendor's Q4_K_M was quantization-aware trained against a q5_1 KV cache; this protocol used f16 at 4K and q4_0 for long context, and q5_1 was not tested.

### Hugging Face — SmolLM

| Model | Released | Parameters | Architecture | Trained context |
|---|---|---|---|---|
| [SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | Jul 2025 | 3.1B | Dense, 36 layers | 64K (128K with YaRN) |

Fully open: weights, data recipe and training details published. Strong on MATH-500 (0.74), but the shortest context window in the set, the weakest instruction-following scores, and the same missing `tool_calls` problem as Phi-4-mini.

## Speed and fit

All [Q4_K_M](glossary.md#g-quant), `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 3`, one process per model, cooled between models.

| Model | Maker | [Architecture](glossary.md#g-arch) | [pp512](glossary.md#g-pp512) tok/s | [tg128](glossary.md#g-pp512) tok/s | VRAM |
|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | Alibaba | dense [GQA](glossary.md#g-arch) | 59.4 ± 0.6 | 40.5 ± 0.1 | 2.82 GB, heaviest [KV cache](glossary.md#g-kv) (144 KiB/token) |
| Qwen3.5-4B | Alibaba | [Gated DeltaNet](glossary.md#g-gdn) | 59.5 ± 0.6 | 33.6 ± 0.1 | 3.05 GB |
| Gemma-4-E2B | Google | gemma4 [PLE](glossary.md#g-arch) | 148.8 ± 0.5 | 53.1 ± 0.1 | 1.45 GB weights, 1.65 GB resident at 4K context (the embedding table stays in host RAM) |
| Gemma-4-E4B | Google | gemma4 [PLE](glossary.md#g-arch) | 60.8 ± 8.7 | 32.3 ± 0.1 | 3.21 GB resident at 4K context |
| Granite-4.0-H-Micro | IBM | [Mamba-2](glossary.md#g-ssm) hybrid | 83.6 ± 17.1 | 34.9 ± 11.2 | 1.95 GB |
| Granite-4.1-3B | IBM | dense | 78.9 ± 15.2 | 46.1 ± 0.1 | 2.24 GB, KV-bound |
| Granite-4.2-3B | IBM | dense [GQA](glossary.md#g-arch) | 76.1 ± 12.2 | 40.2 ± 10.4 | 2.48 GB |
| LFM2.5-2.6B | Liquid AI | [LFM2 hybrid](glossary.md#g-lfm2) (short convolution) | 122.3 ± 0.1 | **58.3 ± 0.1** | 1.84 GB |
| LFM3-1.7B | Liquid AI | short convolution and attention hybrid | **192.0 ± 11.5** | 50.1 ± 1.7 | 1,040.82 MiB GPU model buffers; 1,227.86 MiB including 4K f16 KV and compute buffers, loader-reported |
| Phi-4-mini | Microsoft | dense [GQA](glossary.md#g-arch) | 75.2 ± 13.1 | 42.0 ± 0.1 | 3.04 GB — tightest fit here |
| Nanbeige4.3-3B | Nanbeige | looped dense GQA (22 layers × 2) | 45.2 ± 0.0 | 24.7 ± 0.0 | 2,261 MiB GPU model buffers; 3,147 MiB including 4K f16 KV and compute buffers, loader-reported |
| SmolLM3-3B | Hugging Face | dense | 93.6 ± 14.6 | 51.2 ± 0.1 | 2.28 GB |

Nanbeige4.3-3B is the slowest row on both columns: every token passes through its 22 layers twice. Its row was measured after a cool-down; a run taken hot read 39.4 and 15.2.

Every model loads on the Vulkan build with no source changes. LFM3 passed the coherence check, but its short-answer battery exhausted its token budget before final answers; see [Capability scores](#capability-scores).

Read these as a floor: the GPU idles at 10 MHz, so a cold `tg128` partly measures the clock ramp. Treat gaps under about 20% as noise, especially on rows with large error bars, and prefer a [sustained serving measurement](benchmarking.md#sustained-serving-throughput) for expected throughput.

## Context ceilings

Architecture, not parameter count, decides how much context fits. The maximum is the largest window that fits before [spilling to the CPU](glossary.md#g-spill). The f16 column is computed from each model's [KV cache](glossary.md#g-kv) geometry against the 4278 MB usable; the q4_0 column is **measured**, by loading each model at descending context sizes and watching for the throughput collapse that marks a spill. Ready-to-use configs at these sizes are in [localai-models](localai-models/README.md#maximum-context-measured).

| Model | Maker | [Architecture](glossary.md#g-arch) (attention layers) | KV f16 per token | Max context, f16 KV | Max context, q4_0 KV | Trained for |
|---|---|---|---|---|---|---|
| Qwen3-4B-2507 | Alibaba | dense GQA (36/36) | 144 KiB | ~10K | **24K (measured)** | 256K |
| Qwen3.5-4B | Alibaba | [Gated DeltaNet](glossary.md#g-gdn) hybrid (~8/32) | 32 KiB | ~37K | **96K (measured)** | 256K |
| Gemma-4-E2B | Google | gemma4 [iSWA](glossary.md#g-arch) (35 layers, 512-token window on most) | 6 KiB | **128K (capped, measured)** | 128K (capped, measured) | 128K |
| Gemma-4-E4B | Google | gemma4 iSWA (42 layers) | 16 KiB | **64K (measured)** † | 128K allocates, **64K usable** ‡ | 128K |
| Granite-4.0-H-Micro | IBM | [Mamba-2](glossary.md#g-ssm) hybrid (4/40) | 8 KiB | **~128K (capped)** | 128K (capped, measured) | 128K |
| Granite-4.2-3B | IBM | dense GQA (40/40) | 80 KiB | ~27K | **64K (measured)** | 128K |
| LFM2.5-2.6B | Liquid AI | [short convolution](glossary.md#g-lfm2) hybrid (8/30) | 16 KiB | **~128K (capped)** | 128K (capped, measured) | 128K |
| LFM3-1.7B | Liquid AI | short convolution and attention hybrid (11/24) | ~12 KiB †† | **at least 128K**; 256K spilled | **256K allocated** †† | 256K |
| Phi-4-mini | Microsoft | dense GQA (32/32) | 128 KiB | ~14K | **56K (measured)** | 128K |
| SmolLM3-3B | Hugging Face | dense [GQA](glossary.md#g-arch) (36/36) | 72 KiB | ~32K | 64K (capped, measured) | 64K |
| Nanbeige4.3-3B | Nanbeige | looped dense GQA (44/44 passes) | 176 KiB | **4K (measured)**; 8K spilled | 32K allocates, **24K usable** ‡‡‡ | 512K |

**†† LFM3:** The loader-reported f16 KV growth is about 12 KiB/token between 32K and 128K in this configuration. With a short prompt and f16 KV, 128K generated at 67.0 tok/s but 256K fell to 1.1 tok/s; intermediate sizes were not swept. With q4_0 KV, 256K allocated and generated at 66.0 tok/s against 64.3 at 4K. These are allocation checks, not evidence that real 256K prompts are usable or retrievable. Its 8K LocalAI profile remains a conservative starting setting. A dash elsewhere means not measured or computed.

**‡‡‡ Nanbeige4.3-3B:** the heaviest cache in the set, because both passes through each layer keep their own KV. Loader-reported totals: 3,147 MiB at 4K f16 (24.8 tok/s) and 3,859 MiB at 8K f16, which collapsed to 0.8 tok/s. With q4_0 KV, 16K (3,259 MiB) and 32K (4,083 MiB) both generated at 24.0 tok/s from a short prompt, and 64K collapsed to 0.7. The 32K figure did not hold under load: a 32K q4_0 server lost the device (`vk::DeviceLostError`) on the third 12–13K-token LongBench prompt. At 24K the same prompts completed. Its [profile](localai-models/nanbeige4.3-3b.yaml) uses 24K.

"Capped" means the model's *trained* context runs out before the VRAM does. Context windows follow each vendor's wording, which is binary: 128K is 131,072 tokens, 256K is 262,144, 64K is 65,536. The computed maxima in the other columns are decimal approximations, so a row can read "~128K (capped)" against a 128K trained window.

Granite-4.0-H-Micro and LFM2.5 hold their whole trained window: Granite-4.0-H-Micro's cache grows at 8 KiB/token and LFM2.5's at 16 KiB, so VRAM is never the limit. The dense models are VRAM-bound — Qwen3-4B-2507 reaches about 10K at f16, and a [quantized cache](llama.cpp.md#kv-cache-precision) lifts it to 24K.

Measurement matters here because the geometry alone misleads in both directions. Arithmetic over the cache puts Qwen3.5-4B at ~128K and Granite-4.2-3B at ~95K, but both spill well below that once the compute buffer is accounted for; Phi-4-mini goes the other way, holding 56K against a computed ~49K. The spill is sharp rather than gradual — one step past the ceiling, generation drops from roughly 40 tok/s to under 1.5 — so the boundary is unambiguous, and there is no useful headroom just above it.

The two Gemma rows are **measured**, not computed: Gemma-4 uses interleaved sliding-window attention (`n_swa = 512`) and several layers hold no KV cache at all, so the per-layer arithmetic behind the other rows does not describe it. The figures come from llama.cpp's own loader accounting (`-v`), at ctx 32K and 128K:

| | GPU weights | KV at 32K | KV at 128K | GPU total at 128K | Host-RAM embeddings |
|---|---|---|---|---|---|
| Gemma-4-E2B | 1408 MiB | 204 MiB | 780 MiB | **2188 MiB — fits** | 1756 MiB |
| Gemma-4-E4B | 2884 MiB | 552 MiB | 2088 MiB | 4972 MiB — over budget | 2208 MiB |

E2B holds its entire trained window at f16, so quantizing its cache is optional. E4B fits 64K at f16 (2884 + 1064 = 3948 MiB) but not 128K; at q4_0 its whole window fits in about 3572 MiB.

**‡** The 128K figure is an *allocation* ceiling, found by generating from a one-token prompt. Under a real load it does not hold: with a 9,650-token prompt, generation runs at 22.1 tok/s at 64K but 4.5 tok/s at 128K, and a 43K-token prompt crashed the backend. Treat every wide figure in this column as provisional until tested with a full prompt; only Gemma-4-E4B and Nanbeige4.3-3B (‡‡‡) have had that second test.

**†** Two measurement traps: a large CPU weight buffer is normal for these models rather than a spill — both keep a [per-layer embedding table](glossary.md#g-arch) in host RAM by design (1756 MiB for E2B, 2208 MiB for E4B), constant as context grows, so the VRAM column understates their total footprint; and [`ioreg`](glossary.md#g-ioreg) undercounts reserved cache, reporting less in use at 128K than at 32K because a one-token warm-up never touches most of the allocation. Use residency to confirm a model is on the GPU, and the loader log to confirm a context fits.

## Capability scores

Over `llama-server`'s OpenAI endpoint at temperature 0, thinking disabled, reasoning output excluded from grading. All Q4_K_M.

> **These are relative rankings on this hardware under one protocol. They are not comparable to published leaderboard numbers** — the sample sizes are small, and the quantization, subset and prompt format all differ from published runs. Protocols are in [benchmarking.md](benchmarking.md#capability-benchmarks).

The colour-coded view of this table is in [At a glance](#ranking-across-every-benchmark).

| Model | Maker | [MATH-500](glossary.md#g-math500) | [IFBench](glossary.md#g-ifbench) strict / loose | [MMLU-Pro](glossary.md#g-mmlu) | [GPQA-D](glossary.md#g-gpqa) | [BFCL AST](glossary.md#g-bfcl) |
|---|---|---|---|---|---|---|
| Qwen3-4B-2507 | Alibaba | 0.75 | 0.21 / 0.23 | 0.43 | 0.37 § | **0.88** |
| Qwen3.5-4B | Alibaba | **0.81** | **0.26** / 0.27 | 0.46 | 0.56 | 0.75 |
| Gemma-4-E2B | Google | 0.29 ¶ | 0.24 / 0.29 | 0.43 | 0.44 | 0.84 |
| Gemma-4-E4B | Google | 0.15 ¶ | 0.24 / **0.32** | 0.54 | 0.49 | 0.85 |
| Granite-4.0-H-Micro | IBM | 0.63 | 0.19 / 0.20 | 0.39 | 0.26 | 0.86 |
| Granite-4.2-3B | IBM | 0.62 | 0.19 / 0.24 | 0.29 | 0.22 § | 0.65 |
| LFM2.5-2.6B | Liquid AI | 0.68 | 0.23 / 0.23 | 0.14 † | 0.22 § | 0.69 |
| LFM3-1.7B | Liquid AI | 0.66 ‡‡ | 0.15 / 0.17 | 0.14 †† | 0.27 § | 0.85 |
| Phi-4-mini | Microsoft | 0.67 | 0.10 / 0.13 | 0.39 | 0.30 | n/a ‡ |
| SmolLM3-3B | Hugging Face | 0.74 | 0.08 / 0.11 | 0.29 | 0.29 | n/a ‡ |
| Nanbeige4.3-3B | Nanbeige | 0.75 | 0.15 / 0.18 | **0.61** | **0.57** | 0.79 |
| *frontier reference* | — | *~0.98* ᵍ | *~0.83* ᵉ | *~0.90* ᵇ | *~0.955* ᶠ | *~0.78* ᵃ |

A dash means not measured. Sample sizes: n=100 for MATH-500, IFBench and GPQA-Diamond; n=28 (stratified) for MMLU-Pro; n=80 for BFCL AST.

Nanbeige4.3-3B takes MMLU-Pro (0.61) and GPQA-Diamond (0.57), both with at most one unparsed answer, and ties Qwen3-4B-2507 on MATH-500 (0.75). It is also the slowest decoder here (24.7 tg128) and the tightest on context; see [Context ceilings](#context-ceilings).

Gemma-4-E4B is second on MMLU-Pro (0.54), with the best IFBench loose score (0.32) and 0.85 on BFCL. It is the slowest decoder of the original set (32.3 tg128) and the second-largest resident (3.21 GB).

Gemma-4-E2B is second on IFBench, MMLU-Pro and GPQA-Diamond and third on BFCL (0.84, plus 23/24 on the custom tool set including negative cases), at 1.65 GB resident and the 148.8 pp512 prefill.

Both Gemma rows have the lowest unparsed rates in the GPQA column — 0 and 5 of 100, against 23 and 40 for the two Qwen models — so they understate the gap rather than flatter it. Read their MATH-500 scores with the ¶ caveat below.

**How to read it.** Every column is accuracy from 0 to 1. MATH-500 is graded by symbolic equivalence. IFBench strict is the fraction of prompts where *every* verifiable instruction was met; loose tolerates markdown and stray boundary lines. MMLU-Pro is 10-option reasoning (chance floor 0.1); GPQA-Diamond is 4-option graduate science (chance floor 0.25); BFCL AST is single-turn tool-call correctness. The frontier reference row gives scale only — those are published full-benchmark scores from each vendor's own harness, not a target this hardware was measured against.

**Caveats are measurement artifacts, not model verdicts:**

- **‡‡ LFM3-1.7B’s MATH-500** scored 66/100; 33 answers were unparsed and scored as wrong, while 66/67 parsed answers passed. This measures the format as well as mathematical ability.
- **†† LFM3-1.7B’s MMLU-Pro score is not a reliable capability estimate.** It answered 4 of 28 correctly; 15 responses were unparsed and scored as wrong. The 1,024-token output limit and reasoning behavior can prevent the final answer from being graded. With 8K context and a 4,096-token output budget on the same 28 items, the diagnostic rerun scored 10/28 (0.36), with five unparsed and 14 length-limited responses; those settings differ from the table protocol. BFCL scored 68/80 with no HTTP errors.

- **† LFM2.5's MMLU-Pro score of 0.14** is depressed by the answer-token budget. With its reasoning preamble, it often doesn't reach the required `The answer is (X)` before the cap, and scores 0 on those items. Read it as *not measured well here*; its MATH and IFBench scores are mid-pack.
- **‡ Phi-4-mini and SmolLM3 show "n/a" for BFCL.** Both answer tool prompts *in prose* and emit no parseable `tool_calls` through llama.cpp's `--jinja` path on this build. That's a chat-template gap on this stack, likely fixable with a `--chat-template` override or a newer build, not an absence of tool-calling ability. Recorded as n/a rather than 0 so it isn't averaged in.
- **¶ Gemma-4-E2B's MATH-500 0.29 measures one formatting convention, not arithmetic.** It emitted a parseable `\boxed{}` on only **33 of 100** items — against 98/100 for Granite-4.0-H-Micro — and was **correct on 29 of those 33 (88%)**. The other 67 score 0 under the convention that an unparseable answer is wrong. This is specific to MATH's LaTeX `\boxed{}` requirement rather than a general formatting weakness: on GPQA-Diamond, which wants `The answer is (X)`, the same model produced a graded answer on **100 of 100** items. It is a family trait — E4B formatted 17 of 100 and the QAT build 17 of 100, each right on 82-88% of what it did format. Whatever the true maths ability of these models is, this column does not measure it.
- **§ GPQA is understated for these rows** by a high unparsed rate: the answer letter had to be recovered from the reasoning channel, and these models often emitted no graded A–D (LFM3 48%, LFM2.5 57%, Granite-4.2 60%, Qwen3-2507 40% unparsed), scoring 0 there. The score depends on how the unparsed cases would have been answered; their underlying accuracy is unknown.

Qwen3.5-4B leads MATH-500, with Nanbeige4.3-3B, Qwen3-4B-2507 and SmolLM3-3B close behind. Instruction-following is the class-wide weakness: the best IFBench strict score here is 0.26 against a frontier of about 0.83. Tool calling splits into models that emit OpenAI `tool_calls` on this stack and two that do not. Above the 0.25 GPQA chance floor: Nanbeige4.3-3B (0.57), Qwen3.5-4B (0.56), Gemma-4-E4B (0.49), Gemma-4-E2B (0.44), Qwen3-4B-2507 (0.37). Thinking is disabled for a like-for-like comparison; enabling it would raise the maths, MMLU and GPQA columns for the reasoning-capable models at a large throughput cost.

**Coherence.** LFM3 passed the 200-token repetition check on both CPU and GPU (four-gram ratio 0.01), but failed all four short-answer checks on both paths: their 32-token budget ended in the reasoning preamble. This is not a GPU/CPU correctness comparison of final answers; the separate longer-budget LocalAI arithmetic smoke test returned 54. Nanbeige4.3-3B passed the repetition check on both paths (ratio 0.01) and two of the four short-answer checks; the other two ended inside its `[Start thinking]` preamble, and its GPU outputs match the CPU ones nearly word for word. The models in the original battery clear the [correctness battery](benchmarking.md#text-correctness-battery)'s repetition check (ratio ≈ 0.01). Gemma-4-E4B passes the battery outright; the two E2B builds answer correctly behind a `[Start thinking]` preamble that defeats the exact-match scorer. A non-trivial score on any of these benchmarks is itself evidence the output is coherent rather than [NaN](glossary.md#g-nan) garbage.

Long-context results are in [the section below](#long-context-retrieval).

ᵃ Claude Opus 4.5 (FC), overall BFCL-V4 — [Gorilla leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html), 2026. Our column is the single-turn AST subset only. ᵇ Qwen3.7 Max, full MMLU-Pro — [llm-stats](https://llm-stats.com/benchmarks/mmlu-pro), 2026. ᵉ Grok 4.3 (medium), IFBench — [Artificial Analysis](https://artificialanalysis.ai/evaluations/ifbench). ᶠ Gemini 3.1 Pro tier, GPQA Diamond — [Artificial Analysis](https://artificialanalysis.ai/evaluations/gpqa-diamond), 2026. ᵍ Frontier tier, MATH-500 — near-saturated at about 0.98; no single canonical leaderboard.

Leaderboards move. Re-check these before quoting them.

## Long-context retrieval

[LongBench-v2](glossary.md#g-longbench) (4-choice questions over ~12–13K-token documents, n=3) and [MRCR](glossary.md#g-mrcr) (reproduce one specific earlier message from a ~19K-token conversation, n=2), served at ctx 32768. Time to response is reported alongside the score; on this card it is the binding constraint.

| Model | Maker | [MRCR](glossary.md#g-mrcr) | MRCR s/item | [LongBench](glossary.md#g-longbench) | LB s/item | KV |
|---|---|---|---|---|---|---|
| Qwen3-4B-Instruct-2507 | Alibaba | 0.468 | 1263 | 0.000 | 376 | q4_0 |
| Qwen3.5-4B | Alibaba | 0.000 | 789 | 0.000 | 1032 | f16 |
| Gemma-4-E2B | Google | 0.113 | 287 | 0.000 | 168 | q4_0 |
| **Gemma-4-E4B** | Google | **1.000** | 476 | 0.000 | 293 | q4_0 |
| Granite-4.0-H-Micro | IBM | 0.014 | 231 | 0.000 | 140 | f16 |
| Granite-4.2-3B | IBM | 0.000 | 462 | 0.000 | 299 | q4_0 |
| LFM2.5-2.6B | Liquid AI | 0.000 | 199 | 0.000 | 141 | f16 |
| LFM3-1.7B | Liquid AI | 0.000 | 148 | 0.000 | 96 | q4_0 |
| Phi-4-mini | Microsoft | 0.103 | 536 | **0.333** | 291 | q4_0 |
| SmolLM3-3B | Hugging Face | 0.034 | 447 | 0.000 | 267 | q4_0 |
| Nanbeige4.3-3B | Nanbeige | 0.038 | 1349 | **0.333** | 634 | q4_0, 24K ‖ |

**‖ Nanbeige4.3-3B** could not run at the protocol's 32K. Its 32K q4_0 server lost the device (`vk::DeviceLostError`) at 13,331 tokens into the third LongBench prompt, and a 24K server lost it at 16,409 tokens into the first MRCR prompt. Both failures came deep in prefill, where throughput had fallen to about 17 tok/s, so one default 512-token batch took about 30 s on the GPU. LongBench was therefore run at 24K with the default batch, and MRCR at 24K with `-b 128 -ub 128`, which completed both 19K-token items. Thinking was disabled, as in the capability runs. Both MRCR responses began with the required prefix, so its 0.038 is a recall failure, not a format one. Its LongBench run answered 1 of 3 correctly, with 0 unparsed. It is also the slowest row: 1,349 s per MRCR item.

LFM3 scored 0.000 on both MRCR cases because neither response began with the required prefix. Its three LongBench responses were all parsed as A by the existing first-letter extractor and scored 0/3. The extractor searches both reasoning and content for the first standalone A–D, so it may pick a letter in reasoning rather than the final answer; treat this tiny sample cautiously.

Gemma-4-E4B reproduced both target messages verbatim, prefix included, at about 8 minutes per request. Nothing else scores above 0.47. Nanbeige4.3-3B, the strongest short-prompt reasoner here, scores 0.038.

Retrieval quality mostly runs opposite to speed: LFM2.5 answers a 19K-token item in 199 s and scores 0.000, Qwen3-4B-2507 takes 1263 s and scores 0.468. Slowness does not buy recall on its own: Nanbeige4.3-3B takes 1,349 s and scores 0.038. Size client timeouts to the model rather than treating a slow request as hung.

Qwen3.5-4B leads every short-prompt bench here and is the worst at long context — 0.000 on MRCR without emitting the required prefix, and 1032 s per LongBench item, 7× Granite-4.0-H-Micro, because its [Gated DeltaNet](glossary.md#g-gdn) prefill is a sequential scan that MoltenVK executes slowly.

LongBench at n=3 does not discriminate: nine of eleven models score 0/3, Phi-4-mini and Nanbeige4.3-3B 1/3. Read it as evidence the runs complete; MRCR carries the signal at this sample size. Every LongBench answer was parsed, with 0 unparsed.

## Choosing a model for unattended work

For an agent loop, batch job or scheduled task, three properties matter more than speed:

1. **Correct tool calls, including declining to call.** A loop fails the moment it invents a function name or argument; negative cases matter more than positive ones.
2. **Survival.** A [`vk::DeviceLostError`](glossary.md#g-device-lost) or timeout ends the job with no output.
3. **Context growth.** Loops accumulate history, and architecture decides how fast the cache grows.

**Granite-4.0-H-Micro** has the best tool-calling behaviour measured here — 24/24 on the custom set including negative cases, 0.86 BFCL AST, tied with Qwen3-4B-2507's 0.88 — and its fixed-size recurrent state makes context growth nearly free in VRAM. Mid-pack on speed.

**LFM3-1.7B** is a small-footprint option with fast prefill (192 pp512), 0.85 BFCL and 23/24 custom tool cases. It scored 0.000 on the two MRCR cases; its wide q4_0 allocation does not establish long-history recall. **LFM2.5-2.6B** is the choice when decoder throughput dominates: fastest decoder in this set, a small footprint, cheap context growth, and proper `tool_calls`. It scores 0.000 on MRCR, so avoid it where the loop must recall a long history. **Qwen3-4B-Instruct-2507** leads tool calling and is a reasonable default for bounded context.

**Gemma-4-E2B** calls tools well (0.84 BFCL, 23/24 on the custom set), is second on instruction-following and MMLU-Pro, prefills at 148.8 pp512, and fits in 1.65 GB. LFM3 prefills faster at 192.0 pp512. **Gemma-4-E4B** trades speed for quality: second on MMLU-Pro (0.54), 0.49 on GPQA, MRCR 1.000, at 3.21 GB and 32 tok/s.

**Nanbeige4.3-3B** suits bounded, reasoning-heavy steps rather than long loops: best MMLU-Pro (0.61) and GPQA (0.57), 0.79 BFCL and 22/24 custom tool cases with real `tool_calls`. Against that, it decodes at 25 tok/s, holds 24K only with a q4_0 cache, scores 0.038 on MRCR, and lost the device twice on long prompts until its batch was cut to 128 tokens. Use its [profile](localai-models/nanbeige4.3-3b.yaml), which sets that batch.

Both follow a requested answer format inconsistently — near-perfect on GPQA's `The answer is (X)`, under a third of the time on MATH's `\boxed{}`. Test the exact output shape your loop parses before relying on either.

Avoid Phi-4-mini and SmolLM3-3B for tool-driven loops: they emit no parseable `tool_calls` on this stack and will silently never call a function. All are coherent and complete their runs; Nanbeige4.3-3B needs the smaller batch to do so on long prompts.

Configuration:

- **Serve, don't relaunch.** A resident [LocalAI](localai.md) or `llama-server` avoids per-task model load and keeps the GPU warm, which on this machine is faster.
- **Cap the context deliberately** from the [table above](#context-ceilings) and let the client truncate. Use `-fa on -ctk q4_0 -ctv q4_0` for more than f16 allows.
- **Supervise the process.** Device loss is unrecoverable in-process: run under `launchd` with a restart policy and retry idempotently.
- **Leave gaps between GPU jobs.** Continuous sweeps are the one reproducible device-loss trigger here.
- **Log [`ioreg`](glossary.md#g-ioreg) residency** with job output, so a silent fall back to CPU shows up as a 3× slowdown rather than a mystery.

Scope: this section rests on single-turn tool calling. Multi-turn state tracking and recovery after a failed call are measured in [Coding agents](#coding-agents), and are where these models are weakest; long-horizon planning is unmeasured.

## Coding agents

Which model to run under [OpenCode](opencode.md) on this card. The requirement: at least 30 tok/s generation where an agent actually works, good instruction following, and tool calls that work. Seven candidates were measured in November 2026 with the method of the companion [M2 Pro repository](https://github.com/maximosipov/macbook-pro-2023-m2-pro-32gb): HumanEval+ and scripted multi-turn tool scenarios over `llama-server`, then OpenCode end to end through LocalAI for the two finalists. Scripts: [`coding-eval.sh`](scripts/coding-eval.sh), [`humaneval.py`](scripts/humaneval.py), [`multiturn.py`](scripts/multiturn.py), [`opencode-e2e.py`](scripts/opencode-e2e.py).

**Gemma-4-E2B is the pick**, served as [`gemma-4-e2b-coding.yaml`](localai-models/gemma-4-e2b-coding.yaml): f16 KV, 64K context, thinking parsed out of `content`. In the head-to-head it passed all six OpenCode tasks against Granite-4.0-H-Micro's two, and 15 of 16 across all runs. It scored 18/20 on HumanEval+. It decodes at 39.6 tok/s with 12K tokens in context, and it has the best IFBench of the fast models.

### Speed where the agent works

OpenCode's opening prompt is about 11.5K tokens, so speed at an empty context overstates what an agent sees. `llama-bench -ngl 99 -fa 1 -p 512 -n 128 -r 2`, at depth 0 and at depth 12288:

| Model | pp512 @0 | tg128 @0 | pp512 @12K, q4_0 KV | tg128 @12K, q4_0 KV | pp512 @12K, f16 KV | tg128 @12K, f16 KV |
|---|---|---|---|---|---|---|
| Gemma-4-E2B | 444.9 | 49.1 | 123.8 | 22.6 | 143.8 | **39.6** |
| Granite-4.0-H-Micro | 83.1 | 41.9 | 85.5 | 38.3 | 77.2 | 39.0 |
| LFM2.5-2.6B | 122.2 | 56.8 | 96.7 | **45.8** | — | — |
| Qwen3.5-4B | 60.4 | 33.2 | 50.9 | 25.9 | 62.8 | 29.2 |
| Gemma-4-E4B | 119.3 | 30.7 | 72.3 | 24.4 | 63.7 | 4.6, spills |
| Granite-4.2-3B | 77.8 | 43.9 | 42.6 | 17.1 | — | — |
| Qwen3-4B-Instruct-2507 | 58.3 | 38.4 | 19.0 | 14.2 | — | — |

The KV cache type matters more at depth than anywhere else in this repository. A q4_0 cache costs about 4% at an empty context ([Speed and fit](#speed-and-fit)), but **at 12K it nearly halves Gemma-4-E2B's decode**: 22.6 tok/s against 39.6 with f16. The hybrids barely notice. Granite's Mamba-2 state and LFM2.5's convolutions keep few attention layers, so they lose little at depth with either cache type. Gemma-4-E4B cannot take the f16 cache at 12K; it spills to host RAM and drops to 4.6 tok/s.

Only three models clear 30 tok/s at depth: Gemma-4-E2B with f16 KV, Granite-4.0-H-Micro and LFM2.5-2.6B.

### Code and multi-turn tools

Thinking off, temperature 0, `llama-server --jinja`, 8K context. HumanEval+ is 20 problems: every eighth, with HumanEval/32 excluded for a broken test. Each solution must pass EvalPlus's extended tests, run under `sandbox-exec`. Multi-turn is 8 scripted conversations against tools with fixed replies, errors included. Each scenario passes or fails as a whole.

| Model | HumanEval+ | Multi-turn tools | Failed scenarios | [IFBench](glossary.md#g-ifbench) strict | [BFCL](glossary.md#g-bfcl) |
|---|---|---|---|---|---|
| Gemma-4-E4B | **19/20** | 4/8 | recover after error, retry transient, two-step arithmetic, refuse invalid input | 0.24 | 0.85 |
| Gemma-4-E2B | 18/20 | 4/8 | recover after error, retry transient, two-step arithmetic, refuse invalid input | 0.24 | 0.84 |
| Qwen3-4B-Instruct-2507 | 17/20 | 5/8 | recover after error, chain a result, two-step arithmetic | 0.21 | **0.88** |
| Qwen3.5-4B | 17/20 | 6/8 | retry transient, two-step arithmetic | **0.26** | 0.75 |
| Granite-4.2-3B | 17/20, 1 unparsed | **7/8** | recover after error | 0.19 | 0.65 |
| Granite-4.0-H-Micro | 16/20 | 6/8 | chain a result, two-step arithmetic | 0.19 | 0.86 |
| LFM2.5-2.6B | 15/20 | 6/8 | two-step arithmetic, decline when no tool fits | 0.23 | 0.69 |

IFBench and BFCL are from [Capability scores](#capability-scores). The two Gemma models fail the same four scenarios, all about what to do after a tool reply: retrying, correcting, or refusing to guess. Read the 4/8 as a ceiling on how much these two recover by themselves, and keep agent tasks short.

### OpenCode end to end

The two fast finalists with usable tool calling, each served by LocalAI and driven by `opencode run`, three runs per task, each in a fresh project:

- **Task A**: `calc.py`'s `add` returns `a - b`; fix it. Passes if the file reads `a + b`.
- **Task B**: run a failing `test_stats.py`, fix `median` for even-length lists in `stats.py` without touching the test, and rerun. Passes if the test exits 0 and is byte-identical.

| Model | Task A | Task B | What went wrong |
|---|---|---|---|
| **Gemma-4-E2B** (f16 KV, 64K) | **3/3** | **3/3** | Nothing. Every B run read the failure, rewrote `median` correctly and reran the test to `ok`. Ten later runs of the same tasks passed 9: one B run fixed even lengths, broke odd ones, and stopped ([opencode.md](opencode.md#verified)) |
| Granite-4.0-H-Micro (64K) | 2/3 | 0/3 | One A run invented `/path/to/calc.py`, which OpenCode rejected. Every B run ran the test, ran `stats.py`, and replied DONE without editing anything |

Granite's tool calls are the most reliable measured here in single turns (24/24 on the custom set), but in OpenCode it stops after looking. Gemma-4-E2B acts on what it reads.

LFM2.5-2.6B also clears the speed bar but was not taken to the end-to-end stage. It has the weakest HumanEval+ and BFCL here, and Liquid AI does not recommend its small models for agentic coding.

Latency through LocalAI, and why the first turn of a session is slow on this backend, are in [opencode.md](opencode.md#verified).

## Decision models

[System One](glossary.md#g-system-one) decision models (Jev, Jeva-4B, Kev, SemIf) return a probability over declared options instead of generating text, so a routing or classification step can never return unparseable output. They have a [chapter of their own](decision-models.md), measured on the JevBench public split.

The short version: **Jeva-4B is the most accurate** (0.87 overall, 0.75 on hard items), but it runs only on the CPU in fp32. **Kev-0.8B is the router**: 0.6 s per decision on the CPU and well calibrated, leaving the GPU to the worker model. d1-2B scores 0.797 using five GPU layers and the rest on CPU; among complete fully GPU-offloaded runs, Qwen3.5-4B read through option logprobs scores 0.79. Further questions about a state already in the cache take 1–7 s, against 22–59 s for a new one.

## Image models

| Model | Load options | VRAM | s/step | Use for |
|---|---|---|---|---|
| SD-Turbo | `--type q8_0` | 2049 MB | ~1.7 | Iterating. A 4-step image takes about 7 s of compute. |
| SD 1.5 | fp16 | 2035 MB | ~3.4 | The [LoRA and ControlNet](glossary.md#g-lora) ecosystem, at 20 steps |
| SDXL-Turbo | `--type q8_0 --vae-on-cpu` | 3836 MB | ~9.3 | Final images. Tight against the 4278 MB usable. |

[CLIP](glossary.md#g-clip) prompt adherence over six prompts is tied — SD-Turbo 33.84, SD 1.5 34.08, SDXL-Turbo 34.20 — though individual prompts differ by up to 10 points. SD-Turbo is 2× faster per image.

### The same six prompts on all three models

Fixed seed (42), 512×512, one run per model. The number under each image is its [CLIP score](glossary.md#g-clip); **bold** wins the row.

| Prompt | SD-Turbo · 30–43 s | SD 1.5 · 73–77 s | SDXL-Turbo · 63–69 s |
|---|---|---|---|
| *astronaut riding a horse on the moon, detailed photograph* | <img src="images/t2i/sd-turbo-01.jpg" width="200" alt="SD-Turbo: astronaut riding a horse on the moon"><br>**40.56** | <img src="images/t2i/sd-1.5-01.jpg" width="200" alt="SD 1.5: astronaut riding a horse on the moon"><br>30.78 | <img src="images/t2i/sdxl-turbo-01.jpg" width="200" alt="SDXL-Turbo: astronaut riding a horse on the moon"><br>30.54 |
| *a cozy bookstore cafe interior, warm light, rain on the window, cinematic* | <img src="images/t2i/sd-turbo-02.jpg" width="200" alt="SD-Turbo: a cozy bookstore cafe interior"><br>27.88 | <img src="images/t2i/sd-1.5-02.jpg" width="200" alt="SD 1.5: a cozy bookstore cafe interior"><br>**32.99** | <img src="images/t2i/sdxl-turbo-02.jpg" width="200" alt="SDXL-Turbo: a cozy bookstore cafe interior"><br>32.44 |
| *close-up portrait of an elderly fisherman, weathered face, natural light* | <img src="images/t2i/sd-turbo-03.jpg" width="200" alt="SD-Turbo: close-up portrait of an elderly fisherman"><br>33.01 | <img src="images/t2i/sd-1.5-03.jpg" width="200" alt="SD 1.5: close-up portrait of an elderly fisherman"><br>**39.19** | <img src="images/t2i/sdxl-turbo-03.jpg" width="200" alt="SDXL-Turbo: close-up portrait of an elderly fisherman"><br>37.31 |
| *a red fox sitting in a snowy forest at dawn, sharp focus* | <img src="images/t2i/sd-turbo-04.jpg" width="200" alt="SD-Turbo: a red fox in a snowy forest at dawn"><br>33.31 | <img src="images/t2i/sd-1.5-04.jpg" width="200" alt="SD 1.5: a red fox in a snowy forest at dawn"><br>31.81 | <img src="images/t2i/sdxl-turbo-04.jpg" width="200" alt="SDXL-Turbo: a red fox in a snowy forest at dawn"><br>**35.17** |
| *a bowl of ramen with steam rising, food photography, top-down* | <img src="images/t2i/sd-turbo-05.jpg" width="200" alt="SD-Turbo: a bowl of ramen, top-down"><br>33.82 | <img src="images/t2i/sd-1.5-05.jpg" width="200" alt="SD 1.5: a bowl of ramen, top-down"><br>34.69 | <img src="images/t2i/sdxl-turbo-05.jpg" width="200" alt="SDXL-Turbo: a bowl of ramen, top-down"><br>**35.78** |
| *a futuristic city skyline at sunset, flying cars, concept art* | <img src="images/t2i/sd-turbo-06.jpg" width="200" alt="SD-Turbo: a futuristic city skyline at sunset"><br>34.49 | <img src="images/t2i/sd-1.5-06.jpg" width="200" alt="SD 1.5: a futuristic city skyline at sunset"><br>**35.04** | <img src="images/t2i/sdxl-turbo-06.jpg" width="200" alt="SDXL-Turbo: a futuristic city skyline at sunset"><br>33.96 |
| **mean** | 33.84 | 34.08 | **34.20** |

**Look at the first row before trusting the means.** The prompt asks for an astronaut *riding a horse*; SD-Turbo draws the horse, SDXL-Turbo omits it and renders an astronaut standing on the moon. That single prompt is the largest gap in the set (40.56 against 30.54) and it is the "drops prompt detail at 4 steps and cfg 1" behaviour in action. Averaged over six prompts it disappears entirely.

The per-prompt scores, the CLIP protocol and the command lines are in [stable-diffusion.cpp.md](stable-diffusion.cpp.md#image-quality).

Vision models run through [ollama](ollama.md#performance): Qwen3-VL-4B holds about 32 tok/s with `OLLAMA_IMAGE_MIN_TOKENS=512`, against 8–15 tok/s and decaying at the default 1024.
