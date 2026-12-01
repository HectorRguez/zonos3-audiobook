# From 7× to ~164× Real-Time: End-to-End ZONOS3-Mini Audiobook Generation on a Single NVIDIA L4

All measurements below were collected directly on a single **NVIDIA L4** (24 GB GDDR6, 300 GB/s, 72 W TDP, 16 GiB RAM, scale-to-zero containers).

> **Baseline transparency:** Our baseline is upstream [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini)'s official C++/ggml HTTP server (`servers/ggml`, running 2 workers on one L4), which achieves **10.4× RT synthesis** and **6.7× RT end-to-end** with single-threaded FFmpeg encoding. Upstream also provides an **SGLang-Omni** backend built for always-on H100/H200 streaming clusters (reported up to ~457× RT peak synthesis on a 700 W / 3,350 GB/s H100). `zonos3-audiobook` targets the opposite workload: zero-PyTorch, small-container (~1.46 GB), maximum whole-book throughput on a single L4 / RTX GPU (~167–182× RT synthesis and ~164× RT end-to-end on a 72 W / 300 GB/s L4).

---

## Summary of Results

| Stage | Test Book (14 min) E2E ×RT | Full Book Synth ×RT | Full Novel (6.1 h) E2E ×RT | Image Size |
| :--- | ---: | ---: | ---: | ---: |
| Baseline (`2× zonos3-server`, 1-core FFmpeg) | **6.7×** | ~10.4× | — | 3,725 MB |
| 1. Continuous CUDA batching (`B=32/64`) | **19.4×** | 75.0× | — | 2,426 MB |
| 2. Async ZAC streams (4 lanes) + GPU iSTFT + 4-core AAC | **52.4×** | 123.1× | — | **1,466 MB** |
| 3. GPU Radix Top-K sampling (`K=192`) | **69.0×** | **167.5×** *(up to 182× on novels)* | — | 1,466 MB |
| 4. Sentence chunks (`≤420` chars) + sequential 4-vCPU encode | — | ~180× | **76.8×** (`286 s`) | 1,466 MB |
| 5a. Overlapped segment encode (4 vCPU, blocking sync) | — | ~180× | **~98×** (`224 s`) | 1,466 MB |
| **5b. Overlapped segment encode (8 vCPU, cgroup-aware)** | — | **~182×** | **~164×** (`134 s`) | **1,466 MB** |

A **6.1-hour novel** completes end-to-end (synthesis + edge/breath trimming + book-wide EBU R128 mastering + chaptered M4B muxing with cover art) in **~2.2 minutes** (~3.5–4 minutes for a 10-hour novel).

---

## Architecture Overview

```mermaid
flowchart LR
    EPUB["EPUB 2/3"] --> PRE["EPUB Extraction & ES/EN Text Normalization\n(sentence chunks ≤420 chars)"]
    PRE --> PLAN["Probe-First Segment Synthesis Planner\n(loudness probes → book-order segments → sorted tail)"]
    PLAN --> LM["zonos3-batch (C++ CUDA)\nShared GPU Speaker Prefix Cache\nQ4_0 MoE + Q8_0 Mixers (INT8 MMQ)\nGPU Radix Top-K (K=192)"]
    LM -->|"4 async CUDA lanes"| ZAC["ZAC Acoustic Decoder\nF16 Codebooks + CUDA Graphs\nGPU Windowed Radix-23 iRFFT (44.1 kHz)"]
    ZAC -->|"Streaming NDJSON + WAVs"| TRIM["Parallel Edge/Breath Trim\n+ 18 ms Cosine Fades"]
    TRIM --> LUFS["Early Book-Wide EBU R128 Gain\n(−18.0 LUFS on 120 probe chunks)"]
    LUFS --> AAC["Overlapped Segment-Parallel AAC\n(1024-sample frame-exact ADTS)"]
    AAC -->|"Lossless -c:a copy"| M4B["Chaptered 44.1 kHz M4B\n+ Cover Art + faststart"]
```

---

## Hardware Roofline Audit (NVIDIA L4, `sm_89`)

Before writing custom CUDA kernels, we audited every tensor in ZONOS3-Mini's two GGUF models against the L4's specs (**24 GB GDDR6 @ 300 GB/s**, **72 W TDP**, **242 TOPS INT8 / 121 TFLOPS FP16 Tensor Cores**):

- **`backbone-ptq.gguf` (886M total / ~100M active params, 646 MB → 601 MB pre-packed):**
  - 755M MoE FFN weights in `Q4_0` (424.7 MB)
  - 26.3M DeltaNet / Attention mixer projections in `Q8_0` (21.8 MB)
  - Output LM head (`output.weight`) pre-packed at build time from `F16 → Q8_0` (89.2 MB → 44.6 MB)
  - Token embeddings in `F16` (100.8 MB)
  - **Active weights per decode step:** ~516 MB. At 300 GB/s, `B = 1` is strictly memory-bandwidth bound (~1.7 ms/step, ~37× RT ceiling). At **`B = 64`**, arithmetic intensity climbs 64× and `ggml-cuda`'s MMQ kernels route `Q4_0`/`Q8_0` GEMMs directly into INT8 Tensor Cores without dequantizing weights back to VRAM.
- **`zac-keep2.gguf` (44.1 kHz dual-head iSTFT codec, 452 MB → 370 MB pre-packed):**
  - 142.8M conv/transformer weights in `F16` (285.7 MB)
  - 10 RVQ codebook tables originally in `F32` (163.6 MB) → pre-packed to `F16` (−81.8 MB on disk and VRAM with zero audible difference)
  - Uses non-power-of-2 radix-23 iSTFT frames (`n_fft = [736, 2208]`, `hop = [2944, 8832]`), which originally bounced back to CPU `pocketfft`.

---

## The 5 Optimizations, Step by Step

### 1. Continuous CUDA Batching & Shared GPU Prefix Cache

To emit one 64 ms audio frame, the GPU reads ~516 MB of weights from GDDR6. Running passages one at a time leaves Tensor Cores idle; ordinary fixed batching wastes slots because paragraphs vary dramatically in length.

`cpp/zonos3-batch.cpp` replaces the HTTP server pool with a rolling continuous-batching pool of **`B = 64` active slots**:
- As soon as any slot emits EOS, its tokens are dispatched asynchronously to ZAC and the slot is immediately refilled via **batched multi-slot suffix prefill**.
- Because every passage in a book uses the same narrator voice, the voice prompt's KV / DeltaNet state is computed **once on the GPU** and copied into every slot (**3.1× faster prefill**, `1.17 s → 0.38 s`, preserving full `reference` mode acoustic richness over `embedding` mode).
- Dynamic tight KV `slot_cap` (4–5× smaller than the server's hardcoded `6144`) keeps peak VRAM at **~2.7 GiB** at `B = 64`.

**Impact:** Replacing two HTTP `zonos3-server` workers lifted synthesis from **10.4× → 75.0× RT** (and E2E from **6.7× → 19.4× RT**) while using less VRAM.

---

### 2. Async ZAC Streams, CUDA Graphs & GPU Windowed iSTFT

Once the language model sped up 7×, the ZAC acoustic decoder became the stall: `n_fft = [736, 2208]` iSTFT frames ran on CPU via `pocketfft` while the GPU waited.

- Gave ZAC **4 dedicated CUDA streams** with **CUDA Graph** capture so finished passages decode alongside the next backbone step (`zac_wait`: `13.3 s → 5.5 s → 2.4 s`).
- Moved the `exp/cos/sin` + FP32 radix-23 windowed iRFFT and overlap-add directly into the ZAC CUDA Graph (`ZAC_GPU_ISTFT=1`, verified `1.89e-8` max error vs. `pocketfft`).

**Impact:** `zac_wait` collapsed from **13.3 s → 0.12 s** (**>100×** less wait), lifting synthesis to **123.1× RT** (and full-book throughput `+20.3%`, `111.6× → 133.5× RT`).

---

### 3. GPU Radix Top-K Sampling

With ZAC stalls gone, copying `B × 262,144` raw logits over PCIe every decode step so the CPU could run `std::nth_element` grew to **35.5% of total synthesis time** (`8.22 s` out of `23.87 s` on a 56-minute book), leaving the L4 coasting at 46.8 W.

We replaced CPU top-k with a warp-parallel **GPU radix-select kernel (`K = 192`)** inside `cpp/optimize.patch` — wide enough to keep repetition penalties mathematically exact — and copied only the compact top-K winners back to the host.

**Impact:** Sampling sped up **4.56×** (`8.22 s → 1.80 s`), L4 average power jumped from **46.8 W → 74.4 W** (saturating the 72 W TDP ceiling), and synthesis reached **152.0× RT** on the 14-min test book and **167.5×–182× RT** on full books.

#### Full-Book Saturation Telemetry (56-Minute Book, 228 Chunks)

| Config | Synth | Synth ×RT | `decode` | `sample` | `zac_wait` | SM Avg/Max | Power Avg/Max | VRAM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `B=64`, CPU iRFFT, CPU Top-K | 28.55 s | 111.6× | 15.1 s | 8.2 s | 2.37 s | 49.3 / 92% | 44.8 / 63.7 W | 2,742 MiB |
| `B=64`, GPU iRFFT, CPU Top-K | 23.87 s | 133.5× | 13.01 s | 8.22 s | 0.19 s | 58.7 / 90% | 46.8 / 65.0 W | 2,794 MiB |
| **`B=64`, GPU iRFFT + GPU Top-K** | **19.08 s** | **167.5×** | **14.52 s** | **1.80 s** | **0.08 s** | **74.4 / 97%** | **74.4 / 84.4 W** | **2,794 MiB** |

*(We also tested 2 parallel processes sharing one L4 vs. 1 process: a single process won decisively — **138.5× vs 126.2× RT** and **3.5 GiB vs 5.3 GiB VRAM** — because two processes read the ~516 MB backbone weights from GDDR6 twice per step.)*

---

### 4. Shorter Sentence-Level Chunks (`≤420` chars)

An 11-point chunk-length sweep (`250` to `1,100` chars) overturned the intuition that larger chunks are faster:

| `max_chars` / `merge_min` | Chunks | `slot_cap` | Avg Batch | Synth ×RT |
| :--- | ---: | ---: | ---: | ---: |
| `250 / 0` | 64 | 1,024 | 27.9 | 93.2× |
| **`350 / 0`** | 57 | **1,280** | **28.0** | **95.9×** |
| **`450 / 0`** | 47 | 1,536 | 27.6 | **94.8×** |
| `600 / 350` | 29 | 1,792 | 19.6 | 86.5× |
| `900 / 600` | 18 | 2,304 | 13.7 | 85.0× |
| `1100 / 800` | 14 | 2,560 | 9.8 | **76.3×** |

Splitting at sentence boundaries bounded at **420 characters** (`min_sentence_chars = 45`, `merge_min = 0`) keeps `slot_cap` compact, saturates `B = 64` even on short chapters, and provides deterministic pause cadence across sentences, paragraphs, headings, scene breaks, and chapters.

---

### 5. Parallel, Overlapped Frame-Exact M4B Encoding

Once GPU synthesis took under 10 seconds on our test book, single-threaded FFmpeg AAC encoding (`28.05 s`) became **65% of wall time**. Parallelizing across 4 cores cut encoding 4.4×, **but a full 6.1-hour novel revealed one final serial bottleneck**: the L4 finished synthesis in 121 seconds, then sat completely idle for 160 seconds while the CPU encoded the M4B (capping E2E speed at **76.8× RT**).

`M4BSegmentEncoder` + `plan_synthesis_order()` in `zonos3_audiobook/engine.py` eliminates that idle GPU tail:
1. **Probe-first scheduling:** Synthesize up to 120 evenly spaced loudness probe chunks first so book-wide EBU R128 gain (−18.0 LUFS) is measured within seconds.
2. **Book-order segments with a sorted tail:** Synthesize pause-bounded encode segments in book order (longest-first within each segment) while keeping a longest-first trailing tail so the final GPU batch still drains cleanly.
3. **Frame-exact ADTS segment joins:** Each segment's timeline budget is rounded to whole 1024-sample AAC frames (trimmed out of its trailing silence pause) and encoded without its final frame so the encoder's 1024-sample priming fills the budget sample-for-sample. Concatenated ADTS segments remux losslessly (`-c:a copy`) with exact chapter timestamps and zero drift.
4. **CUDA blocking sync + cgroup CPU quota awareness:**
   - CUDA's default spin-wait burns ~1.8 extra vCPUs polling the GPU; switching to `ZONOS3_CUDA_SYNC=blocking` cuts host CPU load in half for <2% synth difference.
   - Reading the real Linux cgroup v1/v2 quota (`cgroup_cpu_quota()`) prevents FFmpeg threads from exceeding container quotas and throttling the GPU feeder thread.

#### 6.1-Hour Novel Wall Time

| Encoding Mode | Synth Time | Post-Synth Encode Wait | Total Wall Time | End-to-End ×RT |
| :--- | ---: | ---: | ---: | ---: |
| Sequential · 4 vCPU | 121 s | 160 s | 286 s | **76.8×** |
| Overlapped · 4 vCPU | 116 s | 101 s | 224 s | **~98×** |
| **Overlapped · 8 vCPU** | **114 s** | **14 s** *(83/93 segments encoded during synth)* | **134 s** | **~164×** |

---

## Container Size Reduction (−60.6%)

Shrinking the Docker image from **3,725 MB → 1,466 MB** compressed cut cold-start image pulls down to ~2–3 seconds:
1. **`COPY --chown=worker:worker`** instead of a separate `RUN chown -R` layer (eliminated **877.6 MB** of duplicated model data).
2. **Bare `ubuntu:24.04` runtime** + only the 3 linked CUDA libraries (`libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12`) instead of `nvidia/cuda:runtime` (~2.4 GB).
3. **`-DZONOS3_BATCH_ONLY=ON`** stripping HTTP server, LMDB, audio encoders, `fusealign-multilingual`, and unused voice media.
4. **Build-time GGUF pre-packing (`cpp/zonos3-prepack.cpp`)**: −126.4 MB on disk and ~4 s faster cold model boot (`5.90 s → 1.16–1.97 s`).
