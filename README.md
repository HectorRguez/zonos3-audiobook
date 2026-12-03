# zonos3-audiobook

High-throughput, PyTorch-less offline EPUB-to-M4B audiobook engine for [Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) on NVIDIA GPUs.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=5" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=5" />
    <img alt="End-to-end ZONOS3-Mini audiobook throughput on NVIDIA L4 comparing ebook2audiobook, Zyphra server, sglang-omni, and zonos3-audiobook" src="assets/gpu-benchmarks-light.svg?v=5" width="100%" />
  </picture>
</p>

<sub>Measured end-to-end (cold start, EPUB → mastered `96k` AAC M4B) on a single NVIDIA L4 (8 vCPU, 16 GiB RAM, local weights) over a 6.4-hour novel (*Moby-Dick*, 2,192 passages, `Rupert` voice, unquantized F16/BF16 backbone). Both `sglang-omni` rows use the same EPUB chunking, `max_new_tokens=1000`, and overlapped `twoloop` M4B encoder; note that `sglang-omni` does not expose a flag to disable its runtime voice-cloning encoder/teacher stage, whereas `zonos3-audiobook` strips unused encoder/server components at build time. [ebook2audiobook](https://github.com/DrewThomasson/ebook2audiobook) `v26.12.1` includes ~42 s startup (`6.3×` steady-state); [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (`6.7×`) is 2 parallel upstream `zonos3-server` workers.</sub>

Online speech servers like `zonos3-server` and [sglang-omni](https://github.com/sgl-project/sglang-omni) (the high-throughput serving backend Zyphra recommends for ZONOS3-Mini) are built to stay warm 24/7 and handle live voice-cloning requests with low time-to-first-audio. Offline audiobook generation is a different workload: one narrator voice, thousands of passages known upfront, and ephemeral scale-to-zero GPUs.

On a 6.4-hour novel, **cold boot alone accounts for nearly half of `sglang-omni`'s wall time** (`199–237 s` to import PyTorch/Triton, load the runtime voice-cloning encoder and teacher models, and capture CUDA graphs). Because `zonos3-audiobook` compiles to a single C++/ggml-cuda binary with pre-packed weights, it boots in **~4 s** (**50–60× faster**), uses **2.8–4.3× less VRAM** (`4.9–7.4 GB` vs. `21.2 GB`), and runs at **`B=128`** where `sglang-omni` hits the L4's memory ceiling at `B=64`—beating `sglang-omni` on **both** cold-start end-to-end time (**1.92×–2.46× faster**) and warm synthesis alone.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/novel-6h-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/novel-6h-light.svg?v=3" />
    <img alt="6.4-hour novel wall time on NVIDIA L4 comparing sglang-omni and zonos3-audiobook across cold boot, synthesis, and encode tail" src="assets/novel-6h-light.svg?v=3" width="100%" />
  </picture>
</p>

### Contents

- **Engine & pipeline architecture**
  - [1. Continuous CUDA batching](#1-continuous-cuda-batching)
  - [2. Async codec streams & GPU iSTFT](#2-async-codec-streams--gpu-istft)
  - [3. GPU Radix Top-K sampling](#3-gpu-radix-top-k-sampling)
  - [4. Parallel, overlapped M4B encoding](#4-parallel-overlapped-m4b-encoding)
- **Pruning, weights & footprint**
  - [5. What we stripped (zero quality loss)](#5-what-we-stripped-zero-quality-loss)
  - [6. Unquantized backbone & decoder tiers (`full` vs `keep2`)](#6-unquantized-backbone--decoder-tiers-full-vs-keep2)
- [Quickstart](#quickstart) · [Samples](#samples)

---

## Engine & pipeline architecture

### 1. Continuous CUDA batching

Generating each audio frame reads the backbone's weights out of GPU memory. Running one passage at a time leaves the L4 mostly memory-bandwidth-bound; keeping **128 active slots** in flight amortizes every weight read across 128 passages at once.

Fixed batches stall on books because short dialogue finishes long before dense paragraphs. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), finished slots are evicted and refilled immediately so the batch stays full from start to finish.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/batching-timeline-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/batching-timeline-light.svg?v=2" />
    <img alt="Continuous batching timeline comparing serial, fixed batches, and continuous batching" src="assets/batching-timeline-light.svg?v=2" width="100%" />
  </picture>
</p>

Because the entire book shares one narrator voice, we also compute the voice prompt's [KV cache](https://huggingface.co/docs/transformers/kv_cache) once on the GPU and reuse it across every slot, cutting prefill by **3.1×**. Tight dynamic KV sizing (`slot_cap = 1,536` vs. `sglang-omni`'s `8,192`) keeps VRAM at **7.4 GB** (`full`) and **4.9 GB** (`keep2`) at `B=128`, whereas `sglang-omni` hits **21.2 GB** at `B=64` on the same 24 GB L4.

### 2. Async codec streams & GPU iSTFT

ZONOS3-Mini synthesizes speech in two stages: the language model predicts discrete acoustic tokens, and the Zyphra Audio Codec (ZAC) decodes those tokens into a 44.1 kHz waveform via an [inverse short-time Fourier transform (iSTFT)](https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT).

We moved the iRFFT and overlap-add onto the GPU, widened the CUDA-graph decode chunk ladder to `64` frames (`ZAC_GPU_MAX_CHUNK=64`), and run **four persistent ZAC CUDA streams** that share one read-only copy of the decoder weights in VRAM. Completed passages decode asynchronously alongside the next language-model step with near-zero decoder wait.

### 3. GPU Radix Top-K sampling

At every decode step, the backbone produces 40,980 logits per codebook per slot. Copying the full score table to the CPU and running `std::nth_element` across 128 slots wastes memory bandwidth and host CPU cores.

We replaced it with an on-GPU [radix-select](https://en.wikipedia.org/wiki/Radix_sort) kernel that extracts the top 192 candidates per codebook on-device—leaving enough headroom above the 96-frame repetition-penalty window to keep sampling mathematically identical while eliminating the host transfer bottleneck.

### 4. Parallel, overlapped M4B encoding

Waiting until synthesis finishes to master and AAC-encode a multi-hour novel leaves the GPU idle during CPU encoding and the CPU idle during GPU synthesis. Instead, we probe loudness early, split the book at natural ≥500 ms pauses, and encode completed segments with FFmpeg (`aac`, `twoloop`, `96k`) across spare CPU cores *while* `zonos3-batch` synthesizes later chapters (using blocking CUDA host sync so the GPU feeder leaves ~5.5 vCPUs free for FFmpeg). On the 6.4-hour novel, overlapped encoding leaves only an **~18 s encode tail**.

---

## Pruning, weights & footprint

### 5. What we stripped (zero quality loss)

Most of the cold-boot, VRAM, and image-size gap comes from stripping components that an offline audiobook pipeline never uses (`-DZONOS3_BATCH_ONLY=ON`):

- **No Python ML runtime:** no PyTorch, SGLang, Triton, FlashInfer, or multi-process worker stack—just a single stripped C++/ggml-cuda binary (`zonos3-batch`, ~159 MB) plus `libcudart`, `libcublas`, and `libcublasLt`.
- **No runtime voice-cloning or editing models:** narrator voices are pre-encoded once into ~40 KB `.codes.npy` files, so `zac-encoder`, `ssl-teacher` (Wav2Vec2-BERT, 1.55 GB), `spk-encoder`, LACI, and the HTTP server are excluded from both the image and VRAM.
- **Build-time weight pre-packing:** ZAC matrix weights are pre-converted to F16 at image build time (`zonos3-prepack`), eliminating cold-start CPU conversion.

| Setup (6.4h novel, NVIDIA L4) | E2E Throughput | Warm Synth | Cold Boot | Peak VRAM | Unpacked Size |
|---|---:|---:|---:|---:|---:|
| `sglang-omni · full` (BF16) | `43.9× RT` | `84.0× RT` | `237 s` | `21.2 GB` | `40.5 GB` |
| **`zonos3-audiobook · full` (F16, default)** | **`84.3× RT`** | **`89.1× RT`** | **`4.1 s`** | **`7.4 GB`** | **`4.7 GB`** |
| `sglang-omni · keep2` (BF16) | `64.9× RT` | `165.7× RT` | `199 s` | `21.2 GB` | `40.5 GB` |
| **`zonos3-audiobook · keep2` (F16)** | **`160× RT`** | **`185.5× RT`** | **`3.7 s`** | **`4.9 GB`** | **`2.9 GB`** |

### 6. Unquantized backbone & decoder tiers (`full` vs `keep2`)

We benchmarked 4-bit PTQ, Q8_0, and unquantized F16 backbones alongside both official Zyphra ZAC decoders on 361 passages (~1 hour of *Moby-Dick*) scored with Whisper `large-v3-turbo` (WER), `wavlm-base-plus-sv` (speaker similarity), and UTMOS22:

- **Unquantized `backbone-f16` by default:** skipping backbone quantization costs only ~4% throughput on L4 while preserving full 16-bit precision identical to `sglang-omni`'s BF16 weights and avoiding Q8_0/PTQ word-error regressions.
- **Two official decoder tags, same engine config (`B=128`):**
  - **`:latest` / `:full` (default):** Zyphra's unpruned 80-layer `zac.gguf` decoder — **84.3× RT** end-to-end with zero model pruning and quality strictly matched to official `sglang-omni` (WER `3.57%` vs `3.73%`, Spk Sim `97.28` vs `97.13`, UTMOS `4.466` vs `4.469`).
  - **`:keep2`:** Zyphra's pruned 10-layer `zac-keep2.gguf` decoder — **160× RT** end-to-end (~1.9× faster than `full`, identical WER `3.50%`, subtle `-0.03` UTMOS / `-0.22` Spk Sim tradeoff), ideal for high-volume batch production.

---

## Quickstart

Convert an EPUB into a chaptered M4B with the prebuilt multi-arch CUDA image (supports RTX 30xx/40xx/50xx, L4; weights bundled):

```bash
# Default: unquantized F16 backbone + full 80-layer ZAC decoder (84.3× RT on L4)
docker run --rm --gpus all -v "$(pwd)/books:/books" \
  ghcr.io/hectorrguez/zonos3-audiobook:latest /books/my-book.epub -o /books/my-book.m4b --voice rupert

# Faster production tier: unquantized F16 backbone + pruned keep2 decoder (160× RT on L4)
docker run --rm --gpus all -v "$(pwd)/books:/books" \
  ghcr.io/hectorrguez/zonos3-audiobook:keep2 /books/my-book.epub -o /books/my-book.m4b --voice rupert
```

- **Bundled voices:** `rupert` (English UK) and `savannah` (English US) — or pass `--voice-codes /books/voice.codes.npy --language en_us` (or `--voice-embedding`) for any custom speaker file.
- **Resumable runs:** add `--work-dir /books/work` to checkpoint chunks across restarts.
- **Building from source:** pass `--build-arg ZAC_VARIANT=full` (default) or `--build-arg ZAC_VARIANT=keep2` to `docker build`.

## Samples

https://github.com/user-attachments/assets/a9814dab-cdd2-4031-bfd2-f1fa3c78db7f

https://github.com/user-attachments/assets/ae047d1e-77d6-4c1c-abfa-a8a4b70a79f0
