# zonos3-audiobook

Online speech servers like `zonos3-server` and [sglang-omni](https://github.com/sgl-project/sglang-omni) (the high-throughput serving backend Zyphra recommends for ZONOS3-Mini) are built to stay warm 24/7 and handle live voice-cloning requests with low time-to-first-audio.

Offline audiobook generation is a different workload: one narrator voice, thousands of passages known upfront, and scale-to-zero GPUs. We compile a single C++/ggml-cuda binary tailored for this use case. On an NVIDIA L4 it synthesizes a 16.5-hour book at **364× real time** with the pruned `keep2` decoder and **135×** with Zyphra's full decoder, with unquantized F16 weights and the same quality as the reference implementations.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=8" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=8" />
    <img alt="Warm synthesis throughput of a 16.5-hour book on an NVIDIA L4, comparing ebook2audiobook, the Zyphra server, sglang-omni and zonos3-audiobook" src="assets/gpu-benchmarks-light.svg?v=8" width="100%" />
  </picture>
</p>

On a scale-to-zero GPU every book also pays for a cold boot. `zonos3-audiobook` is ready in 5–8 s where `sglang-omni` needs 3–4 minutes, so from a cold container the `keep2` tier finishes the same book in under 3 minutes:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cold-start-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/cold-start-light.svg?v=1" />
    <img alt="Wall-clock time from a cold container to the last passage of a 16.5-hour book on an NVIDIA L4. sglang-omni full 14:01 (237 s boot), zonos3-audiobook full 7:28 (8 s boot), sglang-omni keep2 7:36 (202 s boot), zonos3-audiobook keep2 2:51 (7 s boot)" src="assets/cold-start-light.svg?v=1" width="100%" />
  </picture>
</p>

## Contents

- [1. Continuous CUDA batching](#1-continuous-cuda-batching)
- [2. Backbone decode step](#2-backbone-decode-step)
- [3. Fused GPU sampler & one-step-ahead decode](#3-fused-gpu-sampler--one-step-ahead-decode)
- [4. Vocoder on the GPU](#4-vocoder-on-the-gpu)
- [5. Where the GPU time goes](#5-where-the-gpu-time-goes)
- [6. In-engine mastering & overlapped M4B encoding](#6-in-engine-mastering--overlapped-m4b-encoding)
- [7. What we stripped](#7-what-we-stripped)
- [8. Tiers & quality](#8-tiers--quality)
- [9. Tried and dropped](#9-tried-and-dropped)

## 1. Continuous CUDA batching

Generating each audio frame reads the backbone's weights out of GPU memory. Running one passage at a time leaves the L4 memory-bandwidth-bound; keeping **256 passages** in flight amortizes every weight read across all of them.

Fixed batches stall on books because short dialogue finishes long before dense paragraphs. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), finished slots are evicted and refilled immediately so the batch stays full from start to finish.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/batching-timeline-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/batching-timeline-light.svg?v=2" />
    <img alt="Continuous batching timeline comparing serial, fixed batches, and continuous batching" src="assets/batching-timeline-light.svg?v=2" width="100%" />
  </picture>
</p>

Because the whole book shares one narrator voice, the voice prompt's [KV cache](https://huggingface.co/docs/transformers/kv_cache) is computed once on the GPU and reused by every slot, which cuts prefill by **3.1×**. Each slot's KV cache is sized to the longest passage it can hold (`slot_cap = 1,536` rows vs. `sglang-omni`'s `8,192`), so 256 slots peak at **4.5 GB** of VRAM with `keep2` and **6.5 GB** with `full`; `sglang-omni` uses **20.0 GB** at 64 requests on the same 24 GB L4.

## 2. Backbone decode step

ZONOS3-Mini's backbone mixes gated-delta-net (GDN) layers, attention and a mixture-of-experts FFN, and routes between layers with attention residuals (AttnRes). At 256 slots a decode step is dozens of small kernels per layer, so the gains come from removing round trips through memory rather than from faster matmuls. The decode graph and a handful of small ggml-cuda patches (`servers/ggml/patches/README.md` in `cpp/optimize.patch` lists each one) do the following:

- **AttnRes:** layer outputs are written once into fixed source-major stacks instead of being re-concatenated before every route. The score projection is fused with the stack writes, and the softmax, weighted source sum and the next layer's input RMS norm run as one kernel.
- **GDN:** the short convolution, its SiLU and the shift of the convolution history run as one kernel (bit-identical to the unfused path).
- **MoE:** the expert matmuls stay on ggml's MMF tensor-core kernels up to 512 columns (upstream falls back at 128), and their grid runs an expert's column tiles back to back while its weights are still in L2. The router's per-token expert-weight gather uses one thread per value instead of a 256-thread block per row.

In Nsight traces the fusions took a 256-slot decode step from 23.2 ms to **19.3 ms** of backbone GPU time.

## 3. Fused GPU sampler & one-step-ahead decode

Every decode step produces about 4,100 logits for each of the 10 codebooks of every slot. The sampler runs on the GPU (`zonos3-gpu-sampler.cu`) as **one kernel per (slot, codebook) row**: it reads the raw logits once into registers, applies the repetition penalty to recently used codes, finds the top-k with an in-register radix select, applies the logit softcap only to the surviving candidates (softcap is monotonic, so it can't change which ones survive), and then runs temperature, softmax, top-p, min-p and the multinomial draw across the block. The sampled frame is written straight into the next step's inputs, so the host launches step *t+1* before it reads step *t*'s tokens and the GPU never waits for the CPU. The random draws still come from each slot's own seeded generator.

The fused kernel replaced a full-vocabulary softcap, a ggml top-k and a separate sampling kernel: sampling went from **2.25 ms to 0.33 ms** per step.

## 4. Vocoder on the GPU

ZONOS3-Mini synthesizes speech in two stages: the language model predicts discrete acoustic tokens, and the Zyphra Audio Codec (ZAC) decodes them into a 44.1 kHz waveform through an [inverse short-time Fourier transform (iSTFT)](https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT).

Each finished passage is decoded entirely on the device in chunks of up to 64 frames (~3.7 s), replayed as CUDA graphs (`zac-gpu-head.cu`):

- Activations are F16 with an F32 residual stream, so the decoder's matmuls run on tensor cores. Residual adds, norms, GELU and the ConvNeXt depthwise convolution are fused kernels.
- The iSTFT is an F16 DFT matmul with F32 accumulation, followed by overlap-add, the window-envelope division, the band mixer and the 44,160 → 44,100 Hz resampler on the GPU. The host waits once per passage and copies down only the finished PCM. No cuFFT.
- **Two persistent vocoder CUDA streams** share one read-only copy of the weights and decode finished passages alongside the next backbone step; more streams starve the backbone's prefill on a 4-vCPU host.

`ZONOS3_STRICT_F32=1` decodes in F32 with the unfused kernels, bit-identical to the reference path. The F16 vocoder's log-spectral distance to that reference is lower than the distance between two F32 decodes that only differ in chunk size (log-spectral distance 0.070 vs. 0.076 for `keep2`, 0.053 vs. 0.060 for `full`), and it made `keep2` synthesis **20%** faster.

## 5. Where the GPU time goes

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-time-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-time-light.svg?v=2" />
    <img alt="Milliseconds of L4 GPU time per second of audio, by pipeline stage and kernel family, for the Zyphra server, sglang-omni and zonos3-audiobook" src="assets/gpu-time-light.svg?v=2" width="100%" />
  </picture>
</p>

Bar widths are milliseconds of GPU wall time per second of audio, from Nsight Systems traces of a steady-state window, scaled to each engine's untraced throughput. The top strip puts all three engines on one axis; below it, each engine's top row is the pipeline stage and its bottom row the kernel family. At 256 slots, `zonos3-audiobook` spends **2.75 ms** of GPU time per second of audio, against 4.26 ms for `sglang-omni` at 64 requests and 39 ms for Zyphra's server at 8 concurrent requests. The GPU is idle 3% of the time; the rest splits almost evenly between the backbone (prefill and decode, 52%) and the vocoder (43%), with sampling at 1.4%.

What's left is hard to shrink without quantization: the largest backbone kernel, the gated-delta-net recurrence, already runs at 87% of the L4's DRAM bandwidth, and the vocoder's time is mostly tensor-core matmuls.

## 6. In-engine mastering & overlapped M4B encoding

Mastering happens inside `zonos3-batch`, on each passage as the vocoder finishes it: a 60 Hz high-pass, the voice's calibrated static gain (`gain_db` in the voice catalog), and a 5 ms look-ahead limiter with a true-peak detector (4× oversampled, ceiling −3 dBTP). The encoder then only has to encode, with no loudness probe pass and no FFmpeg filter chain. Custom voices without a calibrated gain fall back to measuring the first passages and mastering in FFmpeg.

Waiting until synthesis finishes to encode a multi-hour book would leave the GPU idle during encoding. Instead, the book is split at natural ≥500 ms pauses and finished segments are AAC-encoded on spare CPU cores *while* later chapters synthesize. `zonos3-batch` uses blocking CUDA synchronization so its host threads leave those cores free.

The default encoder is FFmpeg's native AAC (`fast` coder, 96 kbps CBR). `AUDIOBOOK_AAC_ENCODER=fdkaac` pipes the mastered PCM into the `fdkaac` CLI instead, for deployments that can ship Fraunhofer's encoder; `AUDIOBOOK_AAC_BITRATE` sets the bitrate for either.

## 7. What we stripped

Most of the cold-boot, VRAM and image-size gap comes from leaving out what an offline audiobook pipeline never uses:

- **No Python ML runtime:** no PyTorch, SGLang, Triton, FlashInfer or multi-process worker stack, just one stripped C++/ggml-cuda binary (`zonos3-batch`) plus `libcudart`, `libcublas` and `libcublasLt`.
- **No runtime voice-cloning or editing models:** narrator voices are pre-encoded once into ~40 KB `.codes.npy` files, so `zac-encoder`, `ssl-teacher` (Wav2Vec2-BERT, 1.55 GB), `spk-encoder`, LACI and the HTTP server are excluded from both the image and VRAM.
- **Build-time weight pre-packing:** ZAC matrix weights are converted to F16 when the image is built (`zonos3-prepack`), so cold start does no conversion.

The binary is ready to synthesize 5–8 s after it starts, where `sglang-omni` needs 3–4 minutes.

## 8. Tiers & quality

Both tiers use the unquantized F16 backbone and F16 KV cache (the same precision as `sglang-omni`'s BF16 weights). They differ only in the vocoder:

- **`:latest` / `:full` (default):** Zyphra's 80-layer ZAC decoder.
- **`:keep2`:** Zyphra's pruned 10-layer `zac-keep2.gguf` decoder.

Measured on an L4 (Modal, 3.72 vCPU) with the British narrator `rupert`. Synthesis is the first 16.5 h (5,558 passages) of a novel; quality is Whisper word error rate, WavLM speaker similarity to the reference voice and UTMOS on 361 of those passages; EPUB→M4B is the whole 23.7 h book from process start to finished file with the default AAC encoder.

| Engine · tier | Synthesis (warm / incl. boot) | EPUB→M4B | VRAM | WER | Speaker sim. | UTMOS |
|---|---:|---:|---:|---:|---:|---:|
| `sglang-omni` · full | 99.0× / 71.1× | — | 18.4 GB | 3.73% | 97.13 | 4.469 |
| **`zonos3-audiobook` · full** | **135.1× / 132.6×** | **129.1×** | 6.5 GB | 3.89% | 97.25 | 4.454 |
| `sglang-omni` · keep2 | 234.8× / 130.8× | — | 20.0 GB | 3.63% | 97.02 | 4.440 |
| **`zonos3-audiobook` · keep2** | **363.7× / 347.7×** | **326.8×** | 4.5 GB | 3.76% | 97.10 | 4.424 |

Sampling is stochastic and Whisper sometimes mishears names, so WER moves by a few tenths of a point between runs: two builds that differ only in float rounding scored 3.76% and 4.10% on `keep2`, and the build before this round of optimizations 3.55%. ZONOS3-Mini also occasionally ends a passage early (about 0.16% of passages over two seeds of the whole book, the same rate before and after these optimizations).

## 9. Tried and dropped

Every change above was kept only if it made a whole-book run faster in a same-container A/B with unchanged quality. These were measured and dropped:

- **LM head + top-k in one GEMM epilogue.** After the fused sampler, sampling is 1.4% of GPU time and its logit read is the only part an epilogue could remove: ≤0.8% at best, not worth a custom GEMM.
- **More backbone fusions** (RoPE + KV-cache write, the MoE router, the GDN gate, a head-dim-32 FlashAttention kernel): each under 1% of the decode step.
- **Fused MoE up + gate + SwiGLU kernel:** built and tested, 361.6× vs. 361.9× without it on the whole book.
- **More slots:** 384 slots ran at 365.8× and 512 at 364.1× (vs. 361.9× at 256; run-to-run noise is about ±1%), for 0.8 and 1.6 GB more VRAM.
- **CUDA stream priorities** (backbone stream high, vocoder streams low): 353.0×, 2.5% slower.
- **Quantized backbones** (4-bit PTQ, Q8_0): about 4% faster at most, and quality can only get worse. Both tiers stay F16.
- **cuFFT for the iSTFT:** no faster than the F16 DFT matmul (within 2%), and a 100+ MB library less in the image.
- **More vocoder streams or 128-frame vocoder chunks:** both starve or slow the backbone on a 4-vCPU host.

## Quickstart

Convert an EPUB into a chaptered M4B with the prebuilt CUDA image (RTX 30xx/40xx/50xx, L4; weights bundled):

```bash
# Default: F16 backbone + full 80-layer ZAC decoder (129× real time end to end on an L4)
docker run --rm --gpus all -v "$(pwd)/books:/books" \
  ghcr.io/hectorrguez/zonos3-audiobook:latest /books/my-book.epub -o /books/my-book.m4b --voice rupert

# Faster tier: F16 backbone + pruned keep2 decoder (327× real time end to end on an L4)
docker run --rm --gpus all -v "$(pwd)/books:/books" \
  ghcr.io/hectorrguez/zonos3-audiobook:keep2 /books/my-book.epub -o /books/my-book.m4b --voice rupert
```

- **Bundled voices:** `rupert` (English UK) and `savannah` (English US), or pass `--voice-codes /books/voice.codes.npy --language en_us` for any custom speaker file.
- **Resumable runs:** add `--work-dir /books/work` to checkpoint chunks across restarts.
- **Building from source:** pass `--build-arg ZAC_VARIANT=full` (default) or `--build-arg ZAC_VARIANT=keep2` to `docker build`.

## Samples

https://github.com/user-attachments/assets/a9814dab-cdd2-4031-bfd2-f1fa3c78db7f

https://github.com/user-attachments/assets/ae047d1e-77d6-4c1c-abfa-a8a4b70a79f0
