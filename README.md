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

On a scale-to-zero GPU every book also pays for a cold boot. `zonos3-audiobook` is ready to synthesize 5–8 s after it starts, where `sglang-omni` needs 3–4 minutes, so it reaches full speed on short books too:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/cold-start-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/cold-start-light.svg?v=2" />
    <img alt="Throughput including the cold boot as a function of book length on an NVIDIA L4. zonos3-audiobook keep2 reaches 348x on the measured 16.5-hour book, sglang-omni keep2 131x, zonos3-audiobook full 133x, sglang-omni full 71x." src="assets/cold-start-light.svg?v=2" width="100%" />
  </picture>
</p>

The fast boot comes from leaving out what an offline audiobook pipeline never uses:

- **No Python ML runtime:** no PyTorch, SGLang, Triton, FlashInfer or multi-process worker stack, just one stripped C++/ggml-cuda binary (`zonos3-batch`) plus `libcudart`, `libcublas` and `libcublasLt`.
- **No runtime voice-cloning or editing models:** narrator voices are pre-encoded once into ~40 KB `.codes.npy` files, so `zac-encoder`, `ssl-teacher` (Wav2Vec2-BERT, 1.55 GB), `spk-encoder`, LACI and the HTTP server are excluded from both the image and VRAM.
- **Build-time weight pre-packing:** ZAC matrix weights are converted to F16 when the image is built (`zonos3-prepack`), so cold start does no conversion.

## Contents

- [1. Where the GPU time goes](#1-where-the-gpu-time-goes)
- [2. Continuous CUDA batching](#2-continuous-cuda-batching)
- [3. The decode loop on the GPU](#3-the-decode-loop-on-the-gpu)
- [4. The vocoder on the GPU](#4-the-vocoder-on-the-gpu)
- [5. Quality](#5-quality)
- [Quickstart](#quickstart) · [Samples](#samples) · [Tried and dropped](#tried-and-dropped)

## 1. Where the GPU time goes

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-time-steps-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-time-steps-light.svg?v=1" />
    <img alt="Milliseconds of L4 GPU time per second of audio after each optimization step, keep2 decoder. Step 1, continuous batching with CPU sampling: 5.79 ms, half of it host-GPU transfers and idle waiting on the host. Step 2, decode loop on the GPU: 3.84 ms, now bound by the vocoder at 57%. Step 3, vocoder on the GPU: 2.75 ms, backbone and vocoder balanced. sglang-omni: 4.26 ms." src="assets/gpu-time-steps-light.svg?v=1" width="100%" />
  </picture>
</p>

The engine got here in three steps, each aimed at the largest block left by the one before it. Every bar is milliseconds of GPU time per second of audio, split by pipeline stage (top row) and kernel family (bottom row). For comparison, `sglang-omni` spends 4.26 ms and Zyphra's own server 39 ms.

1. **Continuous batching** (5.79 ms, 173× real time): half of the GPU's time is spent copying logits and spectra to the CPU or waiting for the CPU to sample from them.
2. **The decode loop on the GPU** (3.84 ms, 261×): sampling never leaves the GPU and the backbone's small kernels are fused. The host round trips drop to under 1%, and the vocoder becomes the bottleneck.
3. **The vocoder on the GPU** (2.75 ms, 364×): whole passages are decoded on the device in F16, which also lets the backbone run 256 slots instead of 128. The backbone and the vocoder now split the GPU roughly evenly.

<sub>Each step was rebuilt from this repository's history and run back to back on the 16.5 h book in one Modal L4 container (3.72 vCPU); totals are scaled so the last step matches the 363.7× headline run. Stage shares come from a 20 s Nsight Systems trace of each step: GPU activities that overlap share each instant equally, and host-device copies only count while no kernel is running.</sub>

## 2. Continuous CUDA batching

Generating each audio frame reads the backbone's weights out of GPU memory. Running one passage at a time leaves the L4 memory-bandwidth-bound; keeping hundreds of passages in flight amortizes every weight read across all of them.

Fixed batches stall on books because short dialogue finishes long before dense paragraphs. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), finished slots are evicted and refilled immediately so the batch stays full from start to finish.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/batching-timeline-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/batching-timeline-light.svg?v=2" />
    <img alt="Continuous batching timeline comparing serial, fixed batches, and continuous batching" src="assets/batching-timeline-light.svg?v=2" width="100%" />
  </picture>
</p>

Because the whole book shares one narrator voice, the voice prompt's [KV cache](https://huggingface.co/docs/transformers/kv_cache) is computed once on the GPU and reused by every slot, which cuts prefill by **3.1×**. Each slot's KV cache is sized to the longest passage it can hold (`slot_cap = 1,536` rows vs. `sglang-omni`'s `8,192`), so 256 slots peak at **4.5 GB** of VRAM with `keep2` and **6.5 GB** with `full`; `sglang-omni` uses **20.0 GB** at 64 requests on the same 24 GB L4.

Batching alone, with sampling and the vocoder's iSTFT still on the CPU, synthesizes the book at **173×** real time (step 1 in the chart). But every decode step copies each slot's ~41,000 logits back to the host (about 21 MB at 128 slots), and the backbone waits for that copy and for the CPU to sample before it can start the next step: transfers and idle gaps take half of the GPU's time.

## 3. The decode loop on the GPU

ZONOS3-Mini's backbone mixes gated-delta-net (GDN) layers, attention and a mixture-of-experts FFN, and routes between layers with attention residuals (AttnRes). At hundreds of slots a decode step is dozens of small kernels per layer, so the gains come from removing round trips through memory and through the host rather than from faster matmuls. The decode graph and a handful of small ggml-cuda patches (`servers/ggml/patches/README.md` in `cpp/optimize.patch` lists each one) do the following:

- **AttnRes:** layer outputs are written once into fixed source-major stacks instead of being re-concatenated before every route. The score projection is fused with the stack writes, and the softmax, weighted source sum and the next layer's input RMS norm run as one kernel.
- **GDN:** the short convolution, its SiLU and the shift of the convolution history run as one kernel, and the recurrent state is updated in place.
- **MoE:** the expert matmuls stay on ggml's MMF tensor-core kernels up to 512 columns (upstream falls back at 128), and their grid runs an expert's column tiles back to back while its weights are still in L2. The router's per-token expert-weight gather uses one thread per value instead of a 256-thread block per row.
- **Sampler:** every step produces about 4,100 logits for each of the 10 codebooks of every slot. Instead of copying them to the host, one kernel per (slot, codebook) row reads the raw logits once into registers, applies the repetition penalty, finds the top-k with an in-register radix select, applies the logit softcap only to the survivors (softcap is monotonic, so it can't change which ones survive), and runs temperature, softmax, top-p, min-p and the multinomial draw. The random draws still come from each slot's own seeded generator.
- **One step ahead:** the sampled frame is written straight into the next step's inputs, so the host launches step *t+1* before it reads step *t*'s tokens and the GPU never waits for the CPU.

Together these take the GPU from 5.79 to **3.84 ms** per second of audio (**173× → 261×**), already below `sglang-omni`'s 4.26 ms. The host round trips fall from half of the GPU's time to under 1%. The vocoder had been running in those gaps while the backbone waited on the host; with the gaps gone it competes with the backbone directly and takes 57% of the GPU, which makes it the next bottleneck.

## 4. The vocoder on the GPU

ZONOS3-Mini synthesizes speech in two stages: the language model predicts discrete acoustic tokens, and the Zyphra Audio Codec (ZAC) decodes them into a 44.1 kHz waveform through an [inverse short-time Fourier transform (iSTFT)](https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT).

Each finished passage is decoded entirely on the device in chunks of up to 64 frames (~3.7 s), replayed as CUDA graphs (`zac-gpu-head.cu`):

- Activations are F16 with an F32 residual stream, so the decoder's matmuls run on tensor cores. Residual adds, norms, GELU and the ConvNeXt depthwise convolution are fused kernels.
- The iSTFT is an F16 DFT matmul with F32 accumulation, followed by overlap-add, the window-envelope division, the band mixer and the 44,160 → 44,100 Hz resampler on the GPU. The host waits once per passage and copies down only the finished PCM.
- **Two persistent vocoder CUDA streams** share one read-only copy of the weights and decode finished passages alongside the next backbone step; more streams starve the backbone's prefill on a 4-vCPU host. With the vocoder off the host, the backbone can keep **256 slots** fed.

`ZONOS3_STRICT_F32=1` decodes in F32 with the unfused kernels, bit-identical to the reference path. The F16 vocoder's log-spectral distance to that reference is lower than the distance between two F32 decodes that only differ in chunk size (0.070 vs. 0.076 for `keep2`, 0.053 vs. 0.060 for `full`).

This takes the GPU from 3.84 to **2.75 ms** per second of audio (**261× → 364×**). The backbone (prefill, decode and sampling) now takes 55% of the GPU and the vocoder 45%, and the GPU is idle less than 1% of the time.

What's left is hard to shrink without quantization: the largest backbone kernel, the gated-delta-net recurrence, already runs at 87% of the L4's DRAM bandwidth, and the vocoder's time is mostly tensor-core matmuls.

## 5. Quality

Measured on an L4 (Modal, 3.72 vCPU) with the British narrator `rupert`. Synthesis is the first 16.5 h (5,558 passages) of a novel; quality is Whisper word error rate, WavLM speaker similarity to the reference voice and UTMOS on 361 of those passages; EPUB→M4B is the whole 23.7 h book from process start to finished file with the default AAC encoder.

| Engine · tier | Synthesis (warm / incl. boot) | EPUB→M4B | VRAM | WER | Speaker sim. | UTMOS |
|---|---:|---:|---:|---:|---:|---:|
| `sglang-omni` · full | 99.0× / 71.1× | — | 18.4 GB | 3.73% | 97.13 | 4.469 |
| **`zonos3-audiobook` · full** | **135.1× / 132.6×** | **129.1×** | 6.5 GB | 3.89% | 97.25 | 4.454 |
| `sglang-omni` · keep2 | 234.8× / 130.8× | — | 20.0 GB | 3.63% | 97.02 | 4.440 |
| **`zonos3-audiobook` · keep2** | **363.7× / 347.7×** | **326.8×** | 4.5 GB | 3.76% | 97.10 | 4.424 |

Both tiers use the unquantized F16 backbone and F16 KV cache (the same precision as `sglang-omni`'s BF16 weights). Sampling is stochastic and Whisper sometimes mishears names, so WER moves by a few tenths of a point between runs: two builds that differ only in float rounding scored 3.76% and 4.10% on `keep2`, and the build before the latest round of optimizations 3.55%. ZONOS3-Mini also occasionally ends a passage early (about 0.16% of passages over two seeds of the whole book, the same rate before and after these optimizations).

## Quickstart

Convert an EPUB into a chaptered M4B with the prebuilt CUDA image (RTX 30xx/40xx/50xx, L4; weights bundled):

```bash
# Default: F16 backbone + full 80-layer ZAC decoder (129× real time end to end on an L4)
docker run --rm --gpus all -v "$(pwd)/books:/books" \
  ghcr.io/hectorrguez/zonos3-audiobook:latest /books/my-book.epub -o /books/my-book.m4b --voice rupert

# Faster tier: F16 backbone + Zyphra's pruned 10-layer keep2 decoder (327× real time end to end on an L4)
docker run --rm --gpus all -v "$(pwd)/books:/books" \
  ghcr.io/hectorrguez/zonos3-audiobook:keep2 /books/my-book.epub -o /books/my-book.m4b --voice rupert
```

- **Bundled voices:** `rupert` (English UK) and `savannah` (English US), or pass `--voice-codes /books/voice.codes.npy --language en_us` for any custom speaker file.
- **Resumable runs:** add `--work-dir /books/work` to checkpoint chunks across restarts.
- **Building from source:** pass `--build-arg ZAC_VARIANT=full` (default) or `--build-arg ZAC_VARIANT=keep2` to `docker build`.
- **Mastering and encoding:** each passage is mastered inside `zonos3-batch` as the vocoder finishes it (60 Hz high-pass, the voice's calibrated `gain_db`, a true-peak limiter at −3 dBTP), and the book is AAC-encoded on spare CPU cores in segments while later chapters synthesize. The default encoder is FFmpeg's native AAC at 96 kbps; set `AUDIOBOOK_AAC_ENCODER=fdkaac` to use the `fdkaac` CLI instead and `AUDIOBOOK_AAC_BITRATE` to change the bitrate.

## Samples

https://github.com/user-attachments/assets/a9814dab-cdd2-4031-bfd2-f1fa3c78db7f

https://github.com/user-attachments/assets/ae047d1e-77d6-4c1c-abfa-a8a4b70a79f0

## Tried and dropped

<details>
<summary>Every change above was kept only if it made a whole-book run faster in a same-container A/B with unchanged quality. These were measured and dropped.</summary>

- **LM head + top-k in one GEMM epilogue.** After the fused sampler, sampling is 1.4% of GPU time and its logit read is the only part an epilogue could remove: ≤0.8% at best, not worth a custom GEMM.
- **More backbone fusions** (RoPE + KV-cache write, the MoE router, the GDN gate, a head-dim-32 FlashAttention kernel): each under 1% of the decode step.
- **Fused MoE up + gate + SwiGLU kernel:** built and tested, 361.6× vs. 361.9× without it on the whole book.
- **More slots:** 384 slots ran at 365.8× and 512 at 364.1× (vs. 361.9× at 256; run-to-run noise is about ±1%), for 0.8 and 1.6 GB more VRAM.
- **CUDA stream priorities** (backbone stream high, vocoder streams low): 353.0×, 2.5% slower.
- **Quantized backbones** (4-bit PTQ, Q8_0): about 4% faster at most, and quality can only get worse. Both tiers stay F16.
- **cuFFT for the iSTFT:** no faster than the F16 DFT matmul (within 2%), and a 100+ MB library less in the image.
- **More vocoder streams or 128-frame vocoder chunks:** both starve or slow the backbone on a 4-vCPU host.

</details>
