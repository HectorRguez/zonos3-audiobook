# zonos3-audiobook

Online speech servers like `zonos3-server` and [sglang-omni](https://github.com/sgl-project/sglang-omni) (the high-throughput serving backend Zyphra recommends for ZONOS3-Mini) are built to stay warm 24/7 and handle live voice-cloning requests with low time-to-first-audio.

Offline audiobook generation is a different workload: one narrator voice, thousands of passages known upfront, and scale-to-zero GPUs. We compile a single C++/ggml-cuda binary tailored for this use case. On an NVIDIA L4 it synthesizes a 16.5-hour book at **364× real time** with the pruned `keep2` decoder and **135×** with Zyphra's full decoder, with unquantized F16 weights and the same quality as the reference implementations.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=10" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=10" />
    <img alt="Warm synthesis throughput of a 16.5-hour book on an NVIDIA L4, comparing ebook2audiobook, the Zyphra server, sglang-omni and zonos3-audiobook" src="assets/gpu-benchmarks-light.svg?v=10" width="100%" />
  </picture>
</p>

<sub>NVIDIA L4 · Synthesis throughput on a 16.5 h book (× real time, warm)</sub>

On a scale-to-zero GPU every book also pays for a cold boot. Zyphra's own C++/ggml-cuda server, `zonos3-server`, is ready in 1–3 s but synthesizes at 26× real time (8 concurrent requests); `sglang-omni` reaches 235× but takes over three minutes to start, from a ~19 GB image before weights. The goal of this project is `sglang-omni`'s throughput with the C++ server's boot:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/boot-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/boot-light.svg?v=2" />
    <img alt="Boot time on an NVIDIA L4: Zyphra zonos3-server is ready in 1.3 s and runs at 26x real time; sglang-omni keep2 needs 202 s and runs at 235x; zonos3-audiobook keep2 is ready in 7.5 s and runs at 364x." src="assets/boot-light.svg?v=2" width="100%" />
  </picture>
</p>

`zonos3-audiobook` is one stripped C++/ggml-cuda binary, with no PyTorch or Python ML runtime and none of the voice-cloning models a live server loads. It is ready in about 8 s from a 2.2 GB image with the weights bundled (3.8 GB with the `full` decoder).

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg?v=1" />
    <img alt="Pipeline: on the CPU the EPUB is split into passages; on the GPU the backbone language model and the sampler run a decode loop over up to 256 passages at once, conditioned on a narrator voice encoded once, and the vocoder turns the tokens into 44.1 kHz audio; back on the CPU the audio is mastered and encoded into a chaptered M4B." src="assets/architecture-light.svg?v=1" width="100%" />
  </picture>
</p>

The CPU splits the EPUB into passages and packages the audio; everything in between runs on the GPU. The narrator voice is encoded once, and its KV cache is shared by every passage. Each decode step of ZONOS3-Mini's backbone (gated-delta-net and attention layers with a mixture-of-experts FFN) advances up to 256 passages by one frame, 1/15 s of audio, and the sampler picks that frame's 10 codebook tokens. When a passage finishes, the ZAC vocoder turns its tokens into a 44.1 kHz waveform (`keep2` is Zyphra's pruned 10-layer decoder, `full` the original 80-layer one), which is mastered and AAC-encoded into a chaptered M4B on spare CPU cores.

## Contents

- [1. Continuous batching](#1-continuous-batching)
- [2. The decode loop on the GPU](#2-the-decode-loop-on-the-gpu)
- [3. The vocoder on the GPU](#3-the-vocoder-on-the-gpu)
- [4. Summary](#4-summary)
- [Quickstart](#quickstart) · [Samples](#samples) · [Tried and dropped](#tried-and-dropped)

## 1. Continuous batching

The starting point is Zyphra's `zonos3-server` on stock ggml-cuda, synthesizing one passage at a time: **6.4×** real time, with the GPU idle 78% of the time.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-0-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-0-light.svg?v=1" />
    <img alt="Baseline, Zyphra zonos3-server with one passage at a time: 155 ms of L4 GPU time per second of audio, 6.4x real time. GPU idle 78%, backbone 19%, vocoder 2%. Bottleneck: GPU idle." src="assets/step-0-light.svg?v=1" width="100%" />
  </picture>
</p>

One passage can't fill an L4. Each decode step reads all of the backbone's weights out of GPU memory to produce a single frame, in dozens of tiny kernels with the host in between. Keeping hundreds of passages in flight amortizes every weight read across all of them.

Fixed batches stall on books because short dialogue finishes long before dense paragraphs. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), finished slots are evicted and refilled immediately so the batch stays full from start to finish.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/batching-timeline-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/batching-timeline-light.svg?v=2" />
    <img alt="Continuous batching timeline comparing serial, fixed batches, and continuous batching" src="assets/batching-timeline-light.svg?v=2" width="100%" />
  </picture>
</p>

Because the whole book shares one narrator voice, the voice prompt's [KV cache](https://huggingface.co/docs/transformers/kv_cache) is computed once on the GPU and reused by every slot, which cuts prefill by **3.1×**. Each slot's KV cache is sized to the longest passage it can hold (`slot_cap = 1,536` rows vs. `sglang-omni`'s `8,192`), so 256 slots peak at **4.5 GB** of VRAM with `keep2` and **6.5 GB** with `full`; `sglang-omni` uses **20.0 GB** at 64 requests on the same 24 GB L4.

With 128 continuously batched slots in a dedicated batch binary (`zonos3-batch`), the GPU time per second of audio falls from 155 to **5.79 ms** and the book synthesizes at **173×** real time, within reach of `sglang-omni`'s 235×.

## 2. The decode loop on the GPU

After batching, half of the GPU's time goes to round trips through the host:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-1-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-1-light.svg?v=2" />
    <img alt="After continuous batching: 5.79 ms of L4 GPU time per second of audio, 173x real time, down from 155 ms. Backbone 27%, vocoder 22%, host-GPU copies 32%, GPU idle 18%. Bottleneck: host-GPU copies and GPU idle." src="assets/step-1-light.svg?v=2" width="100%" />
  </picture>
</p>

Every decode step copies each slot's ~41,000 logits to the host (about 21 MB at 128 slots), and the backbone can't start the next step until the CPU has sampled from them and sent the tokens back. The fix keeps the whole decode loop on the device, so the GPU never waits for the host:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/decode-loop-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/decode-loop-light.svg?v=1" />
    <img alt="One decode step before and after. Before: the GPU runs a backbone step, copies 21 MB of logits to the host and sits idle while the CPU samples the next tokens and sends them back. After: the sampler runs on the GPU and feeds the next backbone step directly, so steps run back to back; only the token ids go to the CPU and nothing waits for them." src="assets/decode-loop-light.svg?v=1" width="100%" />
  </picture>
</p>

- **A fused GPU sampler:** one kernel per (slot, codebook) row reads the ~4,100 raw logits once into registers, applies the repetition penalty, finds the top-k with an in-register radix select, applies the logit softcap only to the survivors (softcap is monotonic, so it can't change which ones survive), and runs temperature, softmax, top-p, min-p and the multinomial draw. The random draws still come from each slot's own seeded generator.
- **One step ahead:** the sampled frame is written straight into the next step's inputs, so the host launches step *t+1* before it reads step *t*'s tokens.
- **Fewer, larger backbone kernels:** at hundreds of slots a decode step is dozens of small kernels per layer, so the remaining gains come from removing round trips through memory. The attention-residual routing writes layer outputs once into fixed stacks and runs its softmax, weighted sum and the next RMS norm as one kernel; the gated-delta-net's short convolution, SiLU and history shift are one kernel; and the MoE expert matmuls stay on tensor cores up to 512 columns. `servers/ggml/patches/README.md` in `cpp/optimize.patch` lists each ggml-cuda patch.

The host round trips drop from half of the GPU's time to under 1%, and the GPU time per second of audio falls from 5.79 to **3.84 ms** (**261×**), already below `sglang-omni`'s 4.26 ms.

## 3. The vocoder on the GPU

The vocoder used to run in the gaps while the backbone waited on the host. With the gaps gone, it competes with the backbone directly and takes 57% of the GPU:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/step-2-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/step-2-light.svg?v=2" />
    <img alt="After the decode loop moved to the GPU: 3.84 ms of L4 GPU time per second of audio, 261x real time, down from 5.79 ms. Backbone 43%, vocoder 57%. Bottleneck: vocoder." src="assets/step-2-light.svg?v=2" width="100%" />
  </picture>
</p>

Until now the ZAC decoder ran as an F32 ggml graph per chunk of frames, copying each chunk's output to the host to finish the waveform there (overlap-add, band mixer, 44,160 → 44,100 Hz resampler). The new vocoder decodes the whole passage on the device and copies down only the finished audio:

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/vocoder-dark.svg?v=1" />
    <source media="(prefers-color-scheme: light)" srcset="assets/vocoder-light.svg?v=1" />
    <img alt="The vocoder before and after. Before: the GPU decodes a passage chunk by chunk and copies every chunk to the host, where the CPU runs the overlap-add and the resampler. After: decoder, inverse STFT, overlap-add and resampler all run on the GPU for the whole passage, and the host receives only the finished audio, once." src="assets/vocoder-light.svg?v=1" width="100%" />
  </picture>
</p>

- **F16 on tensor cores:** activations are F16 with an F32 residual stream, so the decoder's matmuls run on tensor cores. Residual adds, norms, GELU and the ConvNeXt depthwise convolution are fused kernels.
- **The waveform on the GPU:** the iSTFT is an F16 DFT matmul with F32 accumulation, followed by overlap-add, the window-envelope division, the band mixer and the resampler. Chunks of up to 64 frames are replayed as CUDA graphs, and the host waits once per passage (`zac-gpu-head.cu`).
- **Two vocoder streams** share one read-only copy of the weights and decode finished passages alongside the next backbone step; more streams starve the backbone's prefill on a 4-vCPU host. With the vocoder off the host, the backbone keeps **256 slots** fed instead of 128.

`ZONOS3_STRICT_F32=1` decodes in F32 with the unfused kernels, bit-identical to the reference path. The F16 vocoder's log-spectral distance to that reference is lower than the distance between two F32 decodes that only differ in chunk size (0.070 vs. 0.076 for `keep2`, 0.053 vs. 0.060 for `full`).

The GPU time per second of audio falls from 3.84 to **2.75 ms** (**364×**).

## 4. Summary

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/summary-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/summary-light.svg?v=2" />
    <img alt="L4 GPU time per second of audio at each step: 0, baseline Zyphra server with one passage at a time: 155 ms, 6.4x real time; 1, continuous batching: 5.79 ms, 173x; 2, decode loop on the GPU: 3.84 ms, 261x; 3, vocoder on the GPU: 2.75 ms, 364x. sglang-omni for reference: 4.26 ms." src="assets/summary-light.svg?v=2" width="100%" />
  </picture>
</p>

Each step removed the largest block left by the one before it: the idle GPU, then the host round trips, then the vocoder's share. The backbone and the vocoder now split the GPU roughly evenly and the GPU is idle less than 1% of the time. What's left is hard to shrink without quantization: the largest backbone kernel, the gated-delta-net recurrence, already runs at 87% of the L4's DRAM bandwidth, and the vocoder's time is mostly tensor-core matmuls. Both tiers keep the unquantized F16 backbone and F16 KV cache, and Whisper word error rate, WavLM speaker similarity and UTMOS stay within run-to-run noise of `sglang-omni` (`keep2`: 3.76% vs. 3.63% WER, 97.10 vs. 97.02 similarity, 4.42 vs. 4.44 UTMOS).

<sub>Steps 1–3 were rebuilt from this repository's history and run back to back on the 16.5 h book (5,558 passages, narrator `rupert`) in one Modal L4 container (3.72 vCPU); their totals are scaled so the last step matches the 363.7× headline run. The baseline is Zyphra's unmodified `zonos3-server` (commit `a50e141`) serving one request at a time on the first 45 passages, measured separately. Stage shares come from a Nsight Systems trace of each step: GPU activities that overlap share each instant equally, and host-device copies only count while no kernel is running.</sub>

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
