# zonos3-audiobook


[Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) scores the highest among open voice models on ZTTS2-Eval with 886M total parameters and a MoE architecture that fits on a single GPU.

The baseline server ([Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini)) is built to minimize time-to-first-audio for live speech. The best open-source solutions like [ebook2audiobook](https://github.com/DrewThomasson/ebook2audiobook) handle pretty much any combination of model, hardware, and language, but it is not particularly well optimized for this particular model on NVIDIA GPUs.

If I am renting a power-efficient GPU like an L4 and paying by the minute, I want maximum throughput.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/gpu-benchmarks-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/gpu-benchmarks-light.svg?v=3" />
    <img alt="End-to-end ZONOS3-Mini audiobook throughput on NVIDIA L4 comparing ebook2audiobook, Zyphra ZONOS3-Mini, and zonos3-audiobook" src="assets/charts/gpu-benchmarks-light.svg?v=3" width="100%" />
  </picture>
</p>

https://github.com/user-attachments/assets/a9814dab-cdd2-4031-bfd2-f1fa3c78db7f

https://github.com/user-attachments/assets/ae047d1e-77d6-4c1c-abfa-a8a4b70a79f0


### 1. Continuous CUDA batching

To generate each slice of audio, the GPU has to read the model’s entire weight matrix out of memory. Running one passage at a time leaves almost all of the GPU’s math cores idle waiting on memory; running 64 passages side by side reads those same weights once and computes the next slice for all 64 in roughly the same time.

Ordinary batching breaks down on books because paragraphs vary wildly in length—a short line of dialogue finishes while long paragraphs are still running, leaving finished slots idle. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), we keep a rolling pool of 64 active slots.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/batching-timeline-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/batching-timeline-light.svg?v=2" />
    <img alt="Continuous batching timeline comparing serial, fixed batches, and continuous batching" src="assets/charts/batching-timeline-light.svg?v=2" width="100%" />
  </picture>
</p>

Because the whole book shares one narrator voice, we also compute the voice prompt’s [KV cache](https://huggingface.co/docs/transformers/kv_cache) once on the GPU and reuse it in every slot (cutting prefill 3.1×), while [ggml-cuda](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda) INT8 Tensor Core kernels run the quantized weights directly. This change increased end-to-end speed from **6.7× to 19.4× RT**.

### 2. Async codex streams & GPU iSTFT

ZONOS3-Mini creates speech in two stages: first the language model predicts compressed audio tokens, then the Zyphra Audio Codec turns those tokens into a waveform. An [inverse short-time Fourier transform (iSTFT)](https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT) converts frequencies into audio slices and stitches them together. Once the language model sped up, this conversion became the bottleneck because that final transform bounced back to the CPU while the GPU sat waiting.

We moved the inverse FFT and overlap-add directly onto the GPU and assigned four dedicated streams so finished passages decode alongside the next batch on the same GPU. Codec wait time dropped from **13.3 s to 0.12 s**.

### 3. GPU Radix Top-K sampling

At every decode step, the model scores every possible audio token across all 64 active slots. Always picking the single highest-scoring token can get the model stuck in loops, so the decoder instead picks one of the top-k tokens at random while penalizing recent repeats. The baseline server copies the entire score table off the GPU and runs `std::nth_element` on the CPU. When running the GPU with 64 slots and a the codec running on the GPU, the per-step copy and CPU filter grew into over a third of total synthesis time.

We replaced it with a GPU [radix-select](https://en.wikipedia.org/wiki/Radix_sort) kernel. Instead of moving the 40,980 token scores to the CPU, the GPU threads select a small candidate shortlist with 192 samples, enough headroom to keep the outputs virtually identical. Sampling ran **4.6× faster**, pushing synthesis to **152.0×–167.5× RT**.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/synth-breakdown-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/synth-breakdown-light.svg?v=2" />
    <img alt="Synthesis time breakdown across CPU and GPU iSTFT and Top-K" src="assets/charts/synth-breakdown-light.svg?v=2" width="100%" />
  </picture>
</p>

### 4. Parallel, overlapped M4B encoding

Once GPU synthesis time fell dramatically, single-threaded FFmpeg AAC encoding became 65% of total job time. Splitting at silence boundaries across 8 CPU cores cut encoding **4.4×**.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/job-14m-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/job-14m-light.svg?v=2" />
    <img alt="14-minute test book wall time dropping from 43.2s to 12.0s" src="assets/charts/job-14m-light.svg?v=2" width="100%" />
  </picture>
</p>

Even with 8-core encoding, a full 6.1-hour novel exposed one last serial bottleneck: the L4 finished synthesis but sat completely idle for 160 seconds while the CPU encoded the M4B. Instead of waiting for synthesis to finish, we synthesize a small sample first so the EBU R128 gain is known early, and AAC-encode each completed segment on spare CPU cores while the GPU keeps generating at `B=64`.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/novel-6h-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/novel-6h-light.svg?v=2" />
    <img alt="6.1-hour novel wall time dropping from 286s to 134s" src="assets/charts/novel-6h-light.svg?v=2" width="100%" />
  </picture>
</p>

## Quickstart

Convert an EPUB into a chaptered M4B with the prebuilt multi-arch CUDA image (~1.5 GiB, supports RTX 30xx/40xx/50xx, L4, A100, and H100; weights bundled):

```bash
docker run --rm --gpus all -v "$(pwd)/books:/books" \
  ghcr.io/hectorrguez/zonos3-audiobook:latest /books/my-book.epub -o /books/my-book.m4b --voice rupert
```

- **Bundled voices:** `rupert` (English UK) and `savannah` (English US) — or pass `--voice-codes /books/voice.codes.npy --language en_us` (or `--voice-embedding`) for any custom speaker file.
- **Resumable runs:** add `--work-dir /books/work` to checkpoint chunks across restarts.
