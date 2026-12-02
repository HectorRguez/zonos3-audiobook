# zonos3-audiobook


[Zyphra/ZONOS3-Mini](https://huggingface.co/Zyphra/ZONOS3-Mini) scores the highest among open voice models on ZTTS2-Eval with 886M total parameters and a MoE architecture that fits on a single GPU.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/gpu-benchmarks-dark.svg?v=3" />
    <source media="(prefers-color-scheme: light)" srcset="assets/gpu-benchmarks-light.svg?v=3" />
    <img alt="End-to-end ZONOS3-Mini audiobook throughput on NVIDIA L4 comparing ebook2audiobook, Zyphra ZONOS3-Mini, and zonos3-audiobook" src="assets/gpu-benchmarks-light.svg?v=3" width="100%" />
  </picture>
</p>

<sub>All rows run `Zyphra/ZONOS3-Mini` end-to-end (EPUB → M4B) on a single NVIDIA L4 (8 CPU, 16 GiB RAM, warm local weights). [ebook2audiobook](https://github.com/DrewThomasson/ebook2audiobook) `v26.12.1` (`cu135`) shows steady-state throughput excluding ~42 s startup on Modal L4 (*The War of the Worlds* Ch. I–II; `5.3×` incl. startup; `zonos3-audiobook` measured `160×` on the full 6.5 h novel on Modal L4 and `164×` on Cloud Run L4). [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (`6.7×`) is 2 parallel upstream `zonos3-server` workers on L4.</sub>

The baseline server ([Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini)) is built to minimize time-to-first-audio for live speech. The best open-source solutions like [ebook2audiobook](https://github.com/DrewThomasson/ebook2audiobook) handle pretty much any combination of model, hardware, and language, but they are not specifically optimized for ZONOS3-Mini on NVIDIA GPUs.

If I am renting a power-efficient GPU like an L4 and paying by the minute, I want maximum throughput.

### 1. Continuous CUDA batching

To generate each slice of audio, the GPU has to read the model’s entire weight matrix out of memory. Running one passage at a time leaves almost all of the GPU’s math cores idle waiting on memory; running 64 passages side by side reads those same weights once and computes the next slice for all 64 in roughly the same time.

Ordinary batching breaks down on books because paragraphs vary wildly in length—a short line of dialogue finishes while long paragraphs are still running, leaving finished slots idle. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), we keep a rolling pool of 64 active slots.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/batching-timeline-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/batching-timeline-light.svg?v=2" />
    <img alt="Continuous batching timeline comparing serial, fixed batches, and continuous batching" src="assets/batching-timeline-light.svg?v=2" width="100%" />
  </picture>
</p>

Because the whole book shares one narrator voice, we also compute the voice prompt’s [KV cache](https://huggingface.co/docs/transformers/kv_cache) once on the GPU and reuse it in every slot (cutting prefill 3.1×), while [ggml-cuda](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda) INT8 Tensor Core kernels run the quantized weights directly. This change increased end-to-end speed from **6.7× to 19.4× RT**.

### 2. Async codec streams & GPU iSTFT

ZONOS3-Mini creates speech in two stages: first the language model predicts compressed audio tokens, then the Zyphra Audio Codec (ZAC) turns those tokens into a waveform. An [inverse short-time Fourier transform (iSTFT)](https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT) converts frequencies into audio slices and stitches them together. Once the language model sped up, this conversion became the bottleneck because that final transform bounced back to the CPU while the GPU sat waiting.

We moved the inverse FFT and overlap-add directly onto the GPU and assigned four dedicated streams so finished passages decode alongside the next batch on the same GPU. Codec wait time dropped from **13.3 s to 0.12 s**.

### 3. GPU Radix Top-K sampling

At every decode step, the model scores every possible audio token across all 64 active slots. Always picking the single highest-scoring token can get the model stuck in loops, so the decoder instead picks one of the top-k tokens at random while penalizing recent repeats. The baseline server copies the entire score table off the GPU and runs `std::nth_element` on the CPU. With 64 active slots and the codec moved onto the GPU, the per-step copy and CPU filter grew into over a third of total synthesis time.

We replaced it with a GPU [radix-select](https://en.wikipedia.org/wiki/Radix_sort) kernel. Instead of moving 40,980 scores per slot (~2.6M across 64 slots) to the CPU, GPU threads select a shortlist of the top 192 candidates from each codebook—enough headroom above the 96-frame repetition window to keep the outputs mathematically identical.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/synth-breakdown-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/synth-breakdown-light.svg?v=2" />
    <img alt="Synthesis time breakdown across CPU and GPU iSTFT and Top-K" src="assets/synth-breakdown-light.svg?v=2" width="100%" />
  </picture>
</p>

### 4. Parallel, overlapped M4B encoding

Once GPU synthesis dropped to ~2 minutes on a full novel, serial FFmpeg AAC encoding became the final bottleneck: the L4 finished synthesis and sat completely idle while the CPU encoded the M4B. Instead of waiting for synthesis to finish, we split the book at silence boundaries, synthesize a small sample first so the loudness gain is known early, and AAC-encode completed segments across spare CPU cores while the GPU keeps generating at `B=64`.

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/novel-6h-dark.svg?v=2" />
    <source media="(prefers-color-scheme: light)" srcset="assets/novel-6h-light.svg?v=2" />
    <img alt="6.1-hour novel wall time dropping from 286s to 134s" src="assets/novel-6h-light.svg?v=2" width="100%" />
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

## Samples

https://github.com/user-attachments/assets/a9814dab-cdd2-4031-bfd2-f1fa3c78db7f

https://github.com/user-attachments/assets/ae047d1e-77d6-4c1c-abfa-a8a4b70a79f0
