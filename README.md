# zonos3-audiobook

High-throughput **EPUB → 44.1 kHz chaptered M4B** audiobook engine powered by [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (Apache 2.0).

<p align="center">
  <a href="https://audioepub.com/en/">
    <img src="assets/audioepub-preview.png" alt="AudioEPUB — Turn any EPUB into an M4B audiobook" width="760" />
  </a>
</p>

---

<!-- writeup:start -->

## From 7× to 164× Real-Time: End-to-End ZONOS3-Mini on a Single L4

[Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) scores the highest among open voice models on ZTTS2-Eval and it has a compact architecture small enough to run comfortably on a single GPU.

The upstream C++/ggml server (`servers/ggml`) is built to minimize time-to-first-audio for live speech. Audiobooks want the opposite: maximum end-to-end throughput. On a single NVIDIA L4, we pushed generation from 6.7× to ~164× real-time—turning a 6.1-hour novel into a chaptered audiobook in 2.2 minutes . *(Upstream also ships an SGLang-Omni backend targeting always-on H100/H200 clusters at up to ~457× RT synthesis, while we can achieve ~164× RT end-to-end on a L4.)*

### 1. Continuous CUDA batching

To generate one tiny slice of audio, the GPU has to read the model’s entire weight matrix out of memory. Running one passage at a time leaves almost all of the GPU’s math cores idle waiting on memory; running 64 passages side by side reads those same weights once and computes the next slice for all 64 in roughly the same time.

Ordinary batching breaks down on books because paragraphs vary wildly in length—a short line of dialogue finishes while long paragraphs are still running, leaving finished slots idle. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), our C++ `zonos3-batch` engine keeps a rolling pool of 64 active slots: the instant any passage finishes, its slot is immediately refilled with the next waiting paragraph. Scheduling longer passages first lets short lines neatly backfill the tail.

<!-- figure:batching-timeline:start -->
| Scheduling strategy (8 uneven passages, 4 shown slots) | Decode steps | Utilization |
| :--- | ---: | :--- |
| One passage at a time | 42 steps | 1 slot busy per model weight read |
| Fixed batches | 16 steps | Finished slots sit idle until the longest passage ends |
| **Continuous batching** | **11 steps** | Next passage refills any freed slot immediately |
<!-- figure:batching-timeline:end -->

Because the whole book shares one narrator voice, we also compute the voice prompt’s [KV cache](https://huggingface.co/docs/transformers/kv_cache) once on the GPU and reuse it in every slot (cutting prefill 3.1×), while [ggml-cuda](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda) INT8 Tensor Core kernels run the quantized weights directly. Replacing two upstream HTTP `zonos3-server` workers jumped synthesis from 10.4× to 75.0× RT (and end-to-end speed from 6.7× to 19.4× RT) while using less VRAM.

### 2. Async ZAC streams & GPU iSTFT

ZONOS3-Mini creates speech in two stages: first the language model predicts compressed audio tokens, then the ZAC acoustic decoder turns those tokens into a waveform. The final step is an [inverse short-time Fourier transform (iSTFT)](https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT), which converts frequency frames back into overlapping audio slices and stitches them together. Once the language model sped up 7×, ZAC became the bottleneck because that final transform bounced back to the CPU while the GPU sat waiting.

We gave ZAC four dedicated [CUDA streams](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#streams) so finished passages decode alongside the next batch, captured the decoder work into [CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/) to eliminate launch overhead, and moved the inverse FFT and overlap-add directly onto the GPU. Codec wait time dropped from 13.3 s to 0.12 s, lifting synthesis to 123.1× RT.

<!-- figure:zac-wait:start -->
| ZAC decoder configuration | Codec wait time |
| :--- | ---: |
| 1 stream (CPU iSTFT) | 13.3 s |
| 2 streams (CPU iSTFT) | 5.5 s |
| 4 streams (CPU iSTFT) | 2.4 s |
| **4 streams + GPU iSTFT** | **0.12 s** |
<!-- figure:zac-wait:end -->

### 3. GPU Radix Top-K sampling

At every decode step, the model scores every possible audio token across all 64 active slots and picks the next token from the top candidates ([top-k / nucleus sampling](https://arxiv.org/abs/1904.09751)). Once ZAC stopped stalling, copying all of those raw scores off the GPU every step so the CPU could find the winners with `std::nth_element` quietly grew into over a third of total synthesis time.

We replaced it with a GPU [radix-select](https://en.wikipedia.org/wiki/Radix_sort) kernel. Instead of sorting the entire vocabulary, GPU threads filter scores a few bits at a time in parallel until only the top candidates remain—with enough headroom to keep repetition penalties mathematically exact—then copy only those tiny winner lists back to the CPU. Sampling ran 4.6× faster, pushing synthesis to 152.0× RT on our test book—and up to 182× RT on full novels.

<!-- figure:synth-breakdown:start -->
| Full-book synthesis breakdown (`B=64`) | Decode | Sample | ZAC wait | Synth speed |
| :--- | ---: | ---: | ---: | ---: |
| CPU iSTFT + CPU Top-K | 15.1 s | 8.2 s | 2.37 s | 111.6× RT |
| GPU iSTFT + CPU Top-K | 13.0 s | 8.2 s | 0.19 s | 133.5× RT |
| **GPU iSTFT + GPU Top-K** | **14.5 s** | **1.8 s** | **0.08 s** | **167.5× RT** |
<!-- figure:synth-breakdown:end -->

### 4. Shorter sentence chunks

An 11-point chunk-size sweep overturned the usual advice to merge passages big. Long chunks create fewer items to fill the 64-slot batch, leave GPU slots idle waiting on long stragglers, and grow each slot’s KV cache—cutting throughput by 20%. Splitting at sentence boundaries around 350–450 characters kept the batch full, sped up synthesis, and gave consistent pause rhythm across sentences, paragraphs, and chapters.

<!-- figure:chunk-curve:start -->
| Max chunk characters | 250 | **350 (peak)** | **450 (prod)** | 600 | 750 | 900 | 1100 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthesis speed | 93.2× | **95.9×** | **94.8×** | 94.0× | 84.9× | 85.0× | 76.3× |
<!-- figure:chunk-curve:end -->

### 5. Parallel, overlapped M4B encoding

Once GPU synthesis fell below 10 seconds on our test book, single-threaded FFmpeg AAC encoding became 65% of total job time. Splitting at silence boundaries across CPU cores and remuxing losslessly into an M4B cut encoding 4.4×—leaving room for breath and edge trimming, smooth fades, and book-wide [EBU R128](https://tech.ebu.ch/publications/r128) loudness mastering so every chapter plays at one steady, natural volume without pumping silence.

<!-- figure:job-14m:start -->
| 14-minute test book wall time | Total wall time |
| :--- | ---: |
| 1-core FFmpeg | 43.2 s |
| **4-core AAC + GPU Top-K** | **12.0 s** |
<!-- figure:job-14m:end -->

Even with 4-core encoding, a full 6.1-hour novel exposed one last serial bottleneck: the L4 finished synthesis in 121 seconds, then sat completely idle for 160 seconds while the CPU encoded the M4B—capping end-to-end speed at 76.8× RT. Instead of waiting for synthesis to finish, we split the book into pause-bounded segments, synthesize a small loudness sample first so the EBU R128 gain is known early, and AAC-encode each completed segment on spare CPU cores while the GPU keeps generating at `B=64`. Rounding each segment’s trailing pause to whole [AAC frames](https://en.wikipedia.org/wiki/Advanced_Audio_Coding) lets them join losslessly with exact timing and silent boundaries.

Running CPU encoding alongside GPU synthesis surfaced two sneaky contention traps. First, CUDA’s default spin-wait kept CPU cores busy waiting on the GPU; switching to [blocking sync](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html) freed half the engine’s CPU load. Second, exceeding a container’s real [cgroup CPU quota](https://docs.kernel.org/admin-guide/cgroup-v2.html) stalls every thread—including the one feeding the GPU. Reading the real quota and stepping the worker to 8 vCPU let 83 of 93 segments finish encoding during synthesis, cutting post-synthesis wait from 160 s to 14 s and more than doubling end-to-end speed from 76.8× to ~164× RT.

<!-- figure:novel-6h:start -->
| 6.1-hour novel wall time | Synth | Post-synth encode wait | Total wall time | End-to-end ×RT |
| :--- | ---: | ---: | ---: | ---: |
| Sequential · 4 vCPU | 121 s | 160 s | 286 s | 76.8× |
| Overlapped · 4 vCPU | 116 s | 101 s | 224 s | ~98× |
| **Overlapped · 8 vCPU** | **114 s** | **14 s** | **134 s** | **~164×** |
<!-- figure:novel-6h:end -->

### End-to-end speed, step by step

<!-- figure:e2e-waterfall:start -->
| Stage | End-to-End ×RT |
| :--- | ---: |
| Upstream ZONOS3-Mini (`servers/ggml` ×2) | 6.7× |
| 1. Continuous CUDA batching | 19.4× |
| 2 + 5. GPU iSTFT & parallel AAC | 52.4× |
| 3. GPU Radix Top-K sampling | 69.0× |
| Full novel · sequential (4 vCPU) | 76.8× |
| 5. Overlapped encode (4 vCPU) | ~98× |
| **5. Overlapped encode (8 vCPU)** | **~164×** |
<!-- figure:e2e-waterfall:end -->

<!-- writeup:end -->

---

## Quickstart (Docker + NVIDIA GPU)

### 1. Build the container

Pick the `CUDA_ARCH` matching your GPU (defaults to `89-real` for NVIDIA L4 / RTX 40xx):

```bash
# RTX 40xx / NVIDIA L4 (Ada Lovelace)
docker build -t zonos3-audiobook .

# RTX 30xx (Ampere)
docker build --build-arg CUDA_ARCH=86-real -t zonos3-audiobook .

# A100 / H100
docker build --build-arg CUDA_ARCH=80-real -t zonos3-audiobook .
docker build --build-arg CUDA_ARCH=90-real -t zonos3-audiobook .
```

The build compiles `zonos3-batch`, pre-packs `backbone-ptq.gguf` (`F16 → Q8_0` output head) and `zac-keep2.gguf` (`F32 → F16` RVQ tables) for a ~1.46 GB runtime image, and fetches the two official Apache 2.0 English voices (`Rupert` UK and `Savannah` US) from `Zyphra/ZONOS3-Mini`.

### 2. Convert an EPUB to M4B

```bash
docker run --rm --gpus all \
  -v "$(pwd)/books:/books" \
  zonos3-audiobook /books/my-book.epub -o /books/my-book.m4b --voice rupert
```

Or with Docker Compose:

```bash
mkdir -p books && cp my-book.epub books/
docker compose run --rm zonos3-audiobook /books/my-book.epub -o /books/my-book.m4b --voice savannah
```

### 3. Built-in & custom voices

List bundled voices:

```bash
docker run --rm zonos3-audiobook --list-voices
```

| Alias | Voice ID | Language |
| :--- | :--- | :--- |
| `rupert` | `zonos3-rupert-en` | English UK (`en_gb`) |
| `savannah` | `zonos3-savannah-en` | English US (`en_us`) |

Bring your own precomputed ZONOS3-Mini speaker file (`.codes.npy` or `.embedding.npy`) for any supported language:

```bash
docker run --rm --gpus all \
  -v "$(pwd)/books:/books" \
  zonos3-audiobook /books/my-book.epub -o /books/my-book.m4b \
  --voice-codes /books/my_narrator.codes.npy --language en_us
```

Pass `--work-dir /books/work` to enable resumable chunk checkpointing across interrupted runs.

---

## Python Package & Development

Requires Python 3.10+ and system `ffmpeg` / `ffprobe` (`defusedxml` is the only Python runtime dependency):

```bash
pip install -e ".[dev]"
pytest -q
```

See [docs/preprocessing.md](docs/preprocessing.md) for EPUB parsing and text-normalization details.

## License

Apache License 2.0 — see [LICENSE](LICENSE). Built on [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (Apache 2.0).
