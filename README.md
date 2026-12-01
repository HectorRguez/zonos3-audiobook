# zonos3-audiobook

High-throughput **EPUB → chaptered M4B** audiobook engine built on [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) ([Hugging Face weights](https://huggingface.co/Zyphra/ZONOS3-Mini), Apache 2.0).

| Metric | Measured on 1× NVIDIA L4 (72 W, 8 vCPU) |
| :--- | :--- |
| **End-to-end speed** | **~164× real-time** (6.1h novel → finished M4B in **2.2 min**; ~3.5–4 min for a 10h book) |
| **Synthesis speed** | **167×–182× real-time** (24× faster than upstream `servers/ggml` at 6.7× E2E) |
| **Peak GPU memory** | **~2.7 GiB VRAM** at `B=64` — runs comfortably on **8 GB consumer RTX GPUs** (RTX 3060 / 4060 and up) |
| **Container footprint** | **~1.46 GB** compressed · **zero PyTorch runtime** (standalone C++/CUDA + FFmpeg) |
| **Cloud GPU cost** | **~$0.03–$0.05 per 10-hour audiobook** on [RunPod](https://www.runpod.io/pricing) or [Modal](https://modal.com/pricing) L4 (1.8×–2.6× cheaper per book than an H100) |

<p align="center">
  <a href="https://audioepub.com/en/">
    <img src="assets/audioepub-preview.png" alt="AudioEPUB — EPUB to M4B audiobook" width="760" />
  </a>
  <br />
  <sub>Powers <a href="https://audioepub.com/en/">audioepub.com</a> — free public-domain M4B samples available to listen to and download on the site.</sub>
</p>

---

## From 7× to 164× Real-Time: End-to-End ZONOS3-Mini on a Single L4

[Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) ([Hugging Face](https://huggingface.co/Zyphra/ZONOS3-Mini)) scores the highest among open voice models on ZTTS2-Eval with a compact architecture (~886M total / ~100M active MoE parameters) small enough to run comfortably on a single GPU.

The upstream C++/ggml server (`servers/ggml` in [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini)) is built to minimize time-to-first-audio for live speech. Audiobooks want the opposite: maximum end-to-end throughput. On a single NVIDIA L4, we pushed generation from **6.7× to ~164× real-time**—turning a 6.1-hour novel into a chaptered, EBU R128-mastered M4B in **2.2 minutes**. *(Upstream also ships an [SGLang-Omni](https://github.com/sgl-project/sglang-omni) backend targeting H100/H200 clusters at up to ~457× RT raw synthesis, while this engine reaches 167×–182× RT synthesis and ~164× RT end-to-end on a 72 W L4 in ~2.7 GiB VRAM—and scales even higher on desktop RTX cards.)*

### 1. Continuous CUDA batching

To generate one tiny slice of audio, the GPU has to read the model’s entire weight matrix out of memory. Running one passage at a time leaves almost all of the GPU’s math cores idle waiting on memory; running 64 passages side by side reads those same weights once and computes the next slice for all 64 in roughly the same time.

Ordinary batching breaks down on books because paragraphs vary wildly in length—a short line of dialogue finishes while long paragraphs are still running, leaving finished slots idle. With [continuous batching](https://www.usenix.org/conference/osdi22/presentation/yu), our C++ `zonos3-batch` engine keeps a rolling pool of 64 active slots: the instant any passage finishes, its slot is immediately refilled with the next waiting paragraph. Scheduling longer passages first lets short lines neatly backfill the tail.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/batching-timeline-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/batching-timeline-light.svg" />
    <img alt="Continuous batching timeline comparing serial, fixed batches, and continuous batching" src="assets/charts/batching-timeline-light.svg" width="720" />
  </picture>
</p>

Because the whole book shares one narrator voice, we also compute the voice prompt’s [KV cache](https://huggingface.co/docs/transformers/kv_cache) once on the GPU and reuse it in every slot (cutting prefill 3.1×), while [ggml-cuda](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda) INT8 Tensor Core kernels run the quantized weights directly. Replacing two upstream HTTP `zonos3-server` workers jumped synthesis from **10.4× to 75.0× RT** (and end-to-end speed from **6.7× to 19.4× RT**) while using less VRAM.

### 2. Async ZAC streams & GPU iSTFT

ZONOS3-Mini creates speech in two stages: first the language model predicts compressed audio tokens, then the ZAC acoustic decoder turns those tokens into a waveform. The final step is an [inverse short-time Fourier transform (iSTFT)](https://en.wikipedia.org/wiki/Short-time_Fourier_transform#Inverse_STFT), which converts frequency frames back into overlapping audio slices and stitches them together. Once the language model sped up 7×, ZAC became the bottleneck because that final transform bounced back to the CPU while the GPU sat waiting.

We gave ZAC four dedicated [CUDA streams](https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#streams) so finished passages decode alongside the next batch, captured the decoder work into [CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/) to eliminate launch overhead, and moved the inverse FFT and overlap-add directly onto the GPU. Codec wait time dropped from **13.3 s to 0.12 s**, lifting synthesis to **123.1× RT**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/zac-wait-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/zac-wait-light.svg" />
    <img alt="ZAC codec wait time dropping from 13.3s to 0.12s" src="assets/charts/zac-wait-light.svg" width="720" />
  </picture>
</p>

### 3. GPU Radix Top-K sampling

At every decode step, the model scores every possible audio token across all 64 active slots and picks the next token from the top candidates ([top-k / nucleus sampling](https://arxiv.org/abs/1904.09751)). Once ZAC stopped stalling, copying all of those raw scores off the GPU every step so the CPU could find the winners with `std::nth_element` quietly grew into over a third of total synthesis time.

We replaced it with a GPU [radix-select](https://en.wikipedia.org/wiki/Radix_sort) kernel. Instead of sorting the entire vocabulary, GPU threads filter scores a few bits at a time in parallel until only the top candidates remain—with enough headroom to keep repetition penalties mathematically exact—then copy only those tiny winner lists back to the CPU. Sampling ran **4.6× faster**, pushing synthesis to **152.0×–167.5× RT** on our test book—and up to **182× RT** on full novels.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/synth-breakdown-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/synth-breakdown-light.svg" />
    <img alt="Synthesis time breakdown across CPU and GPU iSTFT and Top-K" src="assets/charts/synth-breakdown-light.svg" width="720" />
  </picture>
</p>

### 4. Shorter sentence chunks

An 11-point chunk-size sweep overturned the usual advice to merge passages big. Long chunks create fewer items to fill the 64-slot batch, leave GPU slots idle waiting on long stragglers, and grow each slot’s KV cache—cutting throughput by 20%. Splitting at sentence boundaries around 350–450 characters kept the batch full, sped up synthesis, and gave consistent pause rhythm across sentences, paragraphs, and chapters.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/chunk-curve-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/chunk-curve-light.svg" />
    <img alt="Synthesis speed versus max chunk characters peaking at 350 to 450 characters" src="assets/charts/chunk-curve-light.svg" width="720" />
  </picture>
</p>

### 5. Parallel, overlapped M4B encoding

Once GPU synthesis fell below 10 seconds on our test book, single-threaded FFmpeg AAC encoding became 65% of total job time. Splitting at silence boundaries across CPU cores and remuxing losslessly into an M4B cut encoding **4.4×**—leaving room for breath and edge trimming, smooth fades, and book-wide [EBU R128](https://tech.ebu.ch/publications/r128) loudness mastering so every chapter plays at one steady, natural volume without pumping silence.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/job-14m-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/job-14m-light.svg" />
    <img alt="14-minute test book wall time dropping from 43.2s to 12.0s" src="assets/charts/job-14m-light.svg" width="720" />
  </picture>
</p>

Even with 4-core encoding, a full 6.1-hour novel exposed one last serial bottleneck: the L4 finished synthesis in 121 seconds, then sat completely idle for 160 seconds while the CPU encoded the M4B—capping end-to-end speed at 76.8× RT. Instead of waiting for synthesis to finish, we split the book into pause-bounded segments, synthesize a small loudness sample first so the EBU R128 gain is known early, and AAC-encode each completed segment on spare CPU cores while the GPU keeps generating at `B=64`. Rounding each segment’s trailing pause to whole [AAC frames](https://en.wikipedia.org/wiki/Advanced_Audio_Coding) lets them join losslessly with exact timing and silent boundaries.

Running CPU encoding alongside GPU synthesis surfaced two sneaky contention traps. First, CUDA’s default spin-wait kept CPU cores busy waiting on the GPU; switching to [blocking sync](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__DEVICE.html) freed half the engine’s CPU load. Second, exceeding a container’s real [cgroup CPU quota](https://docs.kernel.org/admin-guide/cgroup-v2.html) stalls every thread—including the one feeding the GPU. Reading the real quota and stepping the worker to 8 vCPU let 83 of 93 segments finish encoding during synthesis, cutting post-synthesis wait from **160 s to 14 s** and more than doubling end-to-end speed from **76.8× to ~164× RT**.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/novel-6h-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/novel-6h-light.svg" />
    <img alt="6.1-hour novel wall time dropping from 286s to 134s" src="assets/charts/novel-6h-light.svg" width="720" />
  </picture>
</p>

### End-to-end speed, step by step

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/e2e-waterfall-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/e2e-waterfall-light.svg" />
    <img alt="End-to-end speed progression from 6.7x to 164x real-time" src="assets/charts/e2e-waterfall-light.svg" width="720" />
  </picture>
</p>

---

## Cloud GPU Economics: L4 vs. H100 (Modal & RunPod)

If you don't have a local NVIDIA GPU—or want bursty, pay-per-second audiobook rendering—deploying this container on an **NVIDIA L4** via [RunPod](https://www.runpod.io/pricing) or [Modal](https://modal.com/pricing) is dramatically cheaper per book than renting an **NVIDIA H100** running [SGLang-Omni](https://github.com/sgl-project/sglang-omni).

An H100 SXM5 has 11× the memory bandwidth (3,350 vs. 300 GB/s), draws ~10× the power (700 W vs. 72 W), and costs **5×–7× more per hour**, yet peaks around **~2.5×–2.7×** higher raw synthesis throughput (457× vs. 167–182× RT). Even comparing our **full end-to-end mastered M4B speed (~164× RT)** against H100’s **peak synthesis-only number (457× RT)**, an L4 delivers **1.8×–2.6× more audio per dollar**—about **$0.03–$0.05 for a full 10-hour novel**:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/charts/gpu-economics-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/charts/gpu-economics-light.svg" />
    <img alt="Audiobook hours generated per dollar on NVIDIA L4 versus NVIDIA H100 across RunPod and Modal" src="assets/charts/gpu-economics-light.svg" width="720" />
  </picture>
</p>

| Platform | Setup | GPU Rate | Throughput | 10h Book Time | Cost / 10h Book | Audio-Hrs / $1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **[RunPod Pod](https://www.runpod.io/pricing)** *(Secure)* | **L4 + `zonos3-audiobook`** | **~$0.49/hr** | **~164× E2E** | **~3.7 min** | **~$0.030** | **~335 hrs/$** |
| [RunPod Pod](https://www.runpod.io/pricing) *(Secure)* | H100 SXM5 + `SGLang-Omni` | ~$3.49/hr | 457× synth* | ~1.3 min* | ~$0.076* | ~131 hrs/$ |
| **[RunPod Serverless](https://www.runpod.io/pricing)** *(Flex)* | **L4 + `zonos3-audiobook`** | **~$0.75/hr** | **~164× E2E** | **~3.7 min** | **~$0.046** | **~219 hrs/$** |
| [RunPod Serverless](https://www.runpod.io/pricing) *(Flex)* | H100 + `SGLang-Omni` | ~$5.39/hr | 457× synth* | ~1.3 min* | ~$0.118* | ~85 hrs/$ |
| **[Modal Serverless](https://modal.com/pricing)** | **L4 + `zonos3-audiobook`** | **~$0.80/hr** | **~164× E2E** | **~3.7 min** | **~$0.049** | **~205 hrs/$** |
| [Modal Serverless](https://modal.com/pricing) | H100 SXM5 + `SGLang-Omni` | ~$3.95/hr | 457× synth* | ~1.3 min* | ~$0.086* | ~116 hrs/$ |

<sub>*H100 figures reflect Zyphra’s published peak raw synthesis throughput (457× RT) before mastering, AAC encoding, or container cold starts; GPU-only compute rates (CPU/RAM/storage meters vary by provider). Because `zonos3-audiobook` has no PyTorch runtime and ships as a ~1.46 GB image, serverless cold starts are also much smaller and faster to pull.</sub>

### Running locally on consumer RTX GPUs

Everything above was measured on a power-limited datacenter **NVIDIA L4** (72 W, 300 GB/s memory bandwidth, Ada Lovelace `sm_89`). Because peak VRAM is only **~2.7 GiB at `B=64`**, the engine fits comfortably even on **8 GB consumer GPUs** (RTX 3060 / 4060)—and higher-tier desktop RTX cards bring significantly more memory bandwidth and power headroom than an L4:

- **RTX 3060 (360 GB/s) / RTX 4060 (272 GB/s):** Same ballpark as the L4, running `B=64` easily inside 8–12 GB VRAM.
- **RTX 3070 / 4070 (448–504 GB/s):** 1.5–1.7× the L4’s memory bandwidth with 3× the power budget.
- **RTX 3090 / 4080 / 4090 (717–1,008 GB/s):** Same Ada `sm_89` silicon family on RTX 40xx with **2.4–3.4× the memory bandwidth** and 4–6× the TDP—expect synthesis to run well past the L4’s 182× RT, at which point your **CPU core count** (for parallel AAC encoding) becomes the end-to-end ceiling.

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

The build compiles `zonos3-batch`, pre-packs `backbone-ptq.gguf` (`F16 → Q8_0` output head) and `zac-keep2.gguf` (`F32 → F16` RVQ tables) for a ~1.46 GB runtime image, and fetches the two official Apache 2.0 English voices (`Rupert` UK and `Savannah` US) from [Zyphra/ZONOS3-Mini on Hugging Face](https://huggingface.co/Zyphra/ZONOS3-Mini).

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

## Upstream & References

- Model & official runtimes: [Zyphra/ZONOS3-Mini (GitHub)](https://github.com/Zyphra/ZONOS3-Mini) · [Zyphra/ZONOS3-Mini (Hugging Face)](https://huggingface.co/Zyphra/ZONOS3-Mini)
- Datacenter H100/H200 serving backend: [sgl-project/sglang-omni](https://github.com/sgl-project/sglang-omni)
- CUDA tensor/quantization kernels: [ggml-org/llama.cpp (`ggml-cuda`)](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cuda)

## License

Apache License 2.0 — see [LICENSE](LICENSE). Built on [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (Apache 2.0).
