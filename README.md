# zonos3-audiobook

High-throughput **EPUB → 44.1 kHz chaptered M4B** audiobook engine powered by [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (Apache 2.0).

Built for offline whole-book throughput on a single NVIDIA GPU with **zero PyTorch runtime**, a **~1.46 GB** container image, book-wide **EBU R128 (−18 LUFS)** mastering, embedded cover art, and frame-exact chapter markers compatible with Apple Books, BookPlayer, Smart AudioBook Player, and Audiobookshelf.

On a single **NVIDIA L4 (24 GB, 72 W TDP, 8 vCPU)**, `zonos3-audiobook` pushes finished end-to-end M4B generation from **6.7× to ~164× real-time** — turning a **6.1-hour novel into a mastered chaptered `.m4b` in ~2.2 minutes** (~3.5–4 minutes for a 10-hour novel).

> **Note on the baseline & SGLang-Omni:** The 6.7× RT end-to-end (10.4× RT synthesis) baseline is upstream `Zyphra/ZONOS3-Mini`'s official C++/ggml HTTP server (`servers/ggml`, 2 workers on one L4). Upstream also ships an [SGLang-Omni](https://github.com/Zyphra/ZONOS3-Mini) backend targeting always-on H100/H200 clusters (reported up to ~457× RT synthesis on a 700 W / 3,350 GB/s H100); `zonos3-audiobook` targets the opposite regime — minimal-footprint, zero-PyTorch (~1.46 GB image), single-GPU offline EPUB→M4B generation, hitting **167×–182× RT synthesis (~164× RT E2E)** on a 72 W / 300 GB/s NVIDIA L4.

---

## Why It's Fast

Full technical breakdown, roofline audit, and ablations live in **[docs/optimization.md](docs/optimization.md)**.

| Stage | End-to-End ×RT | What Changed |
| :--- | ---: | :--- |
| Upstream `zonos3-server` (×2, C++/ggml) | **6.7×** | Baseline HTTP workers + single-threaded FFmpeg |
| 1. Continuous CUDA batching (`B=64`) | **19.4×** | Lean C++ `zonos3-batch`, GPU speaker-prefix KV cache, INT8 MMQ Tensor Cores |
| 2. Async ZAC streams & GPU iSTFT | **52.4×** | 4 persistent CUDA streams + CUDA Graphs + GPU radix-23 iRFFT + 4-core AAC |
| 3. GPU Radix Top-K sampling | **69.0×** | Warp-parallel GPU radix-select (`K=192`) replacing CPU `std::nth_element` |
| 4. Shorter sentence chunks (`≤420` chars) | **76.8×** *(full novel)* | Better batch occupancy, smaller per-slot KV cache, deterministic pause rhythm |
| 5. Overlapped segment M4B encoding (8 vCPU) | **~164×** *(full novel)* | CUDA blocking sync + cgroup quota awareness + AAC encoding overlapped with GPU synth |

### Audio & EPUB Quality
- **Pure-Python EPUB 2/3 parser** (`zonos3_audiobook/epub.py`): extracts OPF spine order, real TOC chapter titles (`nav.xhtml` / `toc.ncx`), author metadata, and cover art; cleans Spanish dialogue *rayas* (`—`), stray ellipses, and decorative scene dividers (`* * *`).
- **Natural pacing & edge cleanup:** trims dead chunk silence and detached trailing breath artifacts, applies 18 ms raised-cosine boundary fades, and inserts structured pauses across sentences, paragraphs, headings, scene breaks, and chapters.
- **Book-wide EBU R128 mastering:** samples up to 120 evenly spaced chunks to apply one constant linear gain hitting **−18.0 LUFS** (`alimiter` at −2.5 dBFS, zero silence pumping).
- **Frame-exact chaptered M4B:** segment-parallel ADTS AAC encoding aligned to 1024-sample AAC frames and losslessly muxed (`-c:a copy -movflags +faststart`).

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

The build compiles `zonos3-batch`, pre-packs `backbone-ptq.gguf` (`F16 → Q8_0` output head) and `zac-keep2.gguf` (`F32 → F16` RVQ tables), and bundles the 6 official Apache 2.0 Spanish & English voices from `Zyphra/ZONOS3-Mini`.

### 2. Convert an EPUB to M4B

```bash
docker run --rm --gpus all \
  -v "$(pwd)/books:/books" \
  zonos3-audiobook /books/my-book.epub -o /books/my-book.m4b --voice rupert
```

Or with Docker Compose:

```bash
mkdir -p books && cp my-book.epub books/
docker compose run --rm zonos3-audiobook /books/my-book.epub -o /books/my-book.m4b --voice rodrigo
```

### 3. Built-in voices & custom voices

List built-in official Apache 2.0 voices:

```bash
docker run --rm zonos3-audiobook --list-voices
```

| Alias | Voice ID | Language |
| :--- | :--- | :--- |
| `rodrigo` | `zonos3-rodrigo-es` | Spanish (`es`) |
| `ximena` | `zonos3-ximena-es` | Spanish (`es`) |
| `rupert` | `zonos3-rupert-en` | English UK (`en_gb`) |
| `imogen` | `zonos3-imogen-en` | English UK (`en_gb`) |
| `wyatt` | `zonos3-wyatt-en` | English US (`en_us`) |
| `savannah` | `zonos3-savannah-en` | English US (`en_us`) |

Use your own precomputed ZONOS3-Mini voice clone (`.codes.npy` or `.embedding.npy`):

```bash
docker run --rm --gpus all \
  -v "$(pwd)/books:/books" \
  zonos3-audiobook /books/my-book.epub -o /books/my-book.m4b \
  --voice-codes /books/my_narrator.codes.npy --language es
```

Resumable conversion (checkpoints verified WAV chunks to `--work-dir`):

```bash
zonos3-audiobook book.epub -o book.m4b --voice savannah --work-dir ./work-book
```

---

## Python Package & Development

The Python EPUB parser, chunker, EBU R128 mastering pipeline, and overlapped M4B encoder can also be installed standalone (requires `ffmpeg` + `ffprobe` on `PATH` and a built `zonos3-batch` binary for GPU synthesis):

```bash
pip install -e ".[dev]"
pytest -q
```

See **[docs/optimization.md](docs/optimization.md)** for the full CUDA & M4B pipeline write-up and **[docs/preprocessing.md](docs/preprocessing.md)** for EPUB extraction details.

---

## Hosted Version

Don't have an NVIDIA GPU or prefer not to build CUDA containers? This engine powers **[audioepub.com](https://audioepub.com)** — free public-domain classics to test the voices, pay-as-you-go (€0.19/hr, no subscription), EU zero-retention processing, and downloadable DRM-free `.m4b` files.

## License

Apache License 2.0 — see [LICENSE](LICENSE). Built on top of [Zyphra/ZONOS3-Mini](https://github.com/Zyphra/ZONOS3-Mini) (Apache 2.0).
