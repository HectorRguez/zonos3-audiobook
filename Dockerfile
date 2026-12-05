# Multi-stage CUDA 12.6 lean offline batch image for Zyphra/ZONOS3-Mini (Apache 2.0)
# Override CUDA_ARCH for your GPU, e.g.:
#   RTX 40xx / NVIDIA L4 (Ada):  --build-arg CUDA_ARCH=89-real  (default)
#   RTX 30xx (Ampere):           --build-arg CUDA_ARCH=86-real
#   A100 (Ampere):               --build-arg CUDA_ARCH=80-real
#   H100 (Hopper):               --build-arg CUDA_ARCH=90-real
#   Multi-arch (30xx/40xx/H100): --build-arg CUDA_ARCH="80;86;89;90"
FROM nvidia/cuda:12.6.3-devel-ubuntu24.04 AS builder

ARG CUDA_ARCH=89-real
ARG ZONOS3_COMMIT=a50e14117d99181ba7f28047b451ba03ba1a09a9
# ZAC decoder variant: 'full' (unpruned 80-layer zac.gguf, default) or 'keep2' (pruned 10-layer zac-keep2.gguf)
ARG ZAC_VARIANT=full

ENV DEBIAN_FRONTEND=noninteractive
RUN rm -f /etc/apt/sources.list.d/cuda*.list /etc/apt/sources.list.d/nvidia*.list \
    && apt-get update && apt-get install -y --no-install-recommends \
    git cmake build-essential curl ca-certificates pkg-config libssl-dev python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Rust toolchain for third_party/zyphra-textnorm
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
ENV PATH="/root/.cargo/bin:${PATH}"

# Clone Zyphra/ZONOS3-Mini at pinned Apache 2.0 commit + required submodules only
WORKDIR /src
RUN git init zonos3 \
    && cd zonos3 \
    && git remote add origin https://github.com/Zyphra/ZONOS3-Mini.git \
    && git fetch --depth 1 origin "${ZONOS3_COMMIT}" \
    && git checkout FETCH_HEAD \
    && git submodule update --init --depth 1 servers/ggml/ggml third_party/zyphra-textnorm

# Download unquantized LM safetensors + selected ZAC GGUF + official English voice .codes.npy references
# (PyTorch CPU + converter dependencies stay strictly in the builder stage and never enter runtime.)
RUN pip3 install --no-cache-dir --break-system-packages --extra-index-url https://download.pytorch.org/whl/cpu torch==2.6.0 \
    && pip3 install --no-cache-dir --break-system-packages "huggingface_hub>=0.25" gguf==0.19.0 numpy pyyaml safetensors tokenizers omegaconf soundfile "pydantic>=2" fastapi \
    && pip3 install --no-cache-dir --break-system-packages --no-deps /src/zonos3/model \
    && mkdir -p /models-raw \
    && ZAC_FILE=$([ "${ZAC_VARIANT}" = "keep2" ] && echo "zac-keep2.gguf" || echo "zac.gguf") \
    && python3 -c "from huggingface_hub import snapshot_download; snapshot_download('Zyphra/ZONOS3-Mini', local_dir='/models-raw', allow_patterns=['lm/zonos3_mini/*', 'lm/zonos3_mini/tokenizer/*', 'lm/zonos3_mini/text_rows/*', 'registries/*', 'gguf/${ZAC_FILE}', 'gguf/voices/English/Savannah_en-American_F_1.codes.npy', 'gguf/voices/English/Rupert_en-British_M_1.codes.npy'])"

# Apply the L4 throughput patch (batch driver support, GPU sampler, fused CUDA kernels; see cpp/) + prepack tool
COPY cpp/optimize.patch /src/optimize.patch
COPY cpp/zonos3-prepack.cpp /src/zonos3/servers/ggml/src/zonos3-prepack.cpp
RUN cd /src/zonos3 && git apply /src/optimize.patch && touch servers/ggml/src/zonos3-prepack.cpp servers/ggml/src/zonos3-batch.cpp

# Build ggml-cuda, zyphra-textnorm, core lib, and prepack tool
WORKDIR /src/zonos3/servers/ggml
RUN cmake -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DZONOS3_BATCH_ONLY=ON \
      -DBUILD_SHARED_LIBS=OFF \
      -DGGML_NATIVE=OFF \
      -DGGML_CUDA=ON \
      -DGGML_CUDA_GRAPHS=ON \
      -DGGML_CUDA_NCCL=OFF \
      -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" \
      -DCMAKE_C_FLAGS="-O3 -march=x86-64-v3" \
      -DCMAKE_CXX_FLAGS="-O3 -march=x86-64-v3" \
    && cmake --build build --target zonos3-batch-core zonos3-prepack -j"$(nproc)"

# Convert unquantized LM -> F16 GGUF and pre-pack ZAC decoder (F32->F16 MAT weights, zero cold-start CPU conversion)
RUN mkdir -p /models/gguf/voices/English \
    && ZAC_FILE=$([ "${ZAC_VARIANT}" = "keep2" ] && echo "zac-keep2.gguf" || echo "zac.gguf") \
    && python3 /src/zonos3/tools/convert_gguf.py lm /models-raw/lm/zonos3_mini --outtype f16 -o /models/gguf/backbone-f16.gguf \
    && ./build/zonos3-prepack "/models-raw/gguf/${ZAC_FILE}" "/models/gguf/${ZAC_FILE}" \
    && cp /models-raw/gguf/voices/English/Rupert_en-British_M_1.codes.npy /models-raw/gguf/voices/English/Savannah_en-American_F_1.codes.npy /models/gguf/voices/English/ \
    && ls -lh /models/gguf/ /models/gguf/voices/English/

# Build lean zonos3-batch driver (isolated layer for fast incremental rebuilds)
COPY cpp/zonos3-batch.cpp /src/zonos3/servers/ggml/src/zonos3-batch.cpp
RUN touch /src/zonos3/servers/ggml/src/zonos3-batch.cpp \
    && cmake --build build --target zonos3-batch -j"$(nproc)" \
    && strip build/zonos3-batch

# Collect ONLY the minimal CUDA shared libraries linked by zonos3-batch (libcuda.so.1 comes from host driver)
RUN mkdir -p /cuda-libs \
    && ldd build/zonos3-batch \
    && cp -a /usr/local/cuda/lib64/libcudart.so.12* /usr/local/cuda/lib64/libcublas.so.12* /usr/local/cuda/lib64/libcublasLt.so.12* /cuda-libs/ \
    && ls -lh /cuda-libs/

# Ultra-slim PyTorch-less Ubuntu 24.04 runtime image (~4.7 GB unpacked full / ~2.9 GB keep2)
FROM ubuntu:24.04 AS runtime

LABEL org.opencontainers.image.source="https://github.com/HectorRguez/zonos3-audiobook" \
      org.opencontainers.image.description="Fast offline EPUB-to-M4B audiobook generator powered by Zyphra ZONOS3-Mini" \
      org.opencontainers.image.licenses="Apache-2.0"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    LD_LIBRARY_PATH=/usr/local/lib/cuda

WORKDIR /app
COPY pyproject.toml README.md /app/
COPY zonos3_audiobook /app/zonos3_audiobook

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip ffmpeg ca-certificates libgomp1 \
    && pip3 install --no-cache-dir --break-system-packages /app \
    && apt-get purge -y --auto-remove python3-pip \
    && rm -rf /var/lib/apt/lists/* /root/.cache \
    && useradd -m -u 10001 worker \
    && chown -R worker:worker /app

COPY --from=builder /cuda-libs/ /usr/local/lib/cuda/
RUN echo "/usr/local/lib/cuda" > /etc/ld.so.conf.d/cuda.conf && ldconfig

# COPY --chown avoids duplicating the ~970 MB model layer in a separate RUN chown
COPY --chown=worker:worker --from=builder /models/gguf /models/gguf
COPY --from=builder /src/zonos3/servers/ggml/build/zonos3-batch /usr/local/bin/zonos3-batch

USER worker

ENTRYPOINT ["zonos3-audiobook"]
