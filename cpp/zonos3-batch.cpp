// High-throughput continuous-batching C++ CUDA driver for offline ZONOS3-Mini audiobook generation.
// Replaces HTTP zonos3-server + per-request JSON/WAV overhead with:
//   - Parallel cold-boot loading of backbone + ZAC + in-process zyphra-textnorm
//   - Bit-exact GPU speaker+condition prefix caching (computed once per voice)
//   - Dynamic tight KV slot_cap (4-5x smaller than server's hardcoded 6144)
//   - Multi-slot batched suffix prefill with last-row output-head slicing
//   - Continuous batching with multi-threaded CPU sampling + CUDA Graph replay
//   - Pull-based persistent-stream ZAC GPU/CPU workers (100% CUDA Graph cache hits)
//   - Atomic 44.1 kHz PCM16 WAV writes with inline SHA-256 + NDJSON progress events on stdout
#include "compat.h"
#include "backend-device.h"
#include "json.hpp"
#include "model-paths.h"
#include "server/textnorm.h"
#include "wav.h"
#include "zac.h"
#include "zonos3-generation.h"
#include "zonos3-sampler.h"
#include "zonos3.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <dlfcn.h>
#include <sys/resource.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;
using steady_clock = std::chrono::steady_clock;

static std::atomic<bool> g_stop_requested{false};

static void on_signal(int) {
    g_stop_requested.store(true);
}

// ----------------------------------------------------------------------------- Minimal SHA-256 (FIPS 180-4)

namespace {

struct Sha256 {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint64_t bitlen = 0;
    uint8_t buf[64]{};
    size_t buflen = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void transform(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t) block[i * 4] << 24) | ((uint32_t) block[i * 4 + 1] << 16) |
                   ((uint32_t) block[i * 4 + 2] << 8) | (uint32_t) block[i * 4 + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t * data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buf[buflen++] = data[i];
            if (buflen == 64) {
                transform(buf);
                bitlen += 512;
                buflen = 0;
            }
        }
    }

    std::string hex() {
        bitlen += (uint64_t) buflen * 8;
        buf[buflen++] = 0x80;
        if (buflen > 56) {
            while (buflen < 64) buf[buflen++] = 0;
            transform(buf);
            buflen = 0;
        }
        while (buflen < 56) buf[buflen++] = 0;
        for (int i = 7; i >= 0; --i) buf[buflen++] = (uint8_t) (bitlen >> (i * 8));
        transform(buf);
        static constexpr char HEX[] = "0123456789abcdef";
        std::string out(64, '0');
        for (int i = 0; i < 8; ++i) {
            for (int j = 0; j < 8; ++j) {
                out[i * 8 + j] = HEX[(state[i] >> (28 - j * 4)) & 0xf];
            }
        }
        return out;
    }
};

std::string sha256_hex(const uint8_t * data, size_t len) {
    Sha256 h;
    h.update(data, len);
    return h.hex();
}

// ----------------------------------------------------------------------------- Lightweight CPU Parallel-For Pool

class CpuPool {
public:
    explicit CpuPool(int n_threads) {
        n_threads = std::max(1, n_threads);
        workers_.reserve((size_t) (n_threads - 1));
        for (int i = 1; i < n_threads; ++i) {
            workers_.emplace_back([this, i] { worker_loop(i); });
        }
    }
    ~CpuPool() {
        {
            std::lock_guard<std::mutex> lk(m_);
            stop_ = true;
            ++gen_;
        }
        cv_start_.notify_all();
        for (auto & th : workers_) if (th.joinable()) th.join();
    }

    int size() const { return (int) workers_.size() + 1; }

    template <typename Fn>
    void parallel_for(int count, Fn && fn) {
        if (count <= 1 || workers_.empty()) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        const int n_threads = std::min(count, size());
        if (n_threads <= 1) {
            for (int i = 0; i < count; ++i) fn(i);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(m_);
            task_ = [&](int tid) {
                const int lo = (count * tid) / n_threads;
                const int hi = (count * (tid + 1)) / n_threads;
                for (int i = lo; i < hi; ++i) fn(i);
            };
            active_workers_ = n_threads - 1;
            done_workers_ = 0;
            ++gen_;
        }
        cv_start_.notify_all();
        task_(0);
        std::unique_lock<std::mutex> lk(m_);
        cv_done_.wait(lk, [&] { return done_workers_ >= active_workers_; });
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        for (;;) {
            std::function<void(int)> fn;
            bool run = false;
            {
                std::unique_lock<std::mutex> lk(m_);
                cv_start_.wait(lk, [&] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                if (tid <= active_workers_) {
                    fn = task_;
                    run = true;
                }
            }
            if (run) {
                fn(tid);
                std::lock_guard<std::mutex> lk(m_);
                if (++done_workers_ >= active_workers_) cv_done_.notify_one();
            }
        }
    }

    std::vector<std::thread> workers_;
    std::mutex m_;
    std::condition_variable cv_start_, cv_done_;
    std::function<void(int)> task_;
    uint64_t gen_ = 0;
    int active_workers_ = 0;
    int done_workers_ = 0;
    bool stop_ = false;
};

// ----------------------------------------------------------------------------- Data Structures

struct PassageJob {
    int index = 0;
    int chapter = 0;
    std::string raw_text;
    std::string norm_text;
    std::string language;
    std::string voice_codes_path;
    std::string voice_embedding_path;
    std::string out_path;
    uint32_t base_seed = 0;
    int attempt = 0;
    size_t trimmed_chars = 0;
    bool has_best_take = false;
    double best_audio_s = 0.0;
    int best_eos_frame = -1;
    std::vector<int32_t> best_codes;

    zonos3_prompt prompt;
    std::vector<float> idf; // [n_rows * W]
};

struct ActiveSlot {
    int job_id = -1; // index into jobs vector
    zonos3_slot slot;
    std::unique_ptr<zonos3_sampler> smp;
    std::vector<int32_t> codes; // [prefill + generated, ncb]
    std::vector<float> logits;  // [av * ncb] (used for step 0 prefill logits only)
    bool has_full_logits = true;
    int eos_frame = -1;
};

struct ZacWork {
    int job_id = -1;
    int index = 0;
    int prefill_frames = 0;
    int eos_frame = -1;
    int attempt = 0;
    std::string out_path;
    std::vector<int32_t> codes;
};

double elapsed_s(steady_clock::time_point t0) {
    return std::chrono::duration<double>(steady_clock::now() - t0).count();
}

size_t utf8_trimmed_chars(const std::string & s) {
    size_t start = 0, end = s.size();
    while (start < end && (unsigned char) s[start] <= 0x20) ++start;
    while (end > start && (unsigned char) s[end - 1] <= 0x20) --end;
    size_t cp = 0;
    for (size_t i = start; i < end; ++i) {
        if (((unsigned char) s[i] & 0xC0) != 0x80) ++cp;
    }
    return cp;
}

bool duration_plausible(double seconds, size_t spoken_chars) {
    if (seconds <= 0.0) return false;
    if (spoken_chars >= 25) {
        const double min_s = std::max(0.35, (double) spoken_chars / 48.0);
        const double max_s = std::max(16.0, (double) spoken_chars / 2.5);
        if (seconds < min_s || seconds > max_s) return false;
    }
    return true;
}

bool atomic_write_file(const std::string & path, const uint8_t * data, size_t nbytes) {
    const std::string tmp = path + ".part";
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) return false;
    const bool ok = fwrite(data, 1, nbytes, f) == nbytes && fclose(f) == 0;
    if (!ok) {
        remove(tmp.c_str());
        return false;
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        remove(tmp.c_str());
        return false;
    }
    return true;
}

struct VoiceData {
    std::vector<int32_t> codes;
    std::vector<float> embedding;
};

// CPU seconds (user, system) consumed by this process so far; lets the worker see how much of
// the instance's vCPU budget synthesis leaves free for overlapped AAC encoding.
void process_cpu_seconds(double & user_s, double & sys_s) {
    user_s = sys_s = 0.0;
#ifndef _WIN32
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        user_s = (double) ru.ru_utime.tv_sec + (double) ru.ru_utime.tv_usec / 1e6;
        sys_s = (double) ru.ru_stime.tv_sec + (double) ru.ru_stime.tv_usec / 1e6;
    }
#endif
}

// Optional CUDA host-sync policy (ZONOS3_CUDA_SYNC=spin|yield|blocking). The runtime default spins a
// full vCPU in every thread that waits on the GPU; "blocking" sleeps instead so concurrent CPU work
// (AAC encoding) gets those cycles. Resolved via dlsym so the build needs no CUDA headers, and it must
// run before ggml creates the CUDA context.
void apply_cuda_sync_policy() {
#ifndef _WIN32
    const char * mode = getenv("ZONOS3_CUDA_SYNC");
    if (!mode || !*mode) return;
    unsigned int flags = 0;
    const std::string m = mode;
    if (m == "spin") flags = 0x01;           // cudaDeviceScheduleSpin
    else if (m == "yield") flags = 0x02;     // cudaDeviceScheduleYield
    else if (m == "blocking") flags = 0x04;  // cudaDeviceScheduleBlockingSync
    else {
        fprintf(stderr, "zonos3-batch: ignoring unknown ZONOS3_CUDA_SYNC=%s\n", mode);
        return;
    }
    using set_flags_fn = int (*)(unsigned int);
    auto fn = (set_flags_fn) dlsym(RTLD_DEFAULT, "cudaSetDeviceFlags");
    if (!fn) {
        fprintf(stderr, "zonos3-batch: cudaSetDeviceFlags unavailable; ZONOS3_CUDA_SYNC=%s ignored\n", mode);
        return;
    }
    const int rc = fn(flags);
    fprintf(stderr, "zonos3-batch: CUDA sync policy %s (rc=%d)\n", mode, rc);
#endif
}

void usage(const char * a0) {
    fprintf(stderr,
            "usage: %s --model <backbone.gguf> --zac <zac.gguf> --manifest <jobs.json> --out-dir <dir>\n"
            "  [--voice-codes <file.codes.npy>] [--voice-embedding <file.embedding.npy>]\n"
            "  [--language <es|en_us|en_gb>] [--batch N] [--zac-threads N] [--max-frames N]\n"
            "  [--order longest|shortest|fifo] [--no-textnorm] [--no-prefix-cache] [--stop-file PATH] [--cpu]\n",
            a0);
}

} // namespace

int main(int argc, char ** argv) {
#ifndef _WIN32
    signal(SIGTERM, on_signal);
    signal(SIGINT, on_signal);
    signal(SIGPIPE, SIG_IGN);
#endif
    const auto t_program0 = steady_clock::now();

    std::string model_path, zac_path, manifest_path, out_dir;
    std::string default_voice_codes, default_voice_emb, default_lang = "es", order = "longest", stop_file;
    int batch_size = 32;
    int zac_threads = 4;
    int max_frames = 1000;
    bool use_gpu = true;
    bool do_textnorm = true;
    bool use_prefix_cache = true;

    auto next_val = [&](int & i) -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = next_val(i);
        else if (a == "--zac" && i + 1 < argc) zac_path = next_val(i);
        else if (a == "--manifest" && i + 1 < argc) manifest_path = next_val(i);
        else if (a == "--out-dir" && i + 1 < argc) out_dir = next_val(i);
        else if (a == "--voice-codes" && i + 1 < argc) default_voice_codes = next_val(i);
        else if (a == "--voice-embedding" && i + 1 < argc) default_voice_emb = next_val(i);
        else if (a == "--language" && i + 1 < argc) default_lang = next_val(i);
        else if (a == "--batch" && i + 1 < argc) batch_size = std::max(1, atoi(next_val(i)));
        else if (a == "--zac-threads" && i + 1 < argc) zac_threads = std::max(1, atoi(next_val(i)));
        else if (a == "--max-frames" && i + 1 < argc) max_frames = std::max(64, atoi(next_val(i)));
        else if (a == "--order" && i + 1 < argc) order = next_val(i);
        else if (a == "--stop-file" && i + 1 < argc) stop_file = next_val(i);
        else if (a == "--no-textnorm") do_textnorm = false;
        else if (a == "--no-prefix-cache") use_prefix_cache = false;
        else if (a == "--cpu") use_gpu = false;
        else if (a == "--gpu") use_gpu = true;
        else {
            usage(argv[0]);
            return 1;
        }
    }

    if (model_path.empty() || zac_path.empty() || manifest_path.empty() || out_dir.empty()) {
        usage(argv[0]);
        return 1;
    }
    fs::create_directories(out_dir);

    // 1. Parse job manifest
    std::vector<PassageJob> jobs;
    {
        std::ifstream f(manifest_path);
        if (!f) {
            fprintf(stderr, "zonos3-batch: cannot open manifest '%s'\n", manifest_path.c_str());
            return 1;
        }
        json doc = json::parse(f);
        if (!doc.is_array()) {
            fprintf(stderr, "zonos3-batch: manifest must be a JSON array\n");
            return 1;
        }
        jobs.reserve(doc.size());
        for (const auto & item : doc) {
            PassageJob j;
            j.index = item.at("index").get<int>();
            j.chapter = item.value("chapter", 0);
            j.raw_text = item.at("text").get<std::string>();
            j.base_seed = (uint32_t) item.value("seed", (uint64_t) 42);
            j.language = item.value("language", default_lang);
            j.voice_codes_path = item.value("voice_codes", default_voice_codes);
            j.voice_embedding_path = item.value("voice_embedding", default_voice_emb);
            if (item.contains("out_path") && item["out_path"].is_string() && !item["out_path"].get<std::string>().empty()) {
                j.out_path = item["out_path"].get<std::string>();
            } else {
                char buf[32];
                snprintf(buf, sizeof(buf), "%06d.wav", j.index);
                j.out_path = (fs::path(out_dir) / buf).string();
            }
            j.trimmed_chars = utf8_trimmed_chars(j.raw_text);
            jobs.push_back(std::move(j));
        }
    }
    if (jobs.empty()) {
        printf("{\"event\":\"done\",\"audio_s\":0,\"synth_s\":0,\"boot_s\":0}\n");
        fflush(stdout);
        return 0;
    }

    // 2. Initialize backend device once on main thread, then load backbone + ZAC + run textnorm IN PARALLEL!
    const auto t_load0 = steady_clock::now();
    if (use_gpu) apply_cuda_sync_policy();
    ggml_backend_dev_t dev = zonos3_backend_device(use_gpu);
    if (!dev) {
        fprintf(stderr, "zonos3-batch: no ggml backend device available\n");
        return 1;
    }
    if (use_gpu && !zonos3_backend_is_gpu(dev)) {
        fprintf(stderr, "zonos3-batch: GPU requested but no CUDA device found\n");
        return 1;
    }

    zonos3_model model;
    zac_model zac_main;
    bool ok_model = false, ok_zac = false;
    double load_model_s = 0.0, load_zac_s = 0.0, norm_s = 0.0;

    std::thread th_model([&] {
        const auto t0 = steady_clock::now();
        ok_model = zonos3_model_load(model, model_path.c_str(), use_gpu);
        load_model_s = elapsed_s(t0);
    });
    std::thread th_zac([&] {
        const auto t0 = steady_clock::now();
        ok_zac = zac_load(zac_main, zac_path.c_str(), use_gpu);
        load_zac_s = elapsed_s(t0);
    });

    // Run text normalization + load voice files on CPU concurrently while GPUs load GGUFs!
    std::map<std::string, VoiceData> voices;
    std::string voice_err;
    {
        const auto t0 = steady_clock::now();
        if (do_textnorm) {
            zs::TextNormalizer tn;
            for (auto & j : jobs) {
                j.norm_text = tn.normalize(j.raw_text, j.language);
            }
        } else {
            for (auto & j : jobs) j.norm_text = j.raw_text;
        }
        for (const auto & j : jobs) {
            const std::string key = j.voice_codes_path + "|" + j.voice_embedding_path;
            if (voices.count(key)) continue;
            VoiceData vd;
            if (!j.voice_codes_path.empty()) {
                if (!mp_load_reference_codes(j.voice_codes_path, vd.codes, voice_err,
                                             zonos3_generation().reference_max_frames)) {
                    break;
                }
            } else if (!j.voice_embedding_path.empty()) {
                if (!mp_load_speaker_embedding(j.voice_embedding_path, vd.embedding, voice_err)) {
                    break;
                }
            }
            voices.emplace(key, std::move(vd));
        }
        norm_s = elapsed_s(t0);
    }

    th_model.join();
    th_zac.join();
    const double load_s = elapsed_s(t_load0);
    if (!ok_model || !ok_zac || !voice_err.empty()) {
        if (!voice_err.empty()) fprintf(stderr, "zonos3-batch: %s\n", voice_err.c_str());
        zac_free(zac_main);
        zonos3_model_free(model);
        return 1;
    }

    // 3. Build prompts for all jobs and determine exact dynamic slot_cap + uniform voice prefix cache eligibility
    const auto t_init0 = steady_clock::now();
    const int ncb = (int) model.hp.n_codebooks;
    const int av = (int) model.hp.audio_vocab;
    const int W = ncb + 1;
    const int silence_prefill = zonos3_generation().silence_prefill_default_frames;

    int max_prompt_rows = 0;
    std::string first_voice_key;
    bool uniform_voice = true;
    for (size_t i = 0; i < jobs.size(); ++i) {
        auto & j = jobs[i];
        const std::string key = j.voice_codes_path + "|" + j.voice_embedding_path;
        if (i == 0) first_voice_key = key;
        else if (key != first_voice_key) uniform_voice = false;

        const VoiceData & vd = voices.at(key);
        zonos3_prompt_options opt;
        if (!vd.codes.empty()) {
            opt.reference_codes = vd.codes.data();
            opt.reference_frames = (int) (vd.codes.size() / (size_t) ncb);
        } else if (!vd.embedding.empty()) {
            opt.speaker_embedding = vd.embedding.data();
        }
        opt.silence_prefill_frames = silence_prefill;
        std::string err;
        if (!zonos3_build_prompt(model, j.norm_text, opt, j.prompt, &err)) {
            fprintf(stderr, "zonos3-batch: prompt build failed for chunk %d: %s\n", j.index, err.c_str());
            zac_free(zac_main);
            zonos3_model_free(model);
            return 1;
        }
        j.idf.assign(j.prompt.ids.begin(), j.prompt.ids.end());
        max_prompt_rows = std::max(max_prompt_rows, j.prompt.n_rows);
    }

    const int B = std::min(batch_size, (int) jobs.size());
    const int needed_cap = std::min((int) model.hp.n_ctx_train, max_prompt_rows + max_frames);
    zonos3_batch_features bfeat;
    {
        const char * env_tk = getenv("ZONOS3_GPU_TOPK");
        const bool gpu_topk = use_gpu && !(env_tk && env_tk[0] == '0');
        // Exact bound: top_k(80) + rep_window(96) + 16 margin = 192 guarantees 100% mathematical parity.
        if (gpu_topk) {
            const auto & smp_def = zonos3_generation().sampling;
            bfeat.gpu_topk_k = std::min((int) model.hp.codebook_size, smp_def.topk + smp_def.repetition_window + 16);
        }
    }
    zonos3_batch_ctx bc;
    if (!zonos3_batch_init(bc, model, B, needed_cap, {}, bfeat)) {
        fprintf(stderr, "zonos3-batch: zonos3_batch_init(B=%d, cap=%d) failed\n", B, needed_cap);
        zac_free(zac_main);
        zonos3_model_free(model);
        return 1;
    }
    const double init_s = elapsed_s(t_init0);

    // 4. Build bit-exact GPU speaker+condition prefix cache ONCE if all jobs share one voice!
    zonos3_prefix_cache prefix_cache;
    int prefix_len = 0;
    double prefix_s = 0.0;
    if (use_prefix_cache && uniform_voice && jobs[0].prompt.speaker_rows + (int) model.hp.n_cond > 0) {
        const auto tp0 = steady_clock::now();
        const int plen = jobs[0].prompt.speaker_rows + (int) model.hp.n_cond;
        if (plen > 0 && plen < jobs[0].prompt.n_rows) {
            if (zonos3_prefix_build(bc, jobs[0].idf.data(), plen, jobs[0].prompt.cond, prefix_cache)) {
                prefix_len = plen;
            } else {
                fprintf(stderr, "zonos3-batch: warning: prefix cache build failed; falling back to full prefill\n");
            }
        }
        prefix_s = elapsed_s(tp0);
    }

    // 5. Spawn ZAC GPU/CPU worker threads (each with its own zac_clone + ONE persistent zac_stream!)
    const int n_zac = std::min(zac_threads, std::max(1, (int) jobs.size()));
    std::vector<zac_model> zac_lanes((size_t) n_zac);
    for (int i = 0; i < n_zac; ++i) {
        if (!zac_clone(zac_lanes[i], zac_main)) {
            fprintf(stderr, "zonos3-batch: zac_clone(%d) failed\n", i);
            for (int k = 0; k < i; ++k) zac_free(zac_lanes[k]);
            zonos3_prefix_free(prefix_cache);
            zonos3_batch_free(bc);
            zac_free(zac_main);
            zonos3_model_free(model);
            return 1;
        }
    }

    const double boot_s = elapsed_s(t_program0);
    fprintf(stderr,
            "zonos3-batch: ready in %.2fs (load=%.2fs [lm=%.2fs zac=%.2fs norm=%.2fs] init=%.2fs prefix=%.2fs [len=%d]) "
            "B=%d slot_cap=%d gpu_topk=%d zac_lanes=%d zac_gpu_istft=%d jobs=%zu order=%s\n",
            boot_s, load_s, load_model_s, load_zac_s, norm_s, init_s, prefix_s, prefix_len,
            B, bc.slot_cap, bc.gpu_topk_k, n_zac, (int) zac_main.use_gpu_istft, jobs.size(), order.c_str());

    // Pull-based shared ZAC work queue
    std::mutex zac_mtx, out_mtx;
    std::condition_variable zac_cv;
    std::deque<ZacWork> zac_q;
    bool zac_eof = false;
    std::atomic<bool> zac_failed{false};
    std::atomic<double> total_audio_s{0.0};
    std::atomic<int> chunks_written{0};
    const int sr = zac_main.sample_rate;
    const float gain = zac_output_gain(zac_main, -1.0);
    const int64_t samples_per_frame = zac_samples_per_frame(zac_main);

    std::vector<std::thread> zac_workers;
    zac_workers.reserve((size_t) n_zac);
    for (int lane_idx = 0; lane_idx < n_zac; ++lane_idx) {
        zac_workers.emplace_back([&, lane_idx] {
            zac_model & zm = zac_lanes[lane_idx];
            zac_stream st; // ONE persistent stream per worker thread -> constant kv_id -> 100% CUDA Graph cache hits!
            std::vector<float> pcm;
            for (;;) {
                ZacWork task;
                {
                    std::unique_lock<std::mutex> lk(zac_mtx);
                    zac_cv.wait(lk, [&] { return !zac_q.empty() || zac_eof || zac_failed.load(); });
                    if (zac_failed.load()) return;
                    if (zac_q.empty()) {
                        if (zac_eof) return;
                        continue;
                    }
                    task = std::move(zac_q.front());
                    zac_q.pop_front();
                }

                const int H = (int) task.codes.size() / ncb;
                const int E = std::min(task.eos_frame >= 0 ? task.eos_frame : H, H - (ncb - 1));
                if (E <= task.prefill_frames) {
                    fprintf(stderr, "zonos3-batch: zac chunk %d has no decodable frames (E=%d, prefill=%d)\n",
                            task.index, E, task.prefill_frames);
                    zac_failed.store(true);
                    return;
                }

                zac_stream_reset(st);
                pcm.clear();
                pcm.reserve((size_t) E * (size_t) samples_per_frame);
                if (!zac_stream_decode_whole(zm, st, task.codes.data(), H, E, pcm)) {
                    fprintf(stderr, "zonos3-batch: zac decode failed for chunk %d\n", task.index);
                    zac_failed.store(true);
                    return;
                }

                const size_t skip = (size_t) task.prefill_frames * (size_t) samples_per_frame;
                if (skip > 0 && skip < pcm.size()) {
                    pcm.erase(pcm.begin(), pcm.begin() + skip);
                } else if (skip >= pcm.size()) {
                    fprintf(stderr, "zonos3-batch: zac chunk %d empty after skipping prefill\n", task.index);
                    zac_failed.store(true);
                    return;
                }
                if (gain != 1.0f) {
                    for (float & v : pcm) v *= gain;
                }
                zonos3_soft_limit(pcm.data(), pcm.size());

                const std::vector<uint8_t> wav = wav_pcm16_bytes(pcm, sr);
                const std::string sha = sha256_hex(wav.data(), wav.size());
                if (!atomic_write_file(task.out_path, wav.data(), wav.size())) {
                    fprintf(stderr, "zonos3-batch: failed writing %s\n", task.out_path.c_str());
                    zac_failed.store(true);
                    return;
                }

                const int64_t frames = (int64_t) pcm.size();
                const double dur = (double) frames / (double) sr;
                {
                    std::lock_guard<std::mutex> lk(out_mtx);
                    total_audio_s.store(total_audio_s.load() + dur);
                    chunks_written.fetch_add(1);
                    json ev = {
                        {"event", "chunk"},
                        {"index", task.index},
                        {"frames", frames},
                        {"sha256", sha},
                        {"audio_s", std::round(dur * 1000.0) / 1000.0},
                        {"attempt", task.attempt},
                    };
                    const std::string line = ev.dump();
                    fwrite(line.data(), 1, line.size(), stdout);
                    fputc('\n', stdout);
                    fflush(stdout);
                }
            }
        });
    }

    // 6. Order pending jobs (longest-first minimizes tail stragglers in continuous batching)
    std::deque<int> pending;
    {
        std::vector<int> ids(jobs.size());
        std::iota(ids.begin(), ids.end(), 0);
        if (order == "longest") {
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
                return jobs[a].prompt.n_rows > jobs[b].prompt.n_rows;
            });
        } else if (order == "chapter") {
            // Chapter-ascending, longest-first within each chapter: keeps continuous batch full
            // while completing early chapters quickly so CPU AAC encoding overlaps with GPU synth!
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
                if (jobs[a].chapter != jobs[b].chapter) return jobs[a].chapter < jobs[b].chapter;
                return jobs[a].prompt.n_rows > jobs[b].prompt.n_rows;
            });
        } else if (order == "shortest") {
            std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) {
                return jobs[a].prompt.n_rows < jobs[b].prompt.n_rows;
            });
        }
        for (int id : ids) pending.push_back(id);
    }

    // 7. Continuous batching backbone loop!
    const auto t_synth0 = steady_clock::now();
    double cpu_user0 = 0.0, cpu_sys0 = 0.0;
    process_cpu_seconds(cpu_user0, cpu_sys0);
    const int n_cpu_threads = std::min(4, std::max(1, (int) std::thread::hardware_concurrency()));
    CpuPool sample_pool(n_cpu_threads);
    const zonos3_sampling base_sp; // registry defaults (temp=0.75, topk=80, top_p=0.69, rep_penalty=2.4)

    std::vector<std::unique_ptr<ActiveSlot>> slots((size_t) B);
    std::vector<zonos3_slot *> step_ptrs;
    step_ptrs.reserve((size_t) B);
    std::vector<int> active_indices;
    active_indices.reserve((size_t) B);

    double prefill_s = 0.0, decode_s = 0.0, sample_s = 0.0;
    int64_t total_steps = 0, total_slot_steps = 0;
    int retries = 0;
    bool stopped = false;
    bool backbone_failed = false;

    auto check_stop = [&]() -> bool {
        if (g_stop_requested.load()) return true;
        if (!stop_file.empty() && fs::exists(stop_file)) return true;
        return false;
    };

    while (!backbone_failed && !zac_failed.load()) {
        if ((total_steps & 7) == 0 && check_stop()) {
            stopped = true;
            break;
        }

        // (a) Admit ALL free slots in one batched multi-slot extend!
        if (!pending.empty()) {
            std::vector<zonos3_extend_item> extend_items;
            std::vector<int> admitted_slots;
            const auto tp0 = steady_clock::now();
            for (int s_idx = 0; s_idx < B && !pending.empty(); ++s_idx) {
                if (slots[s_idx]) continue;
                const int jid = pending.front();
                pending.pop_front();
                PassageJob & pj = jobs[jid];

                auto as = std::make_unique<ActiveSlot>();
                as->job_id = jid;
                as->slot = zonos3_slot{};
                as->slot.index = s_idx;
                as->slot.active = true;
                as->slot.n_past = pj.prompt.n_rows;
                as->slot.prefill = pj.prompt.prefill_frames;
                as->codes = zonos3_prefill_codes(model, pj.prompt);
                as->codes.reserve((size_t) (pj.prompt.prefill_frames + max_frames) * (size_t) ncb);
                as->logits.assign((size_t) av * (size_t) ncb, 0.0f);

                zonos3_sampling sp = base_sp;
                sp.seed = (uint32_t) (((uint64_t) pj.base_seed + (uint64_t) pj.attempt * 7919ULL) % 2147483647ULL);
                as->smp = std::make_unique<zonos3_sampler>(sp, model.hp);

                if (prefix_len > 0) {
                    if (!zonos3_prefix_restore(bc, s_idx, prefix_cache)) {
                        backbone_failed = true;
                        break;
                    }
                    zonos3_extend_item item;
                    item.slot = s_idx;
                    item.ids = pj.idf.data() + (size_t) prefix_len * (size_t) W;
                    item.n = pj.prompt.n_rows - prefix_len;
                    item.position = prefix_len;
                    item.cond = &pj.prompt.cond;
                    item.out_logits = as->logits.data();
                    extend_items.push_back(item);
                } else {
                    if (!zonos3_batch_slot_prefill(bc, s_idx, pj.idf.data(), pj.prompt.n_rows,
                                                   pj.prompt.cond, as->logits.data())) {
                        backbone_failed = true;
                        break;
                    }
                }
                slots[s_idx] = std::move(as);
                admitted_slots.push_back(s_idx);
            }
            if (!backbone_failed && !extend_items.empty()) {
                if (!zonos3_batch_multi_extend(bc, extend_items)) {
                    backbone_failed = true;
                }
            }
            prefill_s += elapsed_s(tp0);
            if (backbone_failed) break;
        }

        // (b) Collect active slots; exit when all done
        active_indices.clear();
        for (int i = 0; i < B; ++i) {
            if (slots[i] && !slots[i]->slot.done) active_indices.push_back(i);
        }
        if (active_indices.empty()) break;

        // (c) Sample one frame per active slot (parallel across CPU cores; zero-copy GPU Top-K!)
        {
            const auto ts0 = steady_clock::now();
            const int na = (int) active_indices.size();
            sample_pool.parallel_for(na, [&](int idx) {
                ActiveSlot & as = *slots[active_indices[idx]];
                const int budget = std::min(max_frames, bc.slot_cap - jobs[as.job_id].prompt.n_rows);
                if (!as.has_full_logits && bc.gpu_topk_k > 0) {
                    zonos3_slot_sample_topk(model, as.slot, *as.smp, bc, as.codes, budget, {});
                } else {
                    const float * src = as.has_full_logits ? as.logits.data() : zonos3_batch_slot_logits(bc, as.slot.index);
                    zonos3_slot_sample(model, as.slot, *as.smp, src, as.codes, budget, {});
                }
                as.eos_frame = as.slot.eos_frame;
            });
            sample_s += elapsed_s(ts0);
        }

        // (d) Evict finished slots, validate duration before ZAC, retry anomalous takes, enqueue ZAC
        for (int i = 0; i < B; ++i) {
            if (!slots[i] || !slots[i]->slot.done) continue;
            ActiveSlot & as = *slots[i];
            PassageJob & pj = jobs[as.job_id];
            const int H = (int) as.codes.size() / ncb;
            const int E = std::min(as.eos_frame >= 0 ? as.eos_frame : H, H - (ncb - 1));
            const int audio_frames = E - pj.prompt.prefill_frames;
            const double audio_s = (double) audio_frames / ZONOS3_FRAME_RATE;

            const size_t spoken_chars = std::max(pj.trimmed_chars, utf8_trimmed_chars(pj.norm_text));
            const double expected_s = std::max(0.5, (double) spoken_chars / 15.0);
            if (audio_s > 0.0 &&
                (!pj.has_best_take || std::abs(audio_s - expected_s) < std::abs(pj.best_audio_s - expected_s))) {
                pj.has_best_take = true;
                pj.best_audio_s = audio_s;
                pj.best_eos_frame = as.eos_frame;
                pj.best_codes = as.codes;
            }

            if (!duration_plausible(audio_s, spoken_chars)) {
                if (pj.attempt < 2) {
                    ++pj.attempt;
                    ++retries;
                    fprintf(stderr, "zonos3-batch: chunk %d anomalous duration (%.2fs for %zu chars); retry %d/2\n",
                            pj.index, audio_s, spoken_chars, pj.attempt);
                    pending.push_front(as.job_id);
                    slots[i].reset();
                    continue;
                }
                if (pj.has_best_take) {
                    fprintf(stderr, "zonos3-batch: chunk %d kept best take after 3 attempts (%.2fs for %zu chars)\n",
                            pj.index, pj.best_audio_s, spoken_chars);
                    as.codes = std::move(pj.best_codes);
                    as.eos_frame = pj.best_eos_frame;
                    pj.has_best_take = false;
                } else {
                    fprintf(stderr, "zonos3-batch: chunk %d failed duration check after 3 attempts (%.2fs for %zu chars)\n",
                            pj.index, audio_s, spoken_chars);
                    backbone_failed = true;
                    slots[i].reset();
                    break;
                }
            }
            pj.best_codes.clear();
            pj.best_codes.shrink_to_fit();

            ZacWork work;
            work.job_id = as.job_id;
            work.index = pj.index;
            work.prefill_frames = pj.prompt.prefill_frames;
            work.eos_frame = as.eos_frame;
            work.attempt = pj.attempt;
            work.out_path = pj.out_path;
            work.codes = std::move(as.codes);
            {
                std::lock_guard<std::mutex> lk(zac_mtx);
                zac_q.push_back(std::move(work));
            }
            zac_cv.notify_one();
            slots[i].reset();
        }
        if (backbone_failed) break;

        // If any slot just freed up and more jobs are waiting, loop back immediately to refill before stepping!
        // Wait: if we admit right away, newly admitted slots sample from their prefill logits on the next tick
        // while existing slots step now OR we step existing slots first so they don't wait for prefill!
        // Stepping existing slots BEFORE refilling? No: if we refill on the top of the next loop, existing
        // slots step right here at full width, and if slots freed up we refill them at top of next loop!
        // (Even better: only step if there are still-active slots.)
        step_ptrs.clear();
        for (int i = 0; i < B; ++i) {
            if (slots[i] && !slots[i]->slot.done && !slots[i]->slot.next_ids.empty()) {
                step_ptrs.push_back(&slots[i]->slot);
            }
        }
        if (!step_ptrs.empty()) {
            const auto td0 = steady_clock::now();
            if (!zonos3_batch_step(bc, step_ptrs)) {
                fprintf(stderr, "zonos3-batch: zonos3_batch_step failed\n");
                backbone_failed = true;
                break;
            }
            decode_s += elapsed_s(td0);
            ++total_steps;
            total_slot_steps += (int64_t) step_ptrs.size();

            // Zero-copy: stepped slots read directly from bc's GPU Top-K (or bc.h_logits) on the next tick.
            for (zonos3_slot * sp : step_ptrs) {
                slots[sp->index]->has_full_logits = false;
            }
        }
    }

    // 8. Signal ZAC workers to drain remaining items and join
    const auto t_zac_wait0 = steady_clock::now();
    {
        std::lock_guard<std::mutex> lk(zac_mtx);
        zac_eof = true;
    }
    zac_cv.notify_all();
    for (auto & th : zac_workers) if (th.joinable()) th.join();
    const double zac_wait_s = elapsed_s(t_zac_wait0);
    const double synth_s = elapsed_s(t_synth0);
    double cpu_user1 = 0.0, cpu_sys1 = 0.0;
    process_cpu_seconds(cpu_user1, cpu_sys1);
    const double synth_cpu_s = (cpu_user1 - cpu_user0) + (cpu_sys1 - cpu_sys0);
    const double synth_vcpus = synth_s > 0.0 ? synth_cpu_s / synth_s : 0.0;

    size_t vram_free = 0, vram_total = 0;
    if (use_gpu) ggml_backend_dev_memory(dev, &vram_free, &vram_total);
    const double vram_used_mib = vram_total >= vram_free ? (double) (vram_total - vram_free) / (1024.0 * 1024.0) : 0.0;
    const double vram_total_mib = (double) vram_total / (1024.0 * 1024.0);
    const int saved_slot_cap = bc.slot_cap;
    const int saved_gpu_topk = bc.gpu_topk_k;
    const bool saved_gpu_istft = zac_main.use_gpu_istft;

    // Cleanup in reverse ownership order
    for (auto & zm : zac_lanes) zac_free(zm);
    zonos3_prefix_free(prefix_cache);
    zonos3_batch_free(bc);
    zac_free(zac_main);
    zonos3_model_free(model);

    const bool ok = !backbone_failed && !zac_failed.load();
    const double audio_s = total_audio_s.load();
    const double rtf = audio_s > 0.0 ? synth_s / audio_s : 0.0;
    const double rt_x = synth_s > 0.0 ? audio_s / synth_s : 0.0;
    const double avg_batch = total_steps > 0 ? (double) total_slot_steps / (double) total_steps : 0.0;

    fprintf(stderr,
            "zonos3-batch: DONE ok=%d stopped=%d chunks=%d/%zu audio=%.2fs synth=%.2fs (%.2fx RT, RTF=%.4f) | "
            "boot=%.2fs prefill=%.2fs decode=%.2fs sample=%.2fs zac_wait=%.2fs | "
            "steps=%lld frames=%lld avg_batch=%.1f retries=%d vram=%.0f/%.0f MiB | synth_cpu=%.2fs (%.2f vCPU)\n",
            (int) ok, (int) stopped, chunks_written.load(), jobs.size(), audio_s, synth_s, rt_x, rtf,
            boot_s, prefill_s, decode_s, sample_s, zac_wait_s,
            (long long) total_steps, (long long) total_slot_steps, avg_batch, retries,
            vram_used_mib, vram_total_mib, synth_cpu_s, synth_vcpus);

    if (ok) {
        json done = {
            {"event", "done"},
            {"stopped", stopped},
            {"chunks", chunks_written.load()},
            {"audio_s", std::round(audio_s * 1000.0) / 1000.0},
            {"boot_s", std::round(boot_s * 1000.0) / 1000.0},
            {"load_s", std::round(load_s * 1000.0) / 1000.0},
            {"load_model_s", std::round(load_model_s * 1000.0) / 1000.0},
            {"load_zac_s", std::round(load_zac_s * 1000.0) / 1000.0},
            {"norm_s", std::round(norm_s * 1000.0) / 1000.0},
            {"init_s", std::round(init_s * 1000.0) / 1000.0},
            {"prefix_s", std::round(prefix_s * 1000.0) / 1000.0},
            {"prefill_s", std::round(prefill_s * 1000.0) / 1000.0},
            {"decode_s", std::round(decode_s * 1000.0) / 1000.0},
            {"sample_s", std::round(sample_s * 1000.0) / 1000.0},
            {"zac_wait_s", std::round(zac_wait_s * 1000.0) / 1000.0},
            {"synth_s", std::round(synth_s * 1000.0) / 1000.0},
            {"rt_x", std::round(rt_x * 100.0) / 100.0},
            {"rtf", std::round(rtf * 10000.0) / 10000.0},
            {"steps", total_steps},
            {"total_frames", total_slot_steps},
            {"avg_batch", std::round(avg_batch * 100.0) / 100.0},
            {"retries", retries},
            {"slot_cap", saved_slot_cap},
            {"batch", B},
            {"gpu_topk_k", saved_gpu_topk},
            {"zac_gpu_istft", saved_gpu_istft},
            {"zac_lanes", n_zac},
            {"vram_used_mib", std::round(vram_used_mib)},
            {"vram_total_mib", std::round(vram_total_mib)},
            {"synth_cpu_s", std::round(synth_cpu_s * 1000.0) / 1000.0},
            {"synth_vcpus", std::round(synth_vcpus * 100.0) / 100.0},
        };
        const std::string line = done.dump();
        fwrite(line.data(), 1, line.size(), stdout);
        fputc('\n', stdout);
        fflush(stdout);
    }

    return ok ? 0 : 1;
}
