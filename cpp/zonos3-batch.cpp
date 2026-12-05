// Continuous-batching CUDA driver for offline ZONOS3-Mini audiobook generation (replaces HTTP zonos3-server):
//   - Parallel cold-boot loading of backbone + ZAC + in-process zyphra-textnorm
//   - Speaker+condition prefix KV computed once and reused when every passage shares one voice
//   - Tight dynamic KV slot_cap instead of the server's fixed 6144
//   - Continuous batching: finished slots are refilled with one batched multi-slot prefill
//   - GPU top-k + GPU sampler with one-step-ahead decode: step t+1 is launched before step t's tokens reach the host
//   - Persistent ZAC lanes (one CUDA stream each) decode finished passages next to the backbone
//   - Atomic 44.1 kHz PCM16 WAV writes with inline SHA-256 + NDJSON progress events on stdout
//   - Optional in-process mastering (60 Hz highpass -> static gain -> true-peak lookahead limiter), so the
//     encoder downstream needs no ffmpeg filter chain and no loudness probe
// Passages are synthesized in manifest order; the caller plans that order.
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
#ifndef ZONOS3_GPU_SAMPLER
#error "zonos3-batch needs a CUDA build (GGML_CUDA=ON)"
#endif
#include "ggml-cuda.h"
#include "zonos3-gpu-sampler.h"

#include <cuda_runtime_api.h>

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
#include <limits>
#include <random>
#include <memory>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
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
    std::string raw_text;
    std::string norm_text;
    std::string language;
    std::string voice_codes_path;
    std::string out_path;
    uint32_t base_seed = 0;
    int attempt = 0;
    size_t trimmed_chars = 0;
    bool has_best_take = false;
    double best_audio_s = 0.0;
    int best_eos_frame = -1;
    std::vector<int32_t> best_codes;

    float master_gain_db = NAN; // per-passage mastering gain (NAN: no mastering)

    zonos3_prompt prompt;
    std::vector<float> idf; // [n_rows * W]
};

struct ActiveSlot {
    int job_id = -1; // index into jobs vector
    zonos3_slot slot;
    std::unique_ptr<zonos3_sampler> smp;
    std::vector<int32_t> codes; // [prefill + generated, ncb]
    std::vector<float> logits;  // [av * ncb] prefill logits: the first frame is sampled on the host
    int eos_frame = -1;
    int issued = 0;      // frames whose sampling has been launched on the GPU
    uint64_t epoch = 0;  // admission id, so late tokens of an evicted slot never reach its successor
};

struct ZacWork {
    float master_gain_db = NAN; // NAN: write the decoder output unmastered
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

// ----------------------------------------------------------------------------- Mastering

// 4x oversampling interpolator for true-peak detection (BS.1770-style): Kaiser-windowed sinc, 48 taps per phase.
struct TruePeakFir {
    static constexpr int TAPS = 48, HALF = TAPS / 2, PHASES = 3; // fractional offsets 1/4, 2/4, 3/4
    float h[PHASES][TAPS];
    TruePeakFir() {
        auto bessel_i0 = [](double x) {
            double sum = 1.0, term = 1.0;
            for (int k = 1; k < 32; ++k) { term *= (x / (2.0 * k)) * (x / (2.0 * k)); sum += term; }
            return sum;
        };
        const double beta = 8.0, pi = 3.14159265358979323846;
        for (int p = 0; p < PHASES; ++p) {
            const double frac = (p + 1) / 4.0;
            double sum = 0.0;
            for (int t = 0; t < TAPS; ++t) {
                const double x = (double) (t - HALF + 1) - frac; // tap t multiplies sample i + (t - HALF + 1)
                const double sinc = std::fabs(x) < 1e-12 ? 1.0 : std::sin(pi * x) / (pi * x);
                const double r = x / (double) HALF;
                const double w = std::fabs(r) >= 1.0 ? 0.0 : bessel_i0(beta * std::sqrt(1.0 - r * r)) / bessel_i0(beta);
                h[p][t] = (float) (sinc * w);
                sum += sinc * w;
            }
            for (int t = 0; t < TAPS; ++t) h[p][t] = (float) (h[p][t] / sum);
        }
    }
    // Largest |x| over sample i and the three interpolated points between samples i and i + 1.
    float peak_after(const float * x, size_t n, size_t i) const {
        float pk = std::fabs(x[i]);
        for (int p = 0; p < PHASES; ++p) {
            float acc = 0.0f;
            for (int t = 0; t < TAPS; ++t) {
                const long j = (long) i + t - HALF + 1;
                if (j >= 0 && j < (long) n) acc += h[p][t] * x[j];
            }
            pk = std::max(pk, std::fabs(acc));
        }
        return pk;
    }
};

// Mastering applied in place to one decoded passage:
//   60 Hz RBJ highpass (Q 0.707, as ffmpeg `highpass`) -> static gain -> offline lookahead peak limiter whose
//   detector sees true (4x oversampled) peaks, so the written PCM stays at or below `ceiling_dbtp` dBTP.
// The limiter needs no attack ramp tuning: a 5 ms sliding minimum of the required gain, a 50 ms release, then a
// 5 ms box average, which never exceeds the required gain at any peak (including the first 5 ms).
void master_passage(std::vector<float> & x, int sr, float gain_db, float ceiling_dbtp) {
    const size_t n = x.size();
    if (n == 0) return;
    const double pi = 3.14159265358979323846;
    const double w0 = 2.0 * pi * 60.0 / sr, cw = std::cos(w0), alpha = std::sin(w0) / (2.0 * 0.707);
    const double a0 = 1.0 + alpha;
    const double b0 = (1.0 + cw) / 2.0 / a0, b1 = -(1.0 + cw) / a0, b2 = b0, a1 = -2.0 * cw / a0, a2 = (1.0 - alpha) / a0;
    const double g = std::pow(10.0, gain_db / 20.0);
    double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
    for (float & v : x) {
        const double in = v;
        const double y = b0 * in + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1; x1 = in; y2 = y1; y1 = y;
        v = (float) (y * g);
    }

    static const TruePeakFir fir;
    const float ceil_lin = std::pow(10.0f, ceiling_dbtp / 20.0f);
    // Inter-sample peaks of band-limited speech stay well within 6 dB of the neighbouring samples, so the
    // oversampled detector only runs where a sample pair comes within 6 dB of the ceiling.
    const float detect = ceil_lin * 0.5f;
    std::vector<float> req(n, 1.0f);
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        const float a = std::fabs(x[i]);
        const float b = i + 1 < n ? std::fabs(x[i + 1]) : 0.0f;
        if (std::max(a, b) < detect) continue;
        const float pk = fir.peak_after(x.data(), n, i);
        if (pk > ceil_lin) {
            const float r = ceil_lin / pk;
            req[i] = std::min(req[i], r);
            if (i + 1 < n) req[i + 1] = std::min(req[i + 1], r); // the interpolated peak sits between i and i + 1
            any = true;
        }
    }
    if (!any) return;

    const int la = std::max(1, sr * 5 / 1000);
    std::vector<float> g1(n);
    std::deque<size_t> dq; // sliding minimum of req over [i, i + la]
    size_t hi = 0;
    for (size_t i = 0; i < n; ++i) {
        const size_t want = std::min(n - 1, i + (size_t) la);
        while (hi <= want) {
            while (!dq.empty() && req[dq.back()] >= req[hi]) dq.pop_back();
            dq.push_back(hi);
            ++hi;
        }
        while (dq.front() < i) dq.pop_front();
        g1[i] = req[dq.front()];
    }
    const float rel = 1.0f - std::exp(-1.0f / (0.050f * (float) sr));
    float r = 1.0f;
    for (size_t i = 0; i < n; ++i) {
        r = std::min(g1[i], r + (1.0f - r) * rel);
        g1[i] = r;
    }
    // Box average over [i - la + 1, i]; values before 0 repeat g1[0] (the minimum over [0, la]).
    double acc = (double) la * g1[0];
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) acc += (double) g1[i] - (i >= (size_t) la ? g1[i - la] : g1[0]);
        x[i] *= std::min(1.0f, (float) (acc / (double) la));
    }
}

void usage(const char * a0) {
    fprintf(stderr,
            "usage: %s --model <backbone.gguf> --zac <zac.gguf> --manifest <jobs.json> --out-dir <dir>\n"
            "  [--voice-codes <file.codes.npy>] [--language <es|en_us|en_gb>] [--batch N] [--zac-threads N]\n"
            "  [--max-frames N] [--min-admit N] [--no-textnorm] [--stop-file PATH]\n"
            "  [--master-gain-db DB] [--master-ceiling-dbtp DB]\n",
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
    std::string default_voice_codes, default_lang = "es", stop_file;
    int batch_size = 256;
    int zac_threads = 2;
    int max_frames = 1000;
    bool do_textnorm = true;
    // Admission prefill only runs once this many slots are free (or nothing is running, or fewer jobs remain):
    // a few wider prefill passes instead of one narrow pass per freed slot.
    int min_admit = 8;
    float default_master_gain_db = NAN;
    float master_ceiling_dbtp = -3.0f;

    auto next_val = [&](int & i) -> const char * { return i + 1 < argc ? argv[++i] : nullptr; };
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = next_val(i);
        else if (a == "--zac" && i + 1 < argc) zac_path = next_val(i);
        else if (a == "--manifest" && i + 1 < argc) manifest_path = next_val(i);
        else if (a == "--out-dir" && i + 1 < argc) out_dir = next_val(i);
        else if (a == "--voice-codes" && i + 1 < argc) default_voice_codes = next_val(i);
        else if (a == "--language" && i + 1 < argc) default_lang = next_val(i);
        else if (a == "--batch" && i + 1 < argc) batch_size = std::max(1, atoi(next_val(i)));
        else if (a == "--zac-threads" && i + 1 < argc) zac_threads = std::max(1, atoi(next_val(i)));
        else if (a == "--max-frames" && i + 1 < argc) max_frames = std::max(64, atoi(next_val(i)));
        else if (a == "--stop-file" && i + 1 < argc) stop_file = next_val(i);
        else if (a == "--min-admit" && i + 1 < argc) min_admit = std::max(1, atoi(next_val(i)));
        else if (a == "--master-gain-db" && i + 1 < argc) default_master_gain_db = (float) atof(next_val(i));
        else if (a == "--master-ceiling-dbtp" && i + 1 < argc) master_ceiling_dbtp = (float) atof(next_val(i));
        else if (a == "--no-textnorm") do_textnorm = false;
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
            j.raw_text = item.at("text").get<std::string>();
            j.base_seed = (uint32_t) item.value("seed", (uint64_t) 42);
            j.language = item.value("language", default_lang);
            j.voice_codes_path = item.value("voice_codes", default_voice_codes);
            if (item.contains("out_path") && item["out_path"].is_string() && !item["out_path"].get<std::string>().empty()) {
                j.out_path = item["out_path"].get<std::string>();
            } else {
                char buf[32];
                snprintf(buf, sizeof(buf), "%06d.wav", j.index);
                j.out_path = (fs::path(out_dir) / buf).string();
            }
            j.trimmed_chars = utf8_trimmed_chars(j.raw_text);
            j.master_gain_db = item.contains("master_gain_db") && item["master_gain_db"].is_number()
                ? item["master_gain_db"].get<float>() : default_master_gain_db;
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
    // Threads that wait on the GPU sleep instead of spinning: on a ~4 vCPU host a spinning wait takes a whole vCPU
    // from the ZAC lanes and the AAC encoders. Must run before ggml creates the CUDA context.
    cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    ggml_backend_dev_t dev = zonos3_backend_device(true);
    if (!dev || !zonos3_backend_is_gpu(dev)) {
        fprintf(stderr, "zonos3-batch: GPU requested but no CUDA device found\n");
        return 1;
    }

    zonos3_model model;
    zac_model zac_main;
    bool ok_model = false, ok_zac = false;
    double load_model_s = 0.0, load_zac_s = 0.0, norm_s = 0.0;

    std::thread th_model([&] {
        const auto t0 = steady_clock::now();
        ok_model = zonos3_model_load(model, model_path.c_str(), true);
        load_model_s = elapsed_s(t0);
    });
    std::thread th_zac([&] {
        const auto t0 = steady_clock::now();
        ok_zac = zac_load(zac_main, zac_path.c_str(), true);
        load_zac_s = elapsed_s(t0);
    });

    // Run text normalization + load voice files on CPU concurrently while GPUs load GGUFs!
    std::map<std::string, std::vector<int32_t>> voices; // reference codes per voice file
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
            if (voices.count(j.voice_codes_path)) continue;
            std::vector<int32_t> codes;
            if (!j.voice_codes_path.empty() &&
                !mp_load_reference_codes(j.voice_codes_path, codes, voice_err, zonos3_generation().reference_max_frames)) {
                break;
            }
            voices.emplace(j.voice_codes_path, std::move(codes));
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
        if (i == 0) first_voice_key = j.voice_codes_path;
        else if (j.voice_codes_path != first_voice_key) uniform_voice = false;

        const std::vector<int32_t> & ref_codes = voices.at(j.voice_codes_path);
        zonos3_prompt_options opt;
        if (!ref_codes.empty()) {
            opt.reference_codes = ref_codes.data();
            opt.reference_frames = (int) (ref_codes.size() / (size_t) ncb);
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
    bfeat.gpu_sampler = true;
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
    if (uniform_voice && jobs[0].prompt.speaker_rows + (int) model.hp.n_cond > 0) {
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

    // 5. Spawn ZAC worker threads (each with its own zac_clone + ONE persistent zac_stream!)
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
            "B=%d slot_cap=%d gpu_sampler=%d zac_lanes=%d jobs=%zu\n",
            boot_s, load_s, load_model_s, load_zac_s, norm_s, init_s, prefix_s, prefix_len,
            B, bc.slot_cap, (int) bc.gpu_sampler, n_zac, jobs.size());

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
                if (!std::isnan(task.master_gain_db)) master_passage(pcm, sr, task.master_gain_db, master_ceiling_dbtp);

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

    std::deque<int> pending((size_t) jobs.size());
    std::iota(pending.begin(), pending.end(), 0);

    // 6. Continuous batching loop
    const auto t_synth0 = steady_clock::now();
    double cpu_user0 = 0.0, cpu_sys0 = 0.0;
    process_cpu_seconds(cpu_user0, cpu_sys0);
    const int n_cpu_threads = std::min(4, std::max(1, (int) std::thread::hardware_concurrency()));
    CpuPool sample_pool(n_cpu_threads);
    const zonos3_sampling base_sp; // registry defaults (temp=0.75, topk=80, top_p=0.69, rep_penalty=2.4)

    std::vector<std::unique_ptr<ActiveSlot>> slots((size_t) B);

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

    // Admit pending jobs into free slots in one batched multi-slot extend; false on a backbone failure.
    auto admit_pending = [&](std::vector<int> & admitted_slots) -> bool {
        admitted_slots.clear();
        std::vector<zonos3_extend_item> extend_items;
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
        return !backbone_failed;
    };
    auto admission_due = [&]() {
        int n_free = 0;
        for (int i = 0; i < B; ++i) n_free += slots[i] ? 0 : 1;
        return !pending.empty() && (n_free == B || n_free >= std::min(min_admit, (int) pending.size()));
    };

    // Evict finished slots, validate duration before ZAC, retry anomalous takes, enqueue ZAC.
    auto evict_done = [&]() {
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
            work.master_gain_db = pj.master_gain_db;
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
    };

    // GPU sampler with one-step-ahead decode. The host launches step t+1 (whose ids the sampler kernel of step t
    // wrote on the device) before it reads step t's tokens, so the GPU never waits for host sampling. A slot's first
    // frame is still sampled on the host from its prefill logits.
    zonos3_gpu_sampler * gs = nullptr;
    {
        if (bc.gpu_sampler && !bc.dec_ladder.empty() && W <= 32 && ncb <= 32 && !base_sp.greedy) {
            zonos3_sampler probe_smp(base_sp, model.hp);
            zgs_params gp;
            gp.n_slots = bc.n_slots; gp.ncb = ncb; gp.W = W;
            gp.vocab = av; gp.codebook_size = probe_smp.codebook_size; gp.pad_id = probe_smp.pad_id;
            gp.stop_id = probe_smp.stop_id; gp.text_pad = (int) model.hp.text_vocab; gp.slot_cap = bc.slot_cap;
            gp.logit_softcap = model.hp.logit_softcap;
            gp.temperature = base_sp.temperature; gp.top_p = base_sp.top_p; gp.min_p = base_sp.min_p;
            gp.rep_penalty = base_sp.rep_penalty; gp.stop_bias = probe_smp.stop_bias; gp.top_k = base_sp.top_k;
            gp.rep_window = base_sp.rep_window; gp.rep_codebooks = base_sp.rep_codebooks;
            gp.min_frames = probe_smp.min_frames;
            void * stream = ggml_backend_cuda_get_stream(model.backend);
            if (stream) gs = zgs_create(stream, gp);
        }
        if (!gs) {
            fprintf(stderr, "zonos3-batch: GPU sampler unavailable for this model/batch shape\n");
            backbone_failed = true;
        }
    }
    if (gs) {
        struct InFlight {
            bool live = false;
            int buf = 0;
            std::vector<std::pair<int, uint64_t>> cols; // (column, slot epoch) sampled by the step
        };
        InFlight fl[2];
        int cur = 0;          // fl[cur] = most recently launched step
        uint64_t next_epoch = 1;
        std::vector<int> admitted;
        std::vector<zonos3_slot *> launch;
        launch.reserve((size_t) B);
        auto budget_of = [&](const ActiveSlot & as) {
            return std::min(max_frames, bc.slot_cap - jobs[as.job_id].prompt.n_rows);
        };

        // Apply one finished step's tokens to its slots.
        auto process = [&](InFlight & f) {
            if (!f.live) return;
            const auto tw0 = steady_clock::now();
            const int32_t * tok = zgs_wait_tokens(gs, f.buf);
            decode_s += elapsed_s(tw0);
            const auto ts0 = steady_clock::now();
            std::vector<int> frame((size_t) ncb);
            for (size_t j = 0; j < f.cols.size(); ++j) {
                const int c = f.cols[j].first;
                if (!slots[c] || slots[c]->epoch != f.cols[j].second || slots[c]->slot.done) continue;
                ActiveSlot & as = *slots[c];
                zonos3_slot & s = as.slot;
                for (int cb = 0; cb < ncb; ++cb) frame[cb] = tok[(size_t) c * ncb + cb];
                const int r = s.prefill + s.step;
                as.smp->accept(frame);
                for (int cb = 0; cb < ncb; ++cb) as.codes.push_back(frame[cb]);
                int max_eoa = -1;
                for (int cb = 0; cb < ncb; ++cb) if (frame[cb] == as.smp->stop_id) max_eoa = cb;
                if (s.eos_frame < 0 && max_eoa >= 0) { s.eos_frame = std::max(0, r - max_eoa); s.countdown = ncb + 1; }
                const bool finished = (s.countdown > 0 && --s.countdown == 0);
                s.step += 1;
                if (finished || s.step >= budget_of(as)) s.done = true;
                as.eos_frame = s.eos_frame;
            }
            f.live = false;
            f.cols.clear();
            sample_s += elapsed_s(ts0);
        };
        auto drain = [&]() {
            process(fl[cur ^ 1]);
            process(fl[cur]);
            evict_done();
        };

        while (!backbone_failed && !zac_failed.load()) {
            if ((total_steps & 7) == 0 && check_stop()) { stopped = true; break; }

            // (a) Admission: drain the pipeline (prefill uploads synchronously on another stream), admit, sample the
            // first frame of each new slot on the host from its prefill logits and hand the slot to the GPU sampler.
            if (admission_due()) {
                if (fl[0].live || fl[1].live) { drain(); if (backbone_failed) break; }
                if (admission_due()) {
                    if (!admit_pending(admitted)) break;
                    const auto ts0 = steady_clock::now();
                    sample_pool.parallel_for((int) admitted.size(), [&](int idx) {
                        ActiveSlot & as = *slots[admitted[idx]];
                        zonos3_slot_sample(model, as.slot, *as.smp, as.logits.data(), as.codes, budget_of(as), {});
                        as.eos_frame = as.slot.eos_frame;
                    });
                    for (int c : admitted) {
                        ActiveSlot & as = *slots[c];
                        as.issued = 1;
                        as.epoch = next_epoch++;
                        as.logits.clear();
                        as.logits.shrink_to_fit();
                        zgs_set_slot(gs, c, as.smp->hist, as.slot.next_ids.data());
                    }
                    zgs_flush_slots(gs);
                    sample_s += elapsed_s(ts0);
                    evict_done();
                    if (backbone_failed) break;
                }
            }

            // (b) fl[nxt] is the step before the most recent one: its tokens are needed before its buffer is reused.
            // Evicting here (before the launch list is built) also keeps slots that just finished out of the launch.
            const int nxt = cur ^ 1;
            if (fl[nxt].live) {
                process(fl[nxt]);
                evict_done();
                if (backbone_failed) break;
            }
            // (c) Launch the next step for every live slot with frames left to issue.
            launch.clear();
            for (int i = 0; i < B; ++i) {
                if (slots[i] && !slots[i]->slot.done && slots[i]->issued < budget_of(*slots[i])) {
                    launch.push_back(&slots[i]->slot);
                }
            }
            if (launch.empty()) {
                if (fl[0].live || fl[1].live) { drain(); if (backbone_failed) break; continue; }
                bool any_live = false;
                for (int i = 0; i < B; ++i) any_live |= (bool) slots[i];
                if (!any_live && pending.empty()) break;
                if (!any_live) continue;  // all slots free: the next pass admits
                fprintf(stderr, "zonos3-batch: gpu sampler pipeline stalled\n");
                backbone_failed = true;
                break;
            }

            InFlight & f = fl[nxt];
            f.buf = nxt;
            f.cols.clear();
            const zgs_host_inputs hi = zgs_inputs(gs, nxt);
            for (zonos3_slot * sp : launch) {
                ActiveSlot & as = *slots[sp->index];
                const int c = sp->index;
                hi.frame[c] = as.issued;
                hi.prefill[c] = as.slot.prefill;
                for (int cb = 0; cb < ncb; ++cb)
                    hi.u[(size_t) c * ncb + cb] = std::generate_canonical<double, std::numeric_limits<double>::digits>(as.smp->rng);
                ++as.issued;
                f.cols.emplace_back(c, as.epoch);
            }
            zgs_graph_io gio;
            const auto tl0 = steady_clock::now();
            const auto * dg = zonos3_batch_step_enqueue(bc, launch, [&](const zonos3_batch_ctx::dec_graph & g, int width) {
                memcpy(hi.pos_rope, bc.h_pos_rope.data(), (size_t) width * sizeof(int32_t));
                memcpy(hi.pos_cache, bc.h_pos_cache.data(), (size_t) width * sizeof(int32_t));
                memcpy(hi.mask, bc.h_mask.data(), (size_t) width * bc.slot_cap * sizeof(uint16_t));
                memcpy(hi.active, bc.h_active.data(), (size_t) width * sizeof(float));
                gio.width = width;
                gio.pos_rope = g.pos_rope ? g.pos_rope->data : nullptr;
                gio.pos_cache = g.pos_cache ? g.pos_cache->data : nullptr;
                gio.mask = g.mask->data;
                gio.active = g.active->data;
                for (int k = 0; k < W; ++k) gio.ids[k] = g.ids[k]->data;
                gio.logits = g.logits->data;
                zgs_enqueue_inputs(gs, nxt, gio);
                return true;
            });
            if (!dg) {
                fprintf(stderr, "zonos3-batch: async decode step failed\n");
                backbone_failed = true;
                break;
            }
            zgs_enqueue_sample(gs, nxt, gio);
            decode_s += elapsed_s(tl0);
            f.live = true;
            cur = nxt;
            ++total_steps;
            total_slot_steps += (int64_t) launch.size();
        }
        zgs_synchronize(gs);
        // a normal exit has processed every step; tokens of a stop or failure exit are dropped
        if (!backbone_failed && !stopped && !zac_failed.load()) drain();
        zgs_free(gs);
        gs = nullptr;
    }

    // 7. Signal ZAC workers to drain remaining items and join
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
    ggml_backend_dev_memory(dev, &vram_free, &vram_total);
    const double vram_used_mib = vram_total >= vram_free ? (double) (vram_total - vram_free) / (1024.0 * 1024.0) : 0.0;
    const double vram_total_mib = (double) vram_total / (1024.0 * 1024.0);
    const int saved_slot_cap = bc.slot_cap;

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
