// Build-time GGUF pre-packer for ZONOS3-Mini L4 GPU inference.
// Produces bit-identical GPU weights while eliminating cold-start CPU conversion/quantization
// and shrinking container image size by ~250 MB:
//   - zonos3 backbone: pre-quantizes F16 output.weight -> Q8_0 (matching zonos3_model_load)
//   - mossdual_istft zac decoder: pre-converts F32 MAT weights -> F16 (matching zac_load GPU path)
#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static bool ends_with(const std::string & s, const char * suf) {
    const size_t n = strlen(suf);
    return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}

static bool is_zac_mat(const ggml_tensor * t) {
    const std::string name = ggml_get_name(t);
    return (name.rfind("stage.", 0) == 0 || name.rfind("sem_head.", 0) == 0 || name.rfind("head.", 0) == 0) &&
           ends_with(name, ".weight") && ggml_n_dims(t) == 2 &&
           name.find(".dw.") == std::string::npos && name.find("norm") == std::string::npos &&
           name != "head.mixer.weight";
}

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <in.gguf> <out.gguf>\n", argv[0]);
        return 1;
    }
    const char * in_path = argv[1];
    const char * out_path = argv[2];

    ggml_context * ctx_in = nullptr;
    gguf_init_params gp = {/*no_alloc=*/false, /*ctx=*/&ctx_in};
    gguf_context * gin = gguf_init_from_file(in_path, gp);
    if (!gin) {
        fprintf(stderr, "prepack: cannot open '%s'\n", in_path);
        return 1;
    }

    const int64_t arch_id = gguf_find_key(gin, "general.architecture");
    const std::string arch =
        (arch_id >= 0 && gguf_get_kv_type(gin, arch_id) == GGUF_TYPE_STRING) ? gguf_get_val_str(gin, arch_id) : "";
    const bool is_backbone = (arch == "zonos3");
    const bool is_zac = (arch == "mossdual_istft");
    if (!is_backbone && !is_zac) {
        fprintf(stderr, "prepack: unsupported architecture '%s'\n", arch.c_str());
        gguf_free(gin);
        ggml_free(ctx_in);
        return 1;
    }

    const int64_t ft_id = gguf_find_key(gin, "general.file_type");
    const bool quantized_backbone =
        is_backbone && ft_id >= 0 && gguf_get_kv_type(gin, ft_id) == GGUF_TYPE_UINT32 && gguf_get_val_u32(gin, ft_id) > 1;

    auto target_type = [&](const ggml_tensor * t) -> ggml_type {
        const std::string name = ggml_get_name(t);
        if (quantized_backbone && name == "output.weight" && t->type == GGML_TYPE_F16 &&
            t->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) == 0 && ggml_is_contiguous(t)) {
            return GGML_TYPE_Q8_0;
        }
        if (is_zac && (is_zac_mat(t) || ends_with(name, ".table")) && t->type == GGML_TYPE_F32) {
            return GGML_TYPE_F16;
        }
        return t->type;
    };

    const int64_t n_tensors = gguf_get_n_tensors(gin);
    size_t need = (size_t) (n_tensors + 1) * ggml_tensor_overhead() + (2u << 20);
    for (int64_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = ggml_get_tensor(ctx_in, gguf_get_tensor_name(gin, i));
        const ggml_type tt = target_type(t);
        need += ggml_row_size(tt, t->ne[0]) * (ggml_nelements(t) / t->ne[0]);
    }

    ggml_context * ctx_out = ggml_init({need, nullptr, /*no_alloc=*/false});
    if (!ctx_out) {
        fprintf(stderr, "prepack: failed to allocate %zu bytes\n", need);
        gguf_free(gin);
        ggml_free(ctx_in);
        return 1;
    }
    gguf_context * gout = gguf_init_empty();
    gguf_set_kv(gout, gin);

    std::vector<float> f32;
    size_t in_bytes = 0, out_bytes = 0;
    int converted = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        ggml_tensor * t = ggml_get_tensor(ctx_in, gguf_get_tensor_name(gin, i));
        const ggml_type tt = target_type(t);
        ggml_tensor * d = ggml_new_tensor(ctx_out, tt, ggml_n_dims(t), t->ne);
        ggml_set_name(d, ggml_get_name(t));

        if (tt == t->type) {
            memcpy(d->data, t->data, ggml_nbytes(t));
        } else if (t->type == GGML_TYPE_F16 && tt == GGML_TYPE_Q8_0) {
            const int64_t n = ggml_nelements(t);
            f32.resize((size_t) n);
            ggml_fp16_to_fp32_row((const ggml_fp16_t *) t->data, f32.data(), n);
            ggml_quantize_chunk(GGML_TYPE_Q8_0, f32.data(), d->data, 0, ggml_nrows(t), t->ne[0], nullptr);
            ++converted;
        } else if (t->type == GGML_TYPE_F32 && tt == GGML_TYPE_F16) {
            const int64_t n = ggml_nelements(t);
            ggml_fp32_to_fp16_row((const float *) t->data, (ggml_fp16_t *) d->data, n);
            ++converted;
        } else {
            fprintf(stderr, "prepack: unexpected conversion for %s\n", ggml_get_name(t));
            gguf_free(gout);
            ggml_free(ctx_out);
            gguf_free(gin);
            ggml_free(ctx_in);
            return 1;
        }

        gguf_add_tensor(gout, d);
        in_bytes += ggml_nbytes(t);
        out_bytes += ggml_nbytes(d);
    }

    const bool ok = gguf_write_to_file(gout, out_path, false);
    if (!ok) {
        fprintf(stderr, "prepack: failed writing '%s'\n", out_path);
    } else {
        fprintf(stderr, "prepack(%s): %s -> %s (%d/%lld tensors packed, %.1f MB -> %.1f MB)\n",
                arch.c_str(), in_path, out_path, converted, (long long) n_tensors,
                in_bytes / 1e6, out_bytes / 1e6);
    }

    gguf_free(gout);
    ggml_free(ctx_out);
    gguf_free(gin);
    ggml_free(ctx_in);
    return ok ? 0 : 1;
}
