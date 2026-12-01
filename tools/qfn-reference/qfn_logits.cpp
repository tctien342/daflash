// Independent full-logit reference for the pinned qwen4exp GGUF, on the CPU only.
//
// Deliberately does not link `common` and does not use any sampler: it evaluates explicit token
// IDs one at a time (one llama_process() call per token, so no ubatch churn), then reports the
// complete f32 logit row and the greedy ID with the lowest-index tie-break.
//
// Build: see README.md / CMakeLists.txt (add_subdirectory of the pinned llama.cpp tree, target
// `llama`). Pinned tree: ggml-org/llama.cpp @ 918fe468dbaae80bcdaf975c1b368023f2578ead.
//
// Contract: KER-04 (CPU dispatch/fallback) and DEV-02 (CPU executes the advertised QFN graph).
// `--logits` here means EVERY position; the candidate's `--all-logits` is the matching flag, while
// its `--logits` stays final-position-only. See README.md "Output contract".
//
// Guarantees enforced here, not assumed:
//   * the model device list contains exactly the CPU device (and every enumerated device is CPU);
//   * n_gpu_layers = 0, offload_kqv = off, op_offload = off;
//   * KV cache is F32 for K and V; flash attention disabled;
//   * one token per llama_process() call, positions 0..n-1, single sequence.
//
// --load-only stops after the loader accepts the pack and the metadata is printed: a cheap
// preflight that proves tensor-name/shape/dtype acceptance without reading any weight data.
//
// Exit codes: 0 ok; 2 usage; 3 device/CPU-only violation; 4 model load failure;
//             5 context failure; 6 process failure; 7 output I/O failure; 8 non-finite logits.

#include "llama.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char * kCommit = "918fe468dbaae80bcdaf975c1b368023f2578ead";
static const char * kTool   = "qfn-logits/1";

static void usage(const char * argv0) {
    std::fprintf(stderr,
        "usage: %s --model <first-shard.gguf> --tokens <id>[,<id>...] [options]\n"
        "       %s --selftest\n"
        "\n"
        "  --model PATH       first shard (split.no = 0) of the pinned GGUF pack\n"
        "  --tokens LIST      explicit token IDs, evaluated left to right at positions 0..n-1\n"
        "  --ctx N            context size (default: number of tokens, minimum 8)\n"
        "  --threads N        CPU threads (default: hardware concurrency)\n"
        "  --lazy MODE        off|auto|on  tensor lazy read mode (default: auto)\n"
        "  --logits PATH      write n_vocab f32 little-endian per position, in token order\n"
        "  --receipt PATH     write a JSON receipt (no timestamps, no hostnames)\n"
        "  --load-only        load and print model metadata, then exit without a context\n"
        "  --selftest         print the device list and exit; fails if a non-CPU device exists\n",
        argv0, argv0);
}

static bool read_u32_list(const char * text, std::vector<uint32_t> & out) {
    std::string s(text);
    size_t pos = 0;
    out.clear();
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        const std::string item = s.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (item.empty()) {
            return false;
        }
        char * end = nullptr;
        const unsigned long v = std::strtoul(item.c_str(), &end, 10);
        if (end == item.c_str() || *end != '\0' || v > 0xfffffffful) {
            return false;
        }
        out.push_back((uint32_t) v);
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    return !out.empty();
}

static std::string json_escape(const std::string & in) {
    std::string out;
    for (char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if ((unsigned char) c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned char) c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

static const char * dev_type_name(enum ggml_backend_dev_type t) {
    switch (t) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:  return "CPU";
        case GGML_BACKEND_DEVICE_TYPE_GPU:  return "GPU";
        case GGML_BACKEND_DEVICE_TYPE_IGPU: return "IGPU";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL:return "ACCEL";
        case GGML_BACKEND_DEVICE_TYPE_META: return "META";
    }
    return "UNKNOWN";
}

// Enumerates every registered device and refuses anything that could take work off the CPU.
static int selftest(bool require_cpu_only) {
    size_t non_cpu = 0;
    const size_t n = ggml_backend_dev_count();
    std::printf("device_count=%zu\n", n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(d, &props);
        std::printf("device[%zu]=name=%s,type=%s,memory_total=%zu\n",
                    i, props.name ? props.name : "?", dev_type_name(props.type), props.memory_total);
        if (props.type != GGML_BACKEND_DEVICE_TYPE_CPU) {
            ++non_cpu;
        }
    }
    std::printf("gpu_offload_supported=%s\n", llama_supports_gpu_offload() ? "true" : "false");
    if (require_cpu_only && non_cpu != 0) {
        std::fprintf(stderr, "error: %zu non-CPU device(s) registered; this build is not a CPU reference\n", non_cpu);
        return 3;
    }
    if (require_cpu_only && ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) == nullptr) {
        std::fprintf(stderr, "error: no CPU device registered\n");
        return 3;
    }
    return 0;
}

static void meta(const struct llama_model * model, const char * key, char * buf, size_t size) {
    buf[0] = '\0';
    if (llama_model_meta_val_str(model, key, buf, size) < 0) {
        std::snprintf(buf, size, "<absent>");
    }
}

int main(int argc, char ** argv) {
    const char * model_path = nullptr;
    const char * tokens_arg = nullptr;
    const char * logits_path = nullptr;
    const char * receipt_path = nullptr;
    const char * lazy_arg = "auto";
    uint32_t ctx_arg = 0;
    int32_t threads_arg = 0;
    bool do_selftest = false;
    bool load_only = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: %s requires a value\n", what);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") {
            model_path = next("--model");
        } else if (a == "--tokens") {
            tokens_arg = next("--tokens");
        } else if (a == "--ctx") {
            ctx_arg = (uint32_t) std::strtoul(next("--ctx"), nullptr, 10);
        } else if (a == "--threads") {
            threads_arg = (int32_t) std::strtol(next("--threads"), nullptr, 10);
        } else if (a == "--lazy") {
            lazy_arg = next("--lazy");
        } else if (a == "--logits") {
            logits_path = next("--logits");
        } else if (a == "--receipt") {
            receipt_path = next("--receipt");
        } else if (a == "--selftest") {
            do_selftest = true;
        } else if (a == "--load-only") {
            load_only = true;
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown argument %s\n", a.c_str());
            usage(argv[0]);
            return 2;
        }
    }

    llama_backend_init();

    if (do_selftest) {
        return selftest(true);
    }

    if (model_path == nullptr || (tokens_arg == nullptr && !load_only)) {
        usage(argv[0]);
        return 2;
    }

    std::vector<uint32_t> tokens;
    if (tokens_arg != nullptr && !read_u32_list(tokens_arg, tokens)) {
        std::fprintf(stderr, "error: --tokens must be a comma-separated list of unsigned IDs\n");
        return 2;
    }

    // A registered accelerator, integrated GPU or the meta device would be a second executor.
    const int dev_rc = selftest(true);
    if (dev_rc != 0) {
        return dev_rc;
    }

    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t model_devices[2] = { cpu, nullptr };

    enum llama_lazy_mode lazy = LLAMA_LAZY_MODE_AUTO;
    if (std::strcmp(lazy_arg, "off") == 0) {
        lazy = LLAMA_LAZY_MODE_OFF;
    } else if (std::strcmp(lazy_arg, "on") == 0) {
        lazy = LLAMA_LAZY_MODE_ON;
    } else if (std::strcmp(lazy_arg, "auto") != 0) {
        std::fprintf(stderr, "error: --lazy must be off, auto or on\n");
        return 2;
    }

    struct llama_model_params mparams = llama_model_default_params();
    mparams.devices        = model_devices;
    mparams.n_gpu_layers   = 0;
    mparams.load_mode      = LLAMA_LOAD_MODE_MMAP;
    mparams.lazy_mode      = lazy;
    mparams.check_tensors  = false; // no full 94 GB verification read; identity comes from digests
    mparams.use_extra_bufts = false;
    mparams.load_mtp       = false; // target graph only; MTP is a separate route

    struct llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "error: llama_model_load_from_file failed for %s\n", model_path);
        return 4;
    }

    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    char meta_arch[64], meta_name[256], meta_split[64], meta_ctx[64];
    meta(model, "general.architecture", meta_arch, sizeof(meta_arch));
    meta(model, "general.name",         meta_name, sizeof(meta_name));
    meta(model, "split.count",          meta_split, sizeof(meta_split));
    meta(model, "general.file_type",    meta_ctx,   sizeof(meta_ctx));

    if (load_only) {
        std::printf("tool=%s\n", kTool);
        std::printf("llama_commit=%s\n", kCommit);
        std::printf("model=%s\n", model_path);
        std::printf("model_arch=%s\n", meta_arch);
        std::printf("model_name=%s\n", meta_name);
        std::printf("model_split_count=%s\n", meta_split);
        std::printf("n_vocab=%d\n", n_vocab);
        std::printf("load_only=ok\n");
        llama_model_free(model);
        return 0;
    }

    const int32_t hw = (int32_t) std::thread::hardware_concurrency();
    const uint32_t n_positions = (uint32_t) tokens.size();
    const uint32_t n_ctx = ctx_arg != 0 ? ctx_arg : (n_positions < 8 ? 8 : n_positions);

    struct llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = n_ctx;
    cparams.n_batch         = 1;
    cparams.n_ubatch        = 1;
    cparams.n_seq_max       = 1;
    cparams.n_rs_seq        = 0;
    cparams.n_outputs_max   = 1;
    cparams.n_threads       = threads_arg > 0 ? threads_arg : hw;
    cparams.n_threads_batch = threads_arg > 0 ? threads_arg : hw;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.type_k          = GGML_TYPE_F32;
    cparams.type_v          = GGML_TYPE_F32;
    cparams.offload_kqv     = false;
    cparams.op_offload      = false;
    cparams.embeddings      = false;
    cparams.no_perf         = true;
    cparams.moe_cache_size  = 0;

    struct llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        std::fprintf(stderr, "error: llama_init_from_model failed (n_ctx=%u)\n", n_ctx);
        llama_model_free(model);
        return 5;
    }

    std::printf("tool=%s\n", kTool);
    std::printf("llama_commit=%s\n", kCommit);
    std::printf("model=%s\n", model_path);
    std::printf("model_arch=%s\n", meta_arch);
    std::printf("model_name=%s\n", meta_name);
    std::printf("model_split_count=%s\n", meta_split);
    std::printf("n_vocab=%d\n", n_vocab);
    std::printf("n_ctx=%u\n", n_ctx);
    std::printf("n_batch=1\nn_ubatch=1\nn_seq_max=1\n");
    std::printf("threads=%d\n", cparams.n_threads);
    std::printf("type_k=f32\ntype_v=f32\nflash_attn=disabled\n");
    std::printf("lazy=%s\n", lazy_arg);
    std::printf("n_positions=%u\n", n_positions);

    // Validate IDs before touching any state.
    for (uint32_t t : tokens) {
        if (t >= (uint32_t) n_vocab) {
            std::fprintf(stderr, "error: token %u outside vocabulary of %d\n", t, n_vocab);
            llama_free(ctx);
            llama_model_free(model);
            return 2;
        }
    }

    struct llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (batch == nullptr) {
        std::fprintf(stderr, "error: llama_batch_ext_init failed\n");
        llama_free(ctx);
        llama_model_free(model);
        return 6;
    }

    const bool be_host = [] { const uint16_t one = 1; return *(const uint8_t *) &one == 0; }();
    std::FILE * logits_file = nullptr;
    if (logits_path != nullptr) {
        logits_file = std::fopen(logits_path, "wb");
        if (logits_file == nullptr) {
            std::fprintf(stderr, "error: cannot open %s for writing\n", logits_path);
            llama_batch_ext_free(batch);
            llama_free(ctx);
            llama_model_free(model);
            return 7;
        }
    }

    struct PositionResult {
        uint32_t token;
        int32_t  greedy;
        float    max;
        int32_t  nonfinite;
    };
    std::vector<PositionResult> results;
    results.reserve(n_positions);

    int rc = 0;
    for (uint32_t i = 0; i < n_positions; ++i) {
        llama_batch_ext_clear(batch);
        const int32_t idx = llama_batch_ext_add_token(batch, 0, (llama_token) tokens[i]);
        llama_pos pos = (llama_pos) i;
        if (idx != 0 || !llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, true)) {
            std::fprintf(stderr, "error: batch construction failed at position %u\n", i);
            rc = 6;
            break;
        }
        const int32_t drc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (drc != 0) {
            std::fprintf(stderr, "error: llama_process returned %d at position %u\n", drc, i);
            rc = 6;
            break;
        }
        const float * logits = llama_get_logits_ith(ctx, -1);
        if (logits == nullptr) {
            std::fprintf(stderr, "error: no logits at position %u\n", i);
            rc = 6;
            break;
        }

        PositionResult r { tokens[i], -1, -INFINITY, 0 };
        for (int32_t v = 0; v < n_vocab; ++v) {
            const float x = logits[v];
            if (!std::isfinite(x)) {
                ++r.nonfinite;
            } else if (x > r.max) {
                r.max = x;
                r.greedy = v; // strict '>' keeps the lowest ID on ties
            }
        }
        std::printf("position=%u token=%u greedy=%d max=%.9g nonfinite=%d\n",
                    i, r.token, r.greedy, (double) r.max, r.nonfinite);
        results.push_back(r);

        if (logits_file != nullptr) {
            if (be_host) {
                std::vector<float> swapped((size_t) n_vocab);
                for (int32_t v = 0; v < n_vocab; ++v) {
                    uint32_t bits;
                    std::memcpy(&bits, &logits[v], sizeof(bits));
                    bits = __builtin_bswap32(bits);
                    std::memcpy(&swapped[(size_t) v], &bits, sizeof(bits));
                }
                if (std::fwrite(swapped.data(), sizeof(float), (size_t) n_vocab, logits_file) != (size_t) n_vocab) {
                    std::fprintf(stderr, "error: short write to %s\n", logits_path);
                    rc = 7;
                    break;
                }
            } else if (std::fwrite(logits, sizeof(float), (size_t) n_vocab, logits_file) != (size_t) n_vocab) {
                std::fprintf(stderr, "error: short write to %s\n", logits_path);
                rc = 7;
                break;
            }
        }
    }

    if (logits_file != nullptr) {
        if (std::fclose(logits_file) != 0 && rc == 0) {
            std::fprintf(stderr, "error: fclose failed for %s\n", logits_path);
            rc = 7;
        }
    }

    const long long logits_bytes = (long long) results.size() * (long long) n_vocab * 4;

    if (rc == 0 && receipt_path != nullptr) {
        std::FILE * f = std::fopen(receipt_path, "wb");
        if (f == nullptr) {
            std::fprintf(stderr, "error: cannot open %s for writing\n", receipt_path);
            rc = 7;
        } else {
            std::fprintf(f, "{\n");
            std::fprintf(f, "  \"tool\": \"%s\",\n", kTool);
            std::fprintf(f, "  \"llama_commit\": \"%s\",\n", kCommit);
            std::fprintf(f, "  \"model\": \"%s\",\n", json_escape(model_path).c_str());
            std::fprintf(f, "  \"model_arch\": \"%s\",\n", json_escape(meta_arch).c_str());
            std::fprintf(f, "  \"model_name\": \"%s\",\n", json_escape(meta_name).c_str());
            std::fprintf(f, "  \"model_split_count\": \"%s\",\n", json_escape(meta_split).c_str());
            std::fprintf(f, "  \"n_vocab\": %d,\n", n_vocab);
            std::fprintf(f, "  \"n_ctx\": %u,\n", n_ctx);
            std::fprintf(f, "  \"n_batch\": 1,\n  \"n_ubatch\": 1,\n  \"n_seq_max\": 1,\n");
            std::fprintf(f, "  \"threads\": %d,\n", cparams.n_threads);
            std::fprintf(f, "  \"kv\": {\"type_k\": \"f32\", \"type_v\": \"f32\", \"flash_attn\": \"disabled\"},\n");
            std::fprintf(f, "  \"lazy_mode\": \"%s\",\n", lazy_arg);
            std::fprintf(f, "  \"devices\": [\"CPU\"],\n");
            std::fprintf(f, "  \"cpu_only\": true,\n");
            std::fprintf(f, "  \"tokens\": [");
            for (size_t i = 0; i < tokens.size(); ++i) {
                std::fprintf(f, "%s%u", i ? ", " : "", tokens[i]);
            }
            std::fprintf(f, "],\n");
            std::fprintf(f, "  \"positions\": [");
            for (size_t i = 0; i < results.size(); ++i) {
                const auto & r = results[i];
                std::fprintf(f, "%s\n    {\"i\": %zu, \"greedy\": %d, \"max\": %.9g, \"nonfinite\": %d}",
                             i ? "," : "", i, r.greedy, (double) r.max, r.nonfinite);
            }
            std::fprintf(f, "\n  ],\n");
            if (logits_path != nullptr) {
                std::fprintf(f, "  \"logits_file\": \"%s\",\n", json_escape(logits_path).c_str());
                std::fprintf(f, "  \"logits_bytes\": %lld,\n", logits_bytes);
                std::fprintf(f, "  \"logits_layout\": \"f32le, n_vocab per position, token order\",\n");
            }
            std::fprintf(f, "  \"exit_code\": %d\n", rc);
            std::fprintf(f, "}\n");
            if (std::fclose(f) != 0) {
                std::fprintf(stderr, "error: fclose failed for %s\n", receipt_path);
                rc = 7;
            }
        }
    }

    bool nonfinite_any = false;
    for (const auto & r : results) {
        nonfinite_any = nonfinite_any || r.nonfinite != 0;
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);

    if (rc == 0 && nonfinite_any) {
        std::fprintf(stderr, "error: logits contain non-finite values\n");
        return 8;
    }
    return rc;
}
