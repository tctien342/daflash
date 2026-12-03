// CPU-only mtmd text oracle for AUX-05 / M4.
//
// It pins what the text decoder sees around one image: the exact token IDs of the prompt
// chunks, the image grid and its decoder positions, and the first full logits row and the
// greedy continuation, so a Rust forward pass can be compared against the same numbers.
// The encoder output can be replaced by a projected f32le file, which isolates the text
// path from any encoder difference.

#include "ggml.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static void write_f32(const fs::path & path, const std::vector<float> & values) {
    // The qualification builds run on little-endian CPUs.
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
}

static std::vector<float> read_f32(const fs::path & path, size_t expected) {
    if (fs::file_size(path) != expected * sizeof(float)) {
        throw std::runtime_error("projected file size does not match n_tokens * n_embd_inp");
    }
    std::vector<float> values(expected);
    std::ifstream file(path, std::ios::binary);
    if (!file.read(reinterpret_cast<char *>(values.data()), expected * sizeof(float))) {
        throw std::runtime_error("failed to read the projected file");
    }
    return values;
}

static std::string read_text(const fs::path & path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open the prompt file");
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

static void print_ids(const char * key, const llama_token * ids, size_t n) {
    std::printf("%s n=%zu ids=", key, n);
    for (size_t i = 0; i < n; ++i) std::printf(i ? " %d" : "%d", ids[i]);
    std::printf("\n");
}

static void print_piece(const llama_vocab * vocab, llama_token id) {
    char buf[256];
    const int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
    std::string out = n > 0 ? std::string(buf, size_t(n)) : std::string();
    for (char & c : out) {
        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    }
    std::printf("piece=\"%s\"\n", out.c_str());
}

struct decode_batch_guard {
    llama_batch_ext * batch;
    explicit decode_batch_guard(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {}
    ~decode_batch_guard() { llama_batch_ext_free(batch); }
};

int main(int argc, char ** argv) try {
    if (argc < 9) {
        std::cerr <<
            "usage: mtmd-text-reference MODEL MMPROJ PROMPT.txt IMAGE.png MIN_TOKENS MAX_TOKENS THREADS N_UBATCH\n"
            "           [--projected FILE.f32le] [--dump-projected FILE.f32le] [--dump-logits FILE.f32le]\n"
            "           [--greedy N] [--add-special]\n";
        return 2;
    }
    const char * model_path = argv[1];
    const char * mmproj_path = argv[2];
    const int min_tokens = std::stoi(argv[5]);
    const int max_tokens = std::stoi(argv[6]);
    const int threads = std::stoi(argv[7]);
    const int n_ubatch = std::stoi(argv[8]);
    int greedy = 8;
    bool add_special = false;
    fs::path projected_in, projected_out, logits_out;
    for (int i = 9; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto next = [&]() -> const char * {
            if (++i >= argc) throw std::runtime_error("missing value for " + std::string(arg));
            return argv[i];
        };
        if (arg == "--projected") projected_in = next();
        else if (arg == "--dump-projected") projected_out = next();
        else if (arg == "--dump-logits") logits_out = next();
        else if (arg == "--greedy") greedy = std::stoi(next());
        else if (arg == "--add-special") add_special = true;
        else throw std::runtime_error("unknown option " + std::string(arg));
    }
    if (min_tokens <= 0 || max_tokens < min_tokens || threads <= 0 || threads > 32 ||
        n_ubatch < 32 || greedy < 0 || greedy > 64) {
        throw std::runtime_error("invalid token limits, thread count, ubatch or greedy count");
    }
    if (ggml_backend_dev_count() != 1 ||
        ggml_backend_dev_type(ggml_backend_dev_get(0)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        throw std::runtime_error("expected exactly one CPU backend");
    }

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_dev_t devices[] = { cpu_dev, nullptr };
    mparams.devices = devices;
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) throw std::runtime_error("failed to load the text model");
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd_inp = llama_model_n_embd_inp(model);
    std::printf("model n_vocab=%d n_embd_inp=%d n_ctx_train=%d\n", n_vocab, n_embd_inp,
                llama_model_n_ctx_train(model));

    struct mtmd_context_params tparams = mtmd_context_params_default();
    tparams.use_gpu = false;
    tparams.device = cpu_dev;
    tparams.print_timings = false;
    tparams.n_threads = threads;
    tparams.media_marker = mtmd_default_marker();
    tparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    tparams.warmup = false;
    tparams.image_min_tokens = min_tokens;
    tparams.image_max_tokens = max_tokens;
    tparams.batch_max_tokens = n_ubatch;
    mtmd_context * mctx = mtmd_init_from_file(mmproj_path, model, tparams);
    if (!mctx) throw std::runtime_error("failed to load the mmproj");
    const bool mrope = mtmd_decode_use_mrope(mctx);
    std::printf("mtmd marker=\"%s\" mrope=%d input=%s min=%d max=%d\n", mtmd_get_marker(mctx),
                int(mrope), mtmd_support_vision(mctx) ? "vision" : "none", min_tokens, max_tokens);

    auto wrapper = mtmd_helper_bitmap_init_from_file(mctx, argv[4], false, mtmd_helper_init_opt_default());
    if (!wrapper.bitmap) throw std::runtime_error("failed to decode the input image");
    std::printf("image nx=%u ny=%u\n", mtmd_bitmap_get_nx(wrapper.bitmap), mtmd_bitmap_get_ny(wrapper.bitmap));

    const std::string prompt = read_text(argv[3]);
    const std::string marker = mtmd_get_marker(mctx);
    for (size_t at = prompt.find(marker); at != std::string::npos; at = prompt.find(marker, at + marker.size())) {
        std::printf("marker-at %zu\n", at);
    }
    mtmd_input_text text{ prompt.c_str(), prompt.size(), add_special, true };
    const mtmd_bitmap * bitmaps[] = { wrapper.bitmap };
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const int32_t tokenize = mtmd_tokenize(mctx, chunks, &text, bitmaps, 1);
    if (tokenize != 0) throw std::runtime_error("mtmd_tokenize failed with " + std::to_string(tokenize));

    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    std::printf("chunks n=%zu add_special=%d parse_special=1\n", n_chunks, int(add_special));
    int image_tokens = -1;
    llama_pos prompt_pos = 0;
    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        const auto type = mtmd_input_chunk_get_type(chunk);
        prompt_pos += mtmd_input_chunk_get_n_pos(chunk);
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n = 0;
            const llama_token * ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
            std::printf("chunk %zu text tokens=%zu n_pos=%d\n", i, n, mtmd_input_chunk_get_n_pos(chunk));
            const std::string key = "chunk " + std::to_string(i);
            print_ids(key.c_str(), ids, n);
        } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            const mtmd_image_tokens * img = mtmd_input_chunk_get_tokens_image(chunk);
            if (!img) throw std::runtime_error("image chunk without tokens");
            const size_t n = mtmd_image_tokens_get_n_tokens(img);
            image_tokens = int(n);
            int grid[3] = { 0, 0, 0 };
            std::printf("chunk %zu image tokens=%zu n_pos=%d id=%s\n", i, n,
                        mtmd_input_chunk_get_n_pos(chunk),
                        mtmd_image_tokens_get_id(img) ? mtmd_image_tokens_get_id(img) : "");
            for (size_t j = 0; j < n; ++j) {
                const mtmd_decoder_pos pos = mtmd_image_tokens_get_decoder_pos(img, 0, j);
                const int v[3] = { int(pos.t), int(pos.y), int(pos.x) };
                for (int k = 0; k < 3; ++k) grid[k] = std::max(grid[k], v[k] + 1);
                if (j < 4 || j + 4 >= n) {
                    std::printf("pos %zu t=%u y=%u x=%u\n", j, pos.t, pos.y, pos.x);
                }
            }
            std::printf("grid t=%d y=%d x=%d\n", grid[0], grid[1], grid[2]);
        } else {
            throw std::runtime_error("unexpected audio chunk");
        }
    }
    if (image_tokens < 0) throw std::runtime_error("the prompt has no image chunk");
    if (mtmd_input_chunk_get_type(mtmd_input_chunks_get(chunks, n_chunks - 1)) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
        throw std::runtime_error("the prompt must end with text so the last logits row is defined");
    }
    std::printf("prompt n_tokens=%zu n_pos=%d\n", mtmd_helper_get_n_tokens(chunks), prompt_pos);

    const bool non_causal = mtmd_decode_use_non_causal(mctx, nullptr);
    std::printf("image non_causal=%d n_ubatch=%d fits=%d\n", int(non_causal), n_ubatch,
                int(image_tokens <= n_ubatch));
    if (image_tokens > n_ubatch) {
        throw std::runtime_error("n_ubatch must hold one complete image");
    }

    std::vector<float> embd;
    if (!projected_in.empty()) {
        embd = read_f32(projected_in, size_t(image_tokens) * size_t(n_embd_inp));
        std::printf("projected source=file rows=%d n_embd=%d\n", image_tokens, n_embd_inp);
    } else {
        const auto encode_start = std::chrono::steady_clock::now();
        if (mtmd_encode_chunk(mctx, mtmd_input_chunks_get(chunks, 1)) != 0) {
            throw std::runtime_error("mtmd_encode_chunk failed");
        }
        const auto encode_end = std::chrono::steady_clock::now();
        const float * out = mtmd_get_output_embd(mctx);
        if (!out) throw std::runtime_error("mtmd returned no projected rows");
        embd.assign(out, out + size_t(image_tokens) * size_t(n_embd_inp));
        std::printf("projected source=encode rows=%d n_embd=%d encode_ms=%.1f\n", image_tokens, n_embd_inp,
                    std::chrono::duration<double, std::milli>(encode_end - encode_start).count());
    }
    if (!projected_out.empty()) {
        write_f32(projected_out, embd);
        std::printf("projected dump=%s\n", projected_out.c_str());
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = uint32_t(prompt_pos + greedy + 8);
    cparams.n_batch = uint32_t(std::max<int>(n_ubatch, image_tokens));
    cparams.n_ubatch = uint32_t(n_ubatch);
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.no_perf = true;
    cparams.embeddings = false;
    cparams.n_seq_max = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) throw std::runtime_error("failed to create the llama context");
    std::printf("ctx n_ctx=%u n_batch=%u n_ubatch=%u kv=f32 flash_attn=off causal=%d\n",
                cparams.n_ctx, cparams.n_batch, cparams.n_ubatch, int(llama_get_causal_attn(ctx)));

    // Prompt evaluation: every chunk in order, logits only on the last token of the last chunk.
    const mtmd_input_chunk * last_chunk = mtmd_input_chunks_get(chunks, n_chunks - 1);
    size_t last_chunk_tokens = 0;
    mtmd_input_chunk_get_tokens_text(last_chunk, &last_chunk_tokens);
    llama_pos n_past = 0;
    decode_batch_guard prompt_batch(ctx);
    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            if (mtmd_helper_decode_image_chunk(mctx, ctx, chunk, embd.data(), n_past, 0,
                                               int32_t(cparams.n_batch), &n_past, nullptr, nullptr) != 0) {
                throw std::runtime_error("failed to decode the image rows");
            }
            continue;
        }
        size_t n_tokens = 0;
        const llama_token * ids = mtmd_input_chunk_get_tokens_text(chunk, &n_tokens);
        const bool last_chunk = i + 1 == n_chunks;
        for (size_t j = 0; j < n_tokens; ++j) {
            llama_batch_ext_clear(prompt_batch.batch);
            int32_t idx = llama_batch_ext_add_token(prompt_batch.batch, 0, ids[j]);
            if (idx < 0) throw std::runtime_error("failed to add a prompt token to the batch");
            llama_pos pos = n_past++;
            if (!llama_batch_ext_set_pos(prompt_batch.batch, idx, &pos)) {
                throw std::runtime_error("failed to set a prompt position");
            }
            const bool want_logits = last_chunk && j + 1 == last_chunk_tokens;
            if (want_logits && !llama_batch_ext_set_output_logits(prompt_batch.batch, idx, true)) {
                throw std::runtime_error("failed to request the last prompt logits");
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, prompt_batch.batch) != 0) {
                throw std::runtime_error("llama_process failed on a text chunk");
            }
        }
    }
    const float * first = llama_get_logits_ith(ctx, 0);
    if (!first) throw std::runtime_error("no logits after the prompt");
    std::vector<float> logits(first, first + n_vocab);
    if (!logits_out.empty()) {
        write_f32(logits_out, logits);
        std::printf("logits dump=%s n_vocab=%d\n", logits_out.c_str(), n_vocab);
    }
    std::vector<int> order(n_vocab);
    for (int i = 0; i < n_vocab; ++i) order[i] = i;
    std::partial_sort(order.begin(), order.begin() + 8, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    std::printf("logits first n_vocab=%d n_past=%d top=", n_vocab, int(n_past));
    for (int i = 0; i < 8; ++i) std::printf(i ? " %d:%.6f" : "%d:%.6f", order[i], logits[order[i]]);
    std::printf("\n");

    llama_token next = order[0];
    for (int step = 0; step < greedy; ++step) {
        std::printf("greedy %d id=%d ", step, next);
        print_piece(vocab, next);
        decode_batch_guard step_batch(ctx);
        int32_t idx = llama_batch_ext_add_token(step_batch.batch, 0, next);
        if (idx < 0) throw std::runtime_error("failed to add a greedy token to the batch");
        llama_pos pos = n_past++;
        if (!llama_batch_ext_set_pos(step_batch.batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(step_batch.batch, idx, true)) {
            throw std::runtime_error("failed to set the greedy token state");
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, step_batch.batch) != 0) {
            throw std::runtime_error("llama_process failed on a greedy step");
        }
        const float * row = llama_get_logits_ith(ctx, 0);
        if (!row) throw std::runtime_error("no logits after a greedy step");
        int best = 0;
        for (int i = 1; i < n_vocab; ++i) {
            if (row[i] > row[best]) best = i;
        }
        next = llama_token(best);
    }
    std::printf("done n_past=%d\n", int(n_past));

    llama_free(ctx);
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(wrapper.bitmap);
    mtmd_free(mctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception & e) {
    std::cerr << "mtmd-text-reference: " << e.what() << '\n';
    return 1;
}
