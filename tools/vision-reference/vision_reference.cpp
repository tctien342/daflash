#include "mtmd-image.h"
#include "mtmd-subcontext.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>
#include <string_view>

namespace fs = std::filesystem;

static void write_f32(const fs::path & path, const std::vector<float> & values) {
    // The qualification builds run on little-endian CPUs.
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float));
    file.close();
}

static bool starts(std::string_view text, std::string_view prefix) {
    return text.substr(0, prefix.size()) == prefix;
}

static const ggml_tensor * origin(const ggml_tensor * t) {
    // Follow layout-only nodes for classification, not for reading the checkpoint.
    while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
                 t->op == GGML_OP_CONT || t->op == GGML_OP_VIEW)) {
        t = t->src[0];
    }
    return t;
}

static std::string checkpoint(const ggml_tensor * t) {
    const std::string_view name(t->name);
    // GGML names layout aliases after their source, e.g. "Kcur_rope-0 (permuted)".
    // Only designated contiguous layout boundaries below are scored.
    if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_VIEW ||
        t->op == GGML_OP_TRANSPOSE) {
        return {};
    }
    const auto * a = t->src[0];
    const auto * b = t->src[1];
    const std::string_view an = a ? a->name : "";
    const std::string_view bn = b ? b->name : "";
    const auto * ao = origin(a);
    const auto * bo = origin(b);

    // Named graph boundaries in the pin. ln1 and ffn_inp_normed are norm + weight + bias.
    if (name.find(' ') == std::string_view::npos &&
        (name == "patch_bias" || name == "inp_pos_emb" || starts(name, "ln1-") ||
         starts(name, "Qcur_rope-") || starts(name, "Kcur_rope-") ||
         starts(name, "kqv_out-") || starts(name, "attn_out-") || starts(name, "ffn_inp-") ||
         starts(name, "ffn_inp_normed-") || starts(name, "ffn_up") || starts(name, "ffn_gelu") ||
         starts(name, "ffn_down") || starts(name, "ffn_out-") || starts(name, "layer_out-"))) {
        return std::string(name);
    }
    if (name == "norm_b-27") {
        return "post_ln";
    }
    if (t->op == GGML_OP_UPSCALE) {
        return "pos_interp";
    }
    if (t->op == GGML_OP_NORM) {
        if (starts(an, "ffn_inp-")) {
            return "ln2_raw-" + std::string(an.substr(8));
        }
        if (an == "layer_out-26") {
            return "post_ln_raw";
        }
        if (an == "inp_pos_emb") {
            return "ln1_raw-0";
        }
        if (starts(an, "layer_out-")) {
            return "ln1_raw-" + std::to_string(std::stoi(std::string(an.substr(10))) + 1);
        }
    }
    if (t->op == GGML_OP_MUL && bn == "v.post_ln.weight") {
        return "post_ln_mul";
    }
    int layer = -1;
    char field[32] = {};
    const auto weight = (t->op == GGML_OP_MUL_MAT ? an : bn);
    if (!weight.empty() && std::sscanf(weight.data(), "v.blk.%d.%31[^.]", &layer, field) == 2) {
        const auto suffix = "-" + std::to_string(layer);
        if (t->op == GGML_OP_MUL && (std::string_view(field) == "ln1" || std::string_view(field) == "ln2")) {
            return std::string(field) + "_mul" + suffix;
        }
        if (std::string_view(field) == "attn_qkv") {
            return (t->op == GGML_OP_MUL_MAT ? "qkv_mm" : "qkv_bias") + suffix;
        }
        if (t->op == GGML_OP_MUL_MAT && std::string_view(field) == "attn_out") {
            return "attn_mm" + suffix;
        }
    }
    if (t->op == GGML_OP_MUL_MAT) {
        if (ao && ao->op == GGML_OP_IM2COL) {
            // The conv matmul output's flat order is already [patch_x, patch_y, channels].
            const std::string_view kernel(bo->name);
            if (kernel == "v.patch_embd.weight") return "patch_conv0";
            if (kernel == "v.patch_embd.weight.1") return "patch_conv1";
        }
        if (bo && starts(bo->name, "Qcur_rope-")) {
            return "kq-" + std::string(bo->name + 10);
        }
        if (bo && bo->op == GGML_OP_SOFT_MAX) {
            const std::string_view q(origin(bo->src[0]->src[1])->name);
            return "kqv-" + std::string(q.substr(10));
        }
    }
    if (t->op == GGML_OP_SOFT_MAX) {
        const std::string_view q(origin(a->src[1])->name);
        return "kq_softmax-" + std::string(q.substr(10));
    }
    if (t->op == GGML_OP_ADD) {
        if (bn == "mm.2.bias") {
            return "embeddings";
        }
        if (ao && ao->op == GGML_OP_MUL_MAT && origin(ao->src[0])->op == GGML_OP_IM2COL) {
            return "patch_sum";
        }
    }
    if (t->op == GGML_OP_CONT && t->ne[0] == 1152) {
        if (ao && ao->op == GGML_OP_UPSCALE && a->ne[1] == 2) {
            return "pos_merge";
        }
        if (ao && ao->op == GGML_OP_ADD && a->ne[1] == 2) {
            const auto * mm = origin(ao->src[0]);
            if (mm && mm->op == GGML_OP_MUL_MAT && origin(mm->src[0])->op == GGML_OP_IM2COL) {
                return "patch_merge";
            }
        }
    }
    return {};
}

struct trace_writer {
    fs::path path;
    std::set<std::string> seen;
    std::ofstream shapes;
    int patches_x = 0;
    int patches_y = 0;

    static bool eval(ggml_tensor * t, bool ask, void * userdata) {
        const std::string label = checkpoint(t);
        if (ask || label.empty()) {
            return !label.empty();
        }
        auto & self = *static_cast<trace_writer *>(userdata);
        if (!self.seen.insert(label).second || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            throw std::runtime_error("unexpected reference checkpoint: " + label);
        }
        std::vector<float> values(ggml_nelements(t));
        ggml_backend_tensor_get(t, values.data(), 0, values.size() * sizeof(float));
        write_f32(self.path / (label + ".f32le"), values);
        self.shapes << label << ' ' << ggml_op_name(t->op);
        if (starts(label, "patch_conv")) {
            if (t->ne[0] != self.patches_x * self.patches_y || t->ne[1] != 1152 ||
                t->ne[2] != 1 || t->ne[3] != 1) {
                throw std::runtime_error("unexpected patch convolution shape");
            }
            self.shapes << ' ' << self.patches_x << ' ' << self.patches_y << " 1152 1";
        } else {
            for (const auto dim : t->ne) self.shapes << ' ' << dim;
        }
        self.shapes << '\n';
        return true;
    }
};

int main(int argc, char ** argv) try {
    const uint32_t little = 1;
    if (*reinterpret_cast<const uint8_t *>(&little) != 1 || sizeof(float) != 4) {
        throw std::runtime_error("the reference dump requires little-endian f32");
    }
    if (argc != 9 && argc != 10) {
        std::cerr << "usage: vision-reference MMPROJ RGB8 WIDTH HEIGHT MIN_TOKENS MAX_TOKENS THREADS OUT.f32le [NEW_TRACE_DIR]\n";
        return 2;
    }
    const int width = std::stoi(argv[3]);
    const int height = std::stoi(argv[4]);
    const int min_tokens = std::stoi(argv[5]);
    const int max_tokens = std::stoi(argv[6]);
    const int threads = std::stoi(argv[7]);
    if (width <= 0 || height <= 0 || width > 8192 || height > 8192 ||
        min_tokens <= 0 || max_tokens < min_tokens || max_tokens > 16384 || threads <= 0 || threads > 32) {
        throw std::runtime_error("invalid fixture dimensions, token limits, or thread count");
    }
    const auto count = size_t(width) * height * 3;
    std::vector<uint8_t> pixels(count);
    std::ifstream raw(argv[2], std::ios::binary);
    if (fs::file_size(argv[2]) != count || !raw.read(reinterpret_cast<char *>(pixels.data()), count)) {
        throw std::runtime_error("RGB8 size does not match fixture dimensions");
    }
    trace_writer trace;
    if (argc == 10) {
        trace.path = argv[9];
        if (!fs::create_directory(trace.path)) {
            throw std::runtime_error("trace directory must not exist");
        }
        trace.shapes.exceptions(std::ios::badbit | std::ios::failbit);
        trace.shapes.open(trace.path / "shapes.txt");
    }
    if (ggml_backend_dev_count() != 1 || ggml_backend_dev_type(ggml_backend_dev_get(0)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        throw std::runtime_error("expected exactly one CPU backend");
    }
    mtmd_backends backends(nullptr, threads, 8192, trace.path.empty() ? nullptr : trace_writer::eval, &trace);
    mtmd_model_params params;
    params.image_min_tokens = min_tokens;
    params.image_max_tokens = max_tokens;
    const auto load_start = std::chrono::steady_clock::now();
    const auto models = mtmd_model_load(argv[1], params, backends.bufts.front());
    const auto load_end = std::chrono::steady_clock::now();
    if (!models.v || models.v->proj_type != PROJECTOR_TYPE_QWEN3VL || models.v->hparams.n_layer != 27 ||
        models.v->hparams.n_embd != 1152 || models.v->hparams.projection_dim != 2560 ||
        models.v->pre_ln_w || !models.v->post_ln_w) {
        throw std::runtime_error("expected the stock QFN projector");
    }
    for (const auto & layer : models.v->layers) {
        if (layer.has_deepstack()) throw std::runtime_error("DeepStack is out of scope");
    }
    mtmd_image_u8 input;
    input.set_size({width, height}, false);
    input.cpy_buf(pixels);
    if (const char * timing = std::getenv("DAFLASH_VISION_TIMING")) {
        if (!trace.path.empty()) throw std::runtime_error("timing and reference tracing are exclusive");
        mtmd_subcontext sub(*models.v, backends, {MTMD_FLASH_ATTN_TYPE_DISABLED, false});
        const auto ms = [](const auto start, const auto end) {
            return std::chrono::duration<double, std::milli>(end - start).count();
        };
        std::cout << "vision-load-ms " << ms(load_start, load_end) << std::endl;
        const bool interactive = std::string_view(timing) == "interactive";
        std::string line;
        for (int i = 0; interactive ? bool(std::getline(std::cin, line)) : i < 6; ++i) {
            if (interactive && line != "encode") throw std::runtime_error("expected encode command");
            const auto start = std::chrono::steady_clock::now();
            const auto image = mtmd_image_preprocessor_qwen3vl(models.v.get()).preprocess(input);
            if (image.entries.size() != 1) throw std::runtime_error("expected one preprocessed image");
            const int tokens = models.v->n_output_tokens(&image.entries.front());
            if (tokens < min_tokens || tokens > max_tokens) throw std::runtime_error("preprocessed image exceeds limits");
            std::vector<float> out(size_t(tokens) * 2560);
            if (!sub.encode_image(threads, &image.entries.front(), out)) throw std::runtime_error("CPU encode failed");
            const auto end = std::chrono::steady_clock::now();
            if (interactive || i > 0) std::cout << "vision-ms " << tokens << ' ' << ms(start, end) << std::endl;
        }
        return 0;
    }
    const auto image = mtmd_image_preprocessor_qwen3vl(models.v.get()).preprocess(input);
    if (image.entries.size() != 1) {
        throw std::runtime_error("expected one preprocessed image");
    }
    const auto & entry = image.entries.front();
    if (!trace.path.empty()) {
        trace.patches_x = entry.nx() / models.v->hparams.patch_size;
        trace.patches_y = entry.ny() / models.v->hparams.patch_size;
        const auto & rgb = entry.get_ro_buf();
        const auto area = size_t(entry.nx()) * entry.ny();
        std::vector<float> chw(3 * area);
        for (size_t i = 0; i < area; ++i) {
            for (size_t c = 0; c < 3; ++c) chw[c * area + i] = rgb[i * 3 + c];
        }
        write_f32(trace.path / "inp_raw.f32le", chw);
        trace.shapes << "inp_raw PREPROCESS " << entry.nx() << ' ' << entry.ny() << " 3 1\n";
    }
    const int tokens = models.v->n_output_tokens(&entry);
    if (tokens < min_tokens || tokens > max_tokens) {
        throw std::runtime_error("preprocessed image exceeds token limits");
    }
    mtmd_subcontext sub(*models.v, backends, {MTMD_FLASH_ATTN_TYPE_DISABLED, false});
    std::vector<float> out(size_t(tokens) * 2560);
    if (!sub.encode_image(threads, &entry, out) || out.size() != size_t(tokens) * 2560) {
        throw std::runtime_error("mtmd CPU encoder failed or returned an unexpected shape");
    }
    write_f32(argv[8], out);
    std::cout << "resized=" << entry.nx() << 'x' << entry.ny() << " tokens=" << tokens
              << " width=2560 graph_checkpoints=" << trace.seen.size() << '\n';
    return 0;
} catch (const std::exception & e) {
    std::cerr << "vision-reference: " << e.what() << '\n';
    return 1;
}
