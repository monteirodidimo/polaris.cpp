// F1 parity tool: feeds a prompt in chunks of 1..8 tokens (so every ne11 of the Polaris mat-vec path is hit) and prints a 64-bit FNV-1a hash of the
// bytes of every per-layer output ("l_out-*") and of the final logits, per chunk. Run it with the multi-matrix GEMV on and off and diff the output:
// any bit that differs anywhere in a layer propagates to l_out. Only those tensors are requested from the scheduler, so the fusions inside a layer stay active.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct hash_data { int chunk = 0; int n = 0; std::vector<uint8_t> buf; };

static bool cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * d = (hash_data *) user_data;
    const bool want = strncmp(t->name, "l_out", 5) == 0 || strncmp(t->name, "result_output", 13) == 0 || strncmp(t->name, "result_norm", 11) == 0;
    if (ask) {
        return want;
    }
    if (!want || t->type != GGML_TYPE_F32) {
        return true;
    }
    const size_t nb = ggml_nbytes(t);
    d->buf.resize(nb);
    ggml_backend_tensor_get(t, d->buf.data(), 0, nb);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < nb; ++i) {
        h = (h ^ d->buf[i]) * 1099511628211ull;
    }
    printf("chunk=%d n=%d %s bytes=%zu hash=%016llx\n", d->chunk, d->n, t->name, nb, (unsigned long long) h);
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    hash_data hd;
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }
    llama_backend_init();
    params.cb_eval = cb;
    params.cb_eval_user_data = &hd;
    params.warmup = false;
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) {
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) {
        return 1;
    }
    static const int sizes[] = { 1, 2, 3, 4, 5, 6, 7, 8, 1, 1, 8, 3, 1, 2, 4, 6 };
    size_t pos = 0;
    for (hd.chunk = 0; pos < tokens.size(); ++hd.chunk) {
        const size_t n = std::min<size_t>(sizes[hd.chunk % (sizeof(sizes) / sizeof(sizes[0]))], tokens.size() - pos);
        std::vector<llama_token> sub(tokens.begin() + pos, tokens.begin() + pos + n);
        hd.n = (int) n;
        common_batch batch = common_batch_get_one(ctx, sub);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            fprintf(stderr, "decode failed at chunk %d\n", hd.chunk);
            return 1;
        }
        pos += n;
    }
    llama_backend_free();
    return 0;
}
