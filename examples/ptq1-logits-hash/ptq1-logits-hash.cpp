// R-N / T-N tool (patch 1070, docs/arch/mtp-verify-v2.md section 3): feeds the SAME prompt in chunks of exactly --ubatch-size tokens (every token asks for its logits) and prints, per ABSOLUTE position, the
// argmax and a 64-bit FNV-1a hash of the bytes of the logits row (+ with HASH_LAYERS=1 the hash of every "l_out-*" row). Run it with -ub 1, 2, 3, 4 (-b equal) and diff the lines: the logits of a token must be
// bit-identical whether it is computed alone (N = 1) or as column k of a batch of N. PASS = identical hash for every position. Only result_output (+ l_out with HASH_LAYERS) is requested from the scheduler.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct hash_data { int pos0 = 0; int n = 0; bool layers = false; std::vector<uint8_t> buf; };

static uint64_t fnv(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) { h = (h ^ p[i]) * 1099511628211ull; }
    return h;
}

static bool cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * d = (hash_data *) user_data;
    const bool is_out = strncmp(t->name, "result_output", 13) == 0;
    const bool is_l   = d->layers && strncmp(t->name, "l_out", 5) == 0;
    if (ask) { return is_out || is_l; }
    if (!(is_out || is_l) || t->type != GGML_TYPE_F32 || t->ne[1] != d->n) { return true; }
    const size_t nb = ggml_nbytes(t), row = nb / (size_t) t->ne[1];
    d->buf.resize(nb);
    ggml_backend_tensor_get(t, d->buf.data(), 0, nb);
    for (int i = 0; i < d->n; ++i) {
        const uint8_t * r = d->buf.data() + (size_t) i * row;
        if (is_out) {
            const float * f = (const float *) r; int best = 0;
            for (int64_t j = 1; j < t->ne[0]; ++j) { if (f[j] > f[best]) { best = (int) j; } }
            printf("T pos=%d argmax=%d hash=%016llx\n", d->pos0 + i, best, (unsigned long long) fnv(r, row));
        } else {
            printf("L pos=%d %s hash=%016llx\n", d->pos0 + i, t->name, (unsigned long long) fnv(r, row));
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    hash_data hd;
    hd.layers = getenv("HASH_LAYERS") != nullptr && getenv("HASH_LAYERS")[0] == '1';
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) { return 1; }
    llama_backend_init();
    params.cb_eval = cb;
    params.cb_eval_user_data = &hd;
    params.warmup = false;
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) { return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    if (tokens.empty()) { return 1; }
    const int chunk = std::max(1, (int) params.n_ubatch);
    // patch 1074d: HASH_FIRST=k = size of the first batch (shifts the alignment); HASH_KVPAD=1 = split a batch at multiples of 256 (what the server clamp does)
    const int first = getenv("HASH_FIRST") ? std::max(0, atoi(getenv("HASH_FIRST"))) : 0;
    const bool kvpad = getenv("HASH_KVPAD") != nullptr && getenv("HASH_KVPAD")[0] == '1';
    printf("H n_tokens=%zu chunk=%d\n", tokens.size(), chunk);
    for (size_t pos = 0; pos < tokens.size();) {
        int n = (int) std::min<size_t>((size_t) (pos == 0 && first > 0 ? std::min(first, chunk) : chunk), tokens.size() - pos);
        if (kvpad) { n = (int) std::min<size_t>((size_t) n, 256 - pos % 256); }
        common_batch batch(ctx);
        for (int i = 0; i < n; ++i) { batch.add(tokens[pos + i], (llama_pos) (pos + i), 0, true); }
        hd.pos0 = (int) pos; hd.n = n;
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            fprintf(stderr, "decode failed at pos %zu\n", pos);
            return 1;
        }
        pos += n;
    }
    fflush(stdout);
    llama_backend_free();
    return 0;
}
