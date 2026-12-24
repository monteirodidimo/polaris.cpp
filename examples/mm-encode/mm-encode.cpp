// polaris 1162: encoder-only bench of the mmproj (no text decode): llama-mm-encode -m text.gguf(vocab only) --mmproj mm.gguf -t N [--gpu] SIZE[xREPS]...
// Prints per encode: ms and n_tokens. Bit-identity check: POLARIS_MM_TIMING=1 prints out_hash per encode.
#include "mtmd.h"
#include "llama.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
int main(int argc, char ** argv) {
    std::string mfn, mmfn; int nt = 4; bool gpu = false; std::vector<std::pair<int,int>> jobs;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) mfn = argv[++i];
        else if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) mmfn = argv[++i];
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) nt = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--gpu")) gpu = true;
        else { int s = atoi(argv[i]); int r = 1; const char * x = strchr(argv[i], 'x'); if (x) r = atoi(x + 1); jobs.push_back({s, r}); }
    }
    if (mfn.empty() || mmfn.empty() || jobs.empty()) { fprintf(stderr, "usage\n"); return 64; }
    llama_backend_init();
    llama_model_params mp = llama_model_default_params(); mp.vocab_only = true;
    llama_model * model = llama_model_load_from_file(mfn.c_str(), mp);
    if (!model) return 1;
    mtmd_context_params cp = mtmd_context_params_default();
    cp.use_gpu = gpu; cp.n_threads = nt; cp.print_timings = false;
    mtmd_context * ctx = mtmd_init_from_file(mmfn.c_str(), model, cp);
    if (!ctx) return 2;
    for (auto & j : jobs) {
        for (int rep = 0; rep < j.second; rep++) {
            const int S = j.first;
            std::vector<unsigned char> rgb((size_t) S * S * 3);
            unsigned s = 12345u + rep;
            for (size_t k = 0; k < rgb.size(); k++) { s = s * 1664525u + 1013904223u; size_t p = k / 3; rgb[k] = (unsigned char) (((p % S) * 255 / S + ((p / S) * 131 / S) + (s >> 24) / 4) & 255); }
            mtmd_bitmap * bm = mtmd_bitmap_init(S, S, rgb.data());
            mtmd_input_chunks * chunks = mtmd_input_chunks_init();
            std::string txt = std::string("x ") + mtmd_default_marker() + " y";
            mtmd_input_text it = { txt.c_str(), txt.size(), false, false };
            const mtmd_bitmap * bms[1] = { bm };
            if (mtmd_tokenize(ctx, chunks, &it, bms, 1) != 0) { fprintf(stderr, "tokenize failed\n"); return 3; }
            for (size_t c = 0; c < mtmd_input_chunks_size(chunks); c++) {
                const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, c);
                if (mtmd_input_chunk_get_type(ch) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
                size_t ntok = mtmd_input_chunk_get_n_tokens(ch);
                auto t0 = std::chrono::steady_clock::now();
                int rc = mtmd_encode_chunk(ctx, ch);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                printf("px=%d rep=%d rc=%d tokens=%zu ms=%.1f (embedding hash: set POLARIS_MM_TIMING=1, see out_hash)\n", S, rep, rc, ntok, ms);
                fflush(stdout);
            }
            mtmd_input_chunks_free(chunks); mtmd_bitmap_free(bm);
        }
    }
    mtmd_free(ctx); llama_model_free(model);
    return 0;
}
