// Polaris 1057: exactness of the GPU argmax against the host greedy sampler rule (strict '>': the LOWEST index among the maxima wins; NaN never wins).
// Run on the Vulkan device with GGML_VK_POLARIS_GPU_ARGMAX=1 (also runs, and must pass for the cases without NaN-at-0, with the stock shader unless ties cross lanes).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int host_argmax(const float * x, int64_t n) {
    int sel = 0;
    for (int64_t i = 1; i < n; ++i) {
        if (x[i] > x[sel]) sel = (int) i;
    }
    return sel;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();
    ggml_backend_t backend = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) { backend = ggml_backend_dev_init(dev, nullptr); break; }
    }
    if (!backend) { fprintf(stderr, "no GPU backend\n"); return 2; }
    printf("backend=%s GGML_VK_POLARIS_GPU_ARGMAX=%s\n", ggml_backend_name(backend), getenv("GGML_VK_POLARIS_GPU_ARGMAX") ? getenv("GGML_VK_POLARIS_GPU_ARGMAX") : "unset");

    std::mt19937 rng(1234);
    const float NaN = std::nanf(""), INF = INFINITY;
    int fails = 0, total = 0;
    struct Case { int64_t n; int rows; };
    const Case cases[] = { {1,1}, {2,3}, {63,2}, {64,2}, {65,2}, {1000,4}, {4096,3}, {5120,4}, {65536,2}, {151936,4}, {248320,4}, {248321,2} };
    for (const Case & c : cases) {
        for (int pat = 0; pat < 14; ++pat) {
            std::vector<float> x(c.n * c.rows);
            for (int r = 0; r < c.rows; ++r) {
                float * row = x.data() + r * c.n;
                std::uniform_real_distribution<float> u(-10.f, 10.f);
                for (int64_t i = 0; i < c.n; ++i) row[i] = u(rng);
                auto pick = [&]() { return (int64_t)(rng() % c.n); };
                switch (pat) {
                    case 0: break;                                                                                  // random
                    case 1: for (int64_t i = 0; i < c.n; ++i) row[i] = 1.0f; break;                                 // all equal -> 0
                    case 2: { int64_t a = pick(), b = pick(); row[a] = row[b] = 50.f; } break;                      // 2-way tie anywhere
                    case 3: { for (int k = 0; k < 8; ++k) row[pick()] = 50.f; } break;                              // 8-way tie
                    case 4: if (c.n > 64) { row[c.n - 1] = 60.f; row[1] = 60.f; } break;                           // tie crossing lanes: low idx in a high lane
                    case 5: if (c.n > 2048) { row[2049] = 60.f; row[1025] = 60.f; row[3 * 1024 + 7 > c.n - 1 ? c.n - 1 : 3 * 1024 + 7] = 60.f; } break;
                    case 6: for (int64_t i = 0; i < c.n; ++i) row[i] = -INF; break;                                 // all -inf -> 0
                    case 7: { for (int64_t i = 1; i < c.n; ++i) if (rng() % 3 == 0) row[i] = NaN; } break;          // NaN sprinkled (not at 0)
                    case 8: { for (int64_t i = 1; i < c.n; ++i) row[i] = NaN; } break;                              // all NaN but 0
                    case 9: { row[pick()] = INF; row[pick()] = INF; } break;                                        // +inf ties
                    case 10: { int64_t a = pick(); row[a] = 7.f; for (int64_t i = a + 1; i < c.n && i < a + 5; ++i) row[i] = 7.f; } break;
                    case 12: for (int64_t i = 0; i < c.n; ++i) row[i] = (float) i; break;                            // ascending ramp -> n-1
                    case 13: for (int64_t i = 0; i < c.n; ++i) row[i] = (float) (c.n - i); break;                    // descending ramp -> 0
                    case 11: { for (int64_t i = 0; i < c.n; ++i) row[i] = (float)(int)(row[i] / 4.f); } break;      // few distinct values: massive ties
                }
                if (pat >= 7 && pat <= 8) row[0] = u(rng);   // never NaN at index 0
            }
            ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
            ggml_context_ptr ctx(ggml_init(ip));
            ggml_tensor * a = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, c.n, c.rows);
            ggml_tensor * o = ggml_argmax(ctx.get(), a);
            ggml_cgraph * gf = ggml_new_graph(ctx.get());
            ggml_build_forward_expand(gf, o);
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
            ggml_backend_tensor_set(a, x.data(), 0, x.size() * sizeof(float));
            ggml_backend_graph_compute(backend, gf);
            std::vector<int32_t> got(c.rows);
            ggml_backend_tensor_get(o, got.data(), 0, got.size() * sizeof(int32_t));
            for (int r = 0; r < c.rows; ++r) {
                const int want = host_argmax(x.data() + r * c.n, c.n);
                ++total;
                if (got[r] != want) {
                    ++fails;
                    if (fails <= 20) printf("MISMATCH n=%lld rows=%d pat=%d row=%d got=%d want=%d (x[got]=%g x[want]=%g)\n", (long long) c.n, c.rows, pat, r, got[r], want, got[r] >= 0 && got[r] < c.n ? x[r * c.n + got[r]] : -999.f, x[r * c.n + want]);
                }
            }
        }
    }
    printf("argmax_exact: %d/%d rows match the host rule\n", total - fails, total);
    ggml_backend_free(backend);
    return fails ? 1 : 0;
}
