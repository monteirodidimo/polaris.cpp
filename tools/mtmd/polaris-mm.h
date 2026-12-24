// polaris-mm.h: image embedding cache + async prefetch for the mtmd/clip encoder (D-75, patches 1160/1161).
// Opt-in via env (default OFF => behaviour of upstream is untouched):
//   POLARIS_MM_EMBD_CACHE=N   keep the embeddings of the last N distinct images (key = FNV-1a of the f32 pixels of the
//                             batch + ctx); a hit returns the stored floats, i.e. bit-identical to the encode it replaces.
//   POLARIS_MM_PREFETCH=1     (needs the cache) mtmd_prefetch_chunk() encodes the image in a background thread while the
//                             caller keeps decoding text; the real encode then hits (or waits for) the cache entry.
//   POLARIS_MM_TIMING=1       one log line per clip_encode(): ms, hit/miss, n_floats.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <list>
#include <mutex>
#include <thread>
#include <chrono>
#include <unordered_map>
#include <vector>

namespace polaris_mm {

inline int env_int(const char * n, int d) {
    const char * s = std::getenv(n);
    return (s && *s) ? std::atoi(s) : d;
}

enum class acq { HIT, OWNER, SKIP };

struct cache_t {
    std::mutex              mu;
    std::condition_variable cv;
    struct ent {
        bool                       ready = false;
        std::vector<float>         v;
        std::list<uint64_t>::iterator it;
    };
    std::unordered_map<uint64_t, ent> m;
    std::list<uint64_t>               lru; // front = most recent (ready entries only)
    std::atomic<int>                  inflight{0};
    std::atomic<long>                 hits{0}, misses{0};
};

inline cache_t & C() { static cache_t c; return c; }
inline std::mutex & enc_mutex() { static std::mutex m; return m; }

inline uint64_t hash_words(const void * p, size_t n, uint64_t h) {
    const uint8_t * b = (const uint8_t *) p;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w; __builtin_memcpy(&w, b + i, 8);
        h = (h ^ w) * 0x100000001b3ULL; h ^= h >> 29;
    }
    for (; i < n; i++) { h = (h ^ b[i]) * 0x100000001b3ULL; }
    return h;
}

// HIT: out filled. OWNER: caller must publish() or abort(). SKIP: no caching (size mismatch).
inline acq acquire(uint64_t key, std::vector<float> & out) {
    auto & c = C();
    std::unique_lock<std::mutex> lk(c.mu);
    for (;;) {
        auto it = c.m.find(key);
        if (it == c.m.end()) {
            c.m[key] = {};
            c.misses++;
            return acq::OWNER;
        }
        if (it->second.ready) {
            if (it->second.v.size() != out.size()) { return acq::SKIP; }
            out = it->second.v;
            c.lru.erase(it->second.it); c.lru.push_front(key); it->second.it = c.lru.begin();
            c.hits++;
            return acq::HIT;
        }
        c.cv.wait(lk); // another thread is encoding the same image
    }
}

inline void publish(uint64_t key, const std::vector<float> & v, int cap) {
    auto & c = C();
    std::lock_guard<std::mutex> lk(c.mu);
    auto & e = c.m[key];
    e.v = v; e.ready = true;
    c.lru.push_front(key); e.it = c.lru.begin();
    while ((int) c.lru.size() > cap) {
        uint64_t old = c.lru.back(); c.lru.pop_back(); c.m.erase(old);
    }
    c.cv.notify_all();
}

inline void abort_(uint64_t key) {
    auto & c = C();
    std::lock_guard<std::mutex> lk(c.mu);
    auto it = c.m.find(key);
    if (it != c.m.end() && !it->second.ready) { c.m.erase(it); }
    c.cv.notify_all();
}

// called from clip_free(): wait for background prefetches, drop everything (entries are keyed by ctx pointer)
inline void clear_all() {
    auto & c = C();
    while (c.inflight.load() > 0) { std::this_thread::sleep_for(std::chrono::milliseconds(5)); }
    std::lock_guard<std::mutex> lk(c.mu);
    c.m.clear(); c.lru.clear();
}

// ---- polaris 1167 (MM-DETAIL): per-request image token cap ---------------------------------------------------------------
// The server sets a cap (tokens) on the bitmap (mtmd_bitmap_set_max_tokens); mtmd_tokenize publishes it here, in a thread_local,
// for the duration of the preprocess call, and the dyn_size preprocessor (Qwen2/3-VL ...) lowers its pixel budget with it.
// 0 = no cap = upstream behaviour. The clip hparams are never modified (thread safe); the cap never raises the --image-max-tokens budget.
inline int & tl_max_tokens() { static thread_local int v = 0; return v; }
struct max_tokens_scope {
    int prev;
    explicit max_tokens_scope(int n) : prev(tl_max_tokens()) { tl_max_tokens() = n > 0 ? n : 0; }
    ~max_tokens_scope() { tl_max_tokens() = prev; }
};

// ---- polaris 1168 (MM-HOST): multithreaded image preprocessing (bit-exact: the work is split by independent output rows) --------
// POLARIS_MM_PREPROC_THREADS=N (default 1 = off).
inline int preproc_threads() {
    static const int n = env_int("POLARIS_MM_PREPROC_THREADS", 1);
    return n;
}
template <class F>
inline void parallel_rows(int n_rows, int64_t work_per_row, F && fn) {
    int nt = preproc_threads();
    if (nt > 64) { nt = 64; }
    if (nt <= 1 || n_rows < 2 * nt || (int64_t) n_rows * work_per_row < (1 << 20)) {
        fn(0, n_rows);
        return;
    }
    std::vector<std::thread> th;
    th.reserve(nt - 1);
    for (int t = 1; t < nt; t++) {
        const int y0 = (int) ((int64_t) n_rows * t / nt), y1 = (int) ((int64_t) n_rows * (t + 1) / nt);
        th.emplace_back([&fn, y0, y1]() { fn(y0, y1); });
    }
    fn(0, (int) ((int64_t) n_rows / nt));
    for (auto & x : th) { x.join(); }
}

// ---- polaris 1168: power governor hook (D-76/1170) -----------------------------------------------------------------------------
// The server registers a function (mtmd_set_work_hook) that marks "prefill-class work is running". The encoder calls it when it
// starts and every ~5 s while a long encode runs (keepalive), also from the prefetch thread, which starts before the slot is active.
struct hook_t { std::atomic<void (*)(void *)> fn{nullptr}; std::atomic<void *> ud{nullptr}; };
inline hook_t & hook() { static hook_t h; return h; }
inline void hook_call() {
    auto f = hook().fn.load();
    if (f) { f(hook().ud.load()); }
}
struct work_scope {
    std::thread              th;
    std::mutex               mu;
    std::condition_variable  cv;
    bool                     stop = false;
    bool                     on   = false;
    work_scope() {
        if (!hook().fn.load()) { return; }
        on = true;
        hook_call();
        th = std::thread([this]() {
            std::unique_lock<std::mutex> lk(mu);
            while (!stop) {
                if (cv.wait_for(lk, std::chrono::seconds(5), [this]() { return stop; })) { break; }
                hook_call();
            }
        });
    }
    ~work_scope() {
        if (!on) { return; }
        { std::lock_guard<std::mutex> lk(mu); stop = true; }
        cv.notify_all();
        th.join();
    }
};

} // namespace polaris_mm
