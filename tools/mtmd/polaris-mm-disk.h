// polaris-mm-disk.h: persistent (disk) embedding cache for the mtmd/clip encoder (patch 1168, D-78). Header-only, opt-in:
//   POLARIS_MM_DISK_CACHE=<dir>       enable; one file per image: <dir>/<sha256 key>.pmme
//   POLARIS_MM_DISK_CACHE_MB=2048     size cap of the directory (LRU by mtime: a hit touches the file, a store evicts the oldest)
// The key is SHA-256 of (format version, sha256 of the mmproj file, backend/flash-attn/weights mode, the f32 pixels of the batch,
// the number of output floats): a hit returns the stored floats, bit-identical to the encode it replaces (the file also carries an
// FNV checksum of the payload and is written to a temp name and renamed, so a torn write is never read back).
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>
#include <algorithm>
#include <mutex>
#include <chrono>
#include <fstream>
#include <unistd.h>

namespace polaris_mm {
namespace disk {

// ---- SHA-256 (public-domain style, streaming) ----
struct sha256_t {
    uint32_t h[8];
    uint64_t len = 0;
    uint8_t  buf[64];
    size_t   nb = 0;
    sha256_t() { reset(); }
    void reset() {
        static const uint32_t i0[8] = { 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19 };
        memcpy(h, i0, sizeof(h)); len = 0; nb = 0;
    }
    static uint32_t ror(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t * p) {
        static const uint32_t K[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2 };
        uint32_t w[64];
        for (int i = 0; i < 16; i++) { w[i] = ((uint32_t) p[4*i] << 24) | ((uint32_t) p[4*i+1] << 16) | ((uint32_t) p[4*i+2] << 8) | p[4*i+3]; }
        for (int i = 16; i < 64; i++) {
            const uint32_t s0 = ror(w[i-15], 7) ^ ror(w[i-15], 18) ^ (w[i-15] >> 3);
            const uint32_t s1 = ror(w[i-2], 17) ^ ror(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            const uint32_t S1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    void update(const void * data, size_t n) {
        const uint8_t * p = (const uint8_t *) data;
        len += n;
        if (nb) {
            const size_t k = std::min(n, (size_t) 64 - nb);
            memcpy(buf + nb, p, k); nb += k; p += k; n -= k;
            if (nb == 64) { block(buf); nb = 0; }
        }
        while (n >= 64) { block(p); p += 64; n -= 64; }
        if (n) { memcpy(buf, p, n); nb = n; }
    }
    std::string hex() {
        const uint64_t bits = len * 8;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t z = 0;
        while (nb != 56) { update(&z, 1); }
        uint8_t lb[8];
        for (int i = 0; i < 8; i++) { lb[i] = (uint8_t) (bits >> (56 - 8 * i)); }
        update(lb, 8);
        char out[65];
        for (int i = 0; i < 8; i++) { snprintf(out + 8 * i, 9, "%08x", h[i]); }
        return std::string(out, 64);
    }
};

inline std::string sha256_file(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) { return ""; }
    sha256_t s;
    std::vector<uint8_t> b(1 << 20);
    size_t n;
    while ((n = fread(b.data(), 1, b.size(), f)) > 0) { s.update(b.data(), n); }
    fclose(f);
    return s.hex();
}

inline std::string dir() {
    const char * e = std::getenv("POLARIS_MM_DISK_CACHE");
    return (e && *e) ? std::string(e) : std::string();
}
inline bool enabled() { return !dir().empty(); }

inline uint64_t fnv(const void * p, size_t n) {
    const uint8_t * b = (const uint8_t *) p;
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) { h = (h ^ b[i]) * 0x100000001b3ULL; }
    return h;
}

// sha256 of the mmproj file, computed once per process (and remembered on disk next to the cache, keyed by path+size+mtime)
inline std::string model_sha(const std::string & path) {
    static std::mutex mu;
    static std::string cached_path, cached;
    std::lock_guard<std::mutex> lk(mu);
    if (cached_path == path && !cached.empty()) { return cached; }
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto sz = fs::file_size(path, ec);
    const auto mt = fs::last_write_time(path, ec).time_since_epoch().count();
    const std::string side = dir() + "/.mmproj-" + std::to_string((unsigned long long) sz) + "-" + std::to_string((long long) mt) + ".sha256";
    std::string sha;
    {
        std::ifstream in(side);
        if (in) { in >> sha; }
        if (sha.size() != 64) { sha.clear(); }
    }
    if (sha.empty()) {
        sha = sha256_file(path);
        if (sha.size() == 64) {
            fs::create_directories(dir(), ec);
            const std::string tmp = side + ".tmp" + std::to_string((long) getpid());
            { std::ofstream o(tmp); o << sha << "\n"; }
            fs::rename(tmp, side, ec);
        }
    }
    cached_path = path; cached = sha;
    return sha;
}

constexpr char MAGIC[8] = { 'P', 'L', 'M', 'M', 'E', 'M', 'B', '1' };

struct header_t { // 64 bytes
    char     magic[8];
    uint32_t version;
    uint32_t reserved;
    uint64_t n_floats;
    uint64_t payload_fnv;
    uint8_t  key_prefix[16]; // first 16 bytes of the key (sanity: the file name is the full key)
    uint8_t  pad[16];
};
static_assert(sizeof(header_t) == 64, "pmme header");

inline std::string path_for(const std::string & key_hex) { return dir() + "/" + key_hex + ".pmme"; }

// true: out filled with exactly n_floats floats
inline bool load(const std::string & key_hex, std::vector<float> & out) {
    namespace fs = std::filesystem;
    const std::string p = path_for(key_hex);
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) { return false; }
    header_t hd;
    bool ok = fread(&hd, sizeof(hd), 1, f) == 1 && memcmp(hd.magic, MAGIC, 8) == 0 && hd.version == 1 && hd.n_floats == out.size();
    if (ok) {
        std::vector<float> tmp(out.size());
        ok = fread(tmp.data(), sizeof(float), tmp.size(), f) == tmp.size() && fnv(tmp.data(), tmp.size() * sizeof(float)) == hd.payload_fnv;
        if (ok) {
            char extra;
            ok = fread(&extra, 1, 1, f) == 0; // no trailing bytes
        }
        if (ok) { out.swap(tmp); }
    }
    fclose(f);
    if (ok) {
        std::error_code ec;
        fs::last_write_time(p, fs::file_time_type::clock::now(), ec); // LRU touch
    }
    return ok;
}

inline void evict(uint64_t cap_bytes) {
    namespace fs = std::filesystem;
    std::error_code ec;
    struct ent { fs::path p; uint64_t sz; fs::file_time_type t; };
    std::vector<ent> v;
    uint64_t total = 0;
    for (const auto & de : fs::directory_iterator(dir(), ec)) {
        if (de.path().extension() != ".pmme") { continue; }
        std::error_code e2;
        ent x { de.path(), (uint64_t) de.file_size(e2), de.last_write_time(e2) };
        total += x.sz;
        v.push_back(std::move(x));
    }
    if (total <= cap_bytes) { return; }
    std::sort(v.begin(), v.end(), [](const ent & a, const ent & b) { return a.t < b.t; });
    for (const auto & x : v) {
        if (total <= cap_bytes) { break; }
        std::error_code e3;
        fs::remove(x.p, e3);
        total -= x.sz;
    }
}

inline void store(const std::string & key_hex, const std::vector<float> & v, uint64_t cap_bytes) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir(), ec);
    header_t hd;
    memset(&hd, 0, sizeof(hd));
    memcpy(hd.magic, MAGIC, 8);
    hd.version = 1;
    hd.n_floats = v.size();
    hd.payload_fnv = fnv(v.data(), v.size() * sizeof(float));
    for (int i = 0; i < 16; i++) {
        auto hv = [](char c) { return c <= '9' ? c - '0' : c - 'a' + 10; };
        hd.key_prefix[i] = (uint8_t) ((hv(key_hex[2 * i]) << 4) | hv(key_hex[2 * i + 1]));
    }
    const std::string fin = path_for(key_hex);
    const std::string tmp = fin + ".tmp" + std::to_string((long) getpid());
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) { return; }
    const bool ok = fwrite(&hd, sizeof(hd), 1, f) == 1 && fwrite(v.data(), sizeof(float), v.size(), f) == v.size();
    fclose(f);
    if (!ok) { fs::remove(tmp, ec); return; }
    fs::rename(tmp, fin, ec); // atomic on the same filesystem
    if (ec) { fs::remove(tmp, ec); return; }
    evict(cap_bytes);
}

} // namespace disk
} // namespace polaris_mm
