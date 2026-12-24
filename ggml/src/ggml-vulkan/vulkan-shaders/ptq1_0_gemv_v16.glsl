// polaris.cpp (patch 1074, docs/arch/mtp-verify-v2.md S10.4, "V16"): GEMV PTQ1_0 for ne11 = 1..4 with INTEGER tables and L16 activations (the numerics of the 1069 prefill GEMM).
// Included by ptq1_0_x4_gemv_lut32.comp when -DV16=1 (NUM_COLS = 1..4, -DFLUSHU=2|1, -DV16_R=2|4). The prologue / epilogue (split-K partials, POLARIS_TAIL, POLARIS_MM) are those of the file.
//
// Per 128-weight block and column the activation is quantised IN the kernel (ptq1_0_l16.glsl: the same function as the prefill prep) to int16 q with sum_u |q| <= 32767 per flush unit; two columns
// (a "pair") share one table entry T = q0 + 65536 q1 (mod 2^32). The tables of the block (26 positions x NPAIR x 36 entries: 27 hi + 9 lo; qh: 9 + 9) are shared by the whole workgroup, built from
// the quantised block, double buffered. Per (row, byte) the row index is computed once and serves all columns: 4 reads + 4 adds per pair and 2-byte step; the integer sum of a flush unit is
// exact (all |partial sum| <= 32767 per field), then pf8_flush: accf = fma(float(F), d * Delta, accf), unit 0 then unit 1, block by block. Hence the result of a column does NOT depend on N or on the
// other column (R-N) provided the split-K plan is the same.
//
// Software pipeline, ONE workgroup barrier per block (relative block j of the slice; buffers have parity j & 1):
//   iteration t:  C(t) consume tables(t) | B(t+1) build tables from q(t+1) | Q2(t+2) L1 tree, Delta, q | Q1(t+3) partial L1 sums | barrier
// Q1/Q2 run on ONE wave (rotating, block & 3): lane = 16 column + sub-lane (64 lanes = 4 columns). Every lane of a column group reads the 16 partial sums of the group and redoes the 8/4/2/1 tree itself
// (no broadcast): the same adds in the same order as the lane 0 of the prep. No subgroup built-in except subgroupBroadcastFirst (wave id): runs on subgroupSize 8 (lavapipe).
#include "ptq1_0_l16.glsl"
#include "ptq1_0_pf_s8.glsl"

#ifndef V16_R
#define V16_R 2
#endif
#if V16_R != 2 && V16_R != 4
#error "V16_R must be 2 or 4"
#endif
#define V16_NPAIR ((NUM_COLS + 1) / 2)
const uint V16_RGW  = GRGW;                     // row groups (of 4 rows) per workgroup: 128 (2 rows per lane, 2 lanes per group) or 256 (4 rows per lane)
const uint V16_TE   = 36u;
const uint V16_NPOS = 26u;
const uint V16_TBUF = V16_NPOS * V16_TE;

#if V16_NPAIR == 1
shared uint  v16_tl[2u * V16_TBUF];
#else
shared uvec2 v16_tl[2u * V16_TBUF];
#endif
shared uint  v16_sq[2u * NUM_COLS * 64u];       // [buf][col][64]: two int16 q per word (element 2i in the low half)
shared float v16_dl[4u * 4u];                   // [block & 3][col]: Delta (a ring of 4: written two iterations ahead of its use, read while the next one is written)
shared vec4  v16_pl[2u * NUM_COLS * 8u];        // [buf][col][unit][4]: partial L1 sums of the 16 sub-lanes (sub s in vec4 s / 4, component s % 4)

#define V16_UNITS (FLUSHU == 2 ? 2u : 1u)

// ---- Q1: partial L1 sums of the block `blk` (absolute) into pl[par] ----------------------------------------------------------------------------------------------
void v16_q1(const uint par, const uint blk, const uint ystr) {
    const uint t = gl_LocalInvocationID.x & 63u, cq = t >> 4u, sub = t & 15u;
    if (cq < NUM_COLS) {
        const uint b4 = (cq * ystr + blk * 128u + sub * 8u) >> 2u;
        const vec4 a = y4[b4], b = y4[b4 + 1u];
        float v[8] = float[8](a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
        float l0, l1;
        pf16_l1_lane(v, sub, l0, l1);
        const uint base = (par * NUM_COLS + cq) * 8u;
        v16_pl[base + (sub >> 2u)][sub & 3u] = l0;
        v16_pl[base + 4u + (sub >> 2u)][sub & 3u] = l1;
    }
}

// the 8/4/2/1 tree of the prep over the 16 partial sums of one unit (vec4 index base .. base + 3)
float v16_tree(const uint base) {
    const vec4 a0 = v16_pl[base], a1 = v16_pl[base + 1u], a2 = v16_pl[base + 2u], a3 = v16_pl[base + 3u];
    const vec4 r0 = a0 + a2, r1 = a1 + a3;      // st = 8: P[s] + P[s + 8], s = 0..7
    const vec4 s0 = r0 + r1;                    // st = 4
    const vec2 u0 = s0.xy + s0.zw;              // st = 2
    return u0.x + u0.y;                         // st = 1
}

// ---- Q2: Delta and q of block `blk` from pl[par] into sq[par], dl[par] ---------------------------------------------------------------------------------------------
void v16_q2(const uint par, const uint slot, const uint blk, const uint ystr) {
    const uint t = gl_LocalInvocationID.x & 63u, cq = t >> 4u, sub = t & 15u;
    if (cq < NUM_COLS) {
        const uint base = (par * NUM_COLS + cq) * 8u;
        const float L0 = v16_tree(base);
        const float L1 = V16_UNITS == 2u ? v16_tree(base + 4u) : 0.0;
        float delta, inv; bool ok;
        pf16_delta(L0, L1, delta, inv, ok);
        const uint b4 = (cq * ystr + blk * 128u + sub * 8u) >> 2u;
        const vec4 a = y4[b4], b = y4[b4 + 1u];
        const float v[8] = float[8](a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w);
        const uint sb = (par * NUM_COLS + cq) * 64u + sub * 4u;
        [[unroll]] for (uint j = 0u; j < 4u; ++j) {
            const int q0 = pf16_q(v[2u * j], ok, inv), q1 = pf16_q(v[2u * j + 1u], ok, inv);
            v16_sq[sb + j] = (uint(q0) & 0xFFFFu) | (uint(q1) << 16u);
        }
        if (sub == 0u) v16_dl[slot * 4u + cq] = delta;
    }
}

// ---- B: tables of the block from sq[sqp] into tl[tlp] --------------------------------------------------------------------------------------------------------------
int v16_qget(const uint par, const uint c, const uint k) {
    return bitfieldExtract(int(v16_sq[(par * NUM_COLS + c) * 64u + (k >> 1u)]), int(k & 1u) * 16, 16);
}
uint v16_ypair(const uint par, const uint g, const uint k) {   // q(2g) + 65536 q(2g + 1) (mod 2^32); a missing column is 0
    uint r = uint(v16_qget(par, 2u * g, k));
    if (2u * g + 1u < NUM_COLS) r += uint(v16_qget(par, 2u * g + 1u, k)) << 16u;
    return r;
}
// task = (position p, pair g, part): qs bytes: parts 0..2 = the t0 = 0..2 slices of T27, part 3 = T9; qh bytes (p = 24, 25): part 0 = hi table, part 1 = lo table (at +27), parts 2, 3 idle.
// k of trit i: qs byte p < 16: 16 i + p; p >= 16: 80 + 8 i + (p - 16); qh byte h: 120 + 2 i + h. (The build of ptq1_0_pf_l8.comp, with the q taken from the LDS.)
void v16_build(const uint sqp, const uint tlp) {
    const uint tid = gl_LocalInvocationID.x;
    if (tid < V16_NPOS * V16_NPAIR * 4u) {
        const uint part = tid & 3u, pg = tid >> 2u;
        const uint p = V16_NPAIR == 1u ? pg : (pg >> 1u), g = V16_NPAIR == 1u ? 0u : (pg & 1u);
        const bool isqh = p >= 24u;
        uint kb, ks, i1, dst;
        bool act = true;
        if (isqh) { kb = 120u + (p - 24u); ks = 2u; i1 = 2u * part; dst = part == 0u ? 0u : 27u; act = part < 2u; }
        else {
            kb = p < 16u ? p : 80u + (p - 16u); ks = p < 16u ? 16u : 8u;
            i1 = part < 3u ? 1u : 3u; dst = part < 3u ? part * 9u : 27u;
        }
        if (act) {
            const uint Y1 = v16_ypair(sqp, g, kb + i1 * ks), Y2 = v16_ypair(sqp, g, kb + (i1 + 1u) * ks);
            uint A = 0u;
            if (!isqh && part < 3u) { const uint Y0 = v16_ypair(sqp, g, kb); A = part * Y0 - Y0; }   // (t0 - 1) * Y0
            uint v = A - Y1 - Y2;                                                                       // t1 = t2 = 0
            const uint base = tlp * V16_TBUF + p * V16_TE + dst;
            [[unroll]] for (uint t1 = 0u; t1 < 3u; ++t1) {
                uint w = v;
                [[unroll]] for (uint t2 = 0u; t2 < 3u; ++t2) {
#if V16_NPAIR == 1
                    v16_tl[base + t1 * 3u + t2] = w;
#else
                    v16_tl[base + t1 * 3u + t2][g] = w;
#endif
                    w += Y2;
                }
                v += Y1;
            }
        }
    }
}

// ---- C: consume ----------------------------------------------------------------------------------------------------------------------------------------------------------
// two positions (pa, pb) = bytes sh/8 and sh/8 + 2 of the weight word of each row; K1 = 27 (qs) or 9 (qh); tb = base entry of the buffer
void v16_step(const uvec4 cw, const uint sh, const uint pa, const uint pb, const uint K1, const uint tb, inout uint ac[V16_NPAIR][V16_R]) {
    const uint a = tb + pa * V16_TE, b = tb + pb * V16_TE;
    [[unroll]] for (uint r = 0u; r < V16_R; ++r) {
        const uint x   = (cw[r] >> sh) & PF8_MASK;
        const uint m   = x * K1;                                 // v_mul_u32_u24: 2 bytes in 16-bit fields (255 * 27 < 2^13)
        const uint iHa = bitfieldExtract(m, 8, 8), iHb = m >> 24;
        const uint lm  = (m & PF8_MASK) * 9u;
        const uint iLa = bitfieldExtract(lm, 8, 8), iLb = lm >> 24;
#if V16_NPAIR == 1
        ac[0][r] += v16_tl[a + iHa] + v16_tl[a + 27u + iLa] + v16_tl[b + iHb] + v16_tl[b + 27u + iLb];
#else
        const uvec2 t = v16_tl[a + iHa] + v16_tl[a + 27u + iLa] + v16_tl[b + iHb] + v16_tl[b + 27u + iLb];
        ac[0][r] += t.x; ac[1][r] += t.y;
#endif
    }
}

void v16_flush(const uint slot, const float dr[V16_R], inout uint ac[V16_NPAIR][V16_R], inout float af[NUM_COLS][V16_R]) {
    [[unroll]] for (uint g = 0u; g < V16_NPAIR; ++g) {
        const float s0 = v16_dl[slot * 4u + 2u * g];
        const float s1 = (2u * g + 1u < NUM_COLS) ? v16_dl[slot * 4u + 2u * g + 1u] : 0.0;
        [[unroll]] for (uint r = 0u; r < V16_R; ++r) {
            float c1 = 0.0;
            if (2u * g + 1u < NUM_COLS) c1 = af[2u * g + 1u][r];
            pf8_flush(ac[g][r], dr[r], s0, s1, af[2u * g][r], c1);
            if (2u * g + 1u < NUM_COLS) af[2u * g + 1u][r] = c1;
            ac[g][r] = 0u;
        }
    }
}

// exchange of the partials at the end (V16_R = 2): the tables are idle by then; f = float index (c * 128 + row group) * 4 + 2 h + r
#if V16_NPAIR == 1
void  v16_x_put(const uint f, const float x) { v16_tl[f] = floatBitsToUint(x); }
float v16_x_get(const uint f)                { return uintBitsToFloat(v16_tl[f]); }
#else
void  v16_x_put(const uint f, const float x) { v16_tl[f >> 1u][f & 1u] = floatBitsToUint(x); }
float v16_x_get(const uint f)                { return uintBitsToFloat(v16_tl[f >> 1u][f & 1u]); }
#endif
