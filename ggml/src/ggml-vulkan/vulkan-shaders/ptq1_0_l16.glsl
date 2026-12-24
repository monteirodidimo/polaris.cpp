// polaris.cpp (patch 1074, docs/arch/mtp-verify-v2.md S10.4): the L16 activation quantisation shared by the prefill prep (ptq1_0_pf_yq.comp, patch 1069) and the V16 GEMV
// (ptq1_0_x4_gemv_lut32.comp -DV16=1). ONE definition of the numerics, so prefill and decode quantise a block bit for bit the same way:
//   Delta = max_u L1_u / (32767 - n_u / 2 - 16), q = int(roundEven(y / Delta)) => sum_u |q| <= 32767 per flush unit (the P1-L exactness argument, 16-bit fields).
//   F2 (-DFLUSHU=2): unit 0 = PTQ1_0 bytes 0..11 (60 elements), unit 1 = bytes 12..25 (68); F1 (-DFLUSHU=1): one unit. byte(k) = k < 80 ? k & 15 : (k < 120 ? 16 + ((k - 80) & 7) : 24 + ((k - 120) & 1)).
//   The L1 sum of a (token, block) is formed by 16 sub-lanes of 8 consecutive elements (k order, per unit), then the 8/4/2/1 tree over the sub-lanes (pf16_l1_lane + the tree in the caller).
//   Non-finite or degenerate blocks get q = 0 and Delta = 0.
#ifndef FLUSHU
#define FLUSHU 2
#endif

uint pf16_unit(const uint k) {
#if FLUSHU == 2
    const uint byt = k < 80u ? (k & 15u) : (k < 120u ? 16u + ((k - 80u) & 7u) : 24u + ((k - 120u) & 1u));
    return byt >= 12u ? 1u : 0u;
#else
    return 0u;
#endif
}

#if FLUSHU == 2
const float PF16_DIV0 = 32721.0, PF16_DIV1 = 32717.0;   // 32767 - n_u/2 - 16, n = 60 / 68
#else
const float PF16_DIV0 = 32687.0, PF16_DIV1 = 32687.0;   // n = 128
#endif

// partial L1 sums of sub-lane `sub` (elements 8 sub .. 8 sub + 7 of the block), per unit, in k order
void pf16_l1_lane(const float v[8], const uint sub, out float l0, out float l1) {
    l0 = 0.0; l1 = 0.0;
    [[unroll]] for (uint i = 0u; i < 8u; ++i) {
        const float a = abs(v[i]);
        if (pf16_unit(sub * 8u + i) == 0u) l0 += a; else l1 += a;
    }
}

// scale from the two unit sums (after the sub-lane tree). ok = false: the block is zeroed (delta = 0, inv = 0)
void pf16_delta(const float L0, const float L1, out float delta, out float inv, out bool ok) {
    const bool fin = L0 <= 3.0e38 && L1 <= 3.0e38;             // false for inf / NaN
    delta = fin ? max(L0 / PF16_DIV0, L1 / PF16_DIV1) : 0.0;
    ok = delta > 1.0e-30 && delta < 1.0e30;
    inv = ok ? 1.0 / delta : 0.0;
    if (!ok) delta = 0.0;
}

int pf16_q(const float v, const bool ok, const float inv) { return ok ? int(roundEven(v * inv)) : 0; }
