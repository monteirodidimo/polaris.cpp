// polaris.cpp (patches 1044 / 1064): code shared by the int8 PTQ1_0 prefill GEMMs ptq1_0_pf_s8.comp (P1-S, SWAR) and ptq1_0_pf_l8.comp (P1-L, ternary LUT).
// docs/arch/prefill-p1-gemm.md S4, docs/arch/prefill-ternary-lut.md S5.
// Both kernels produce, per (weight row, token pair, 128-k block), the SAME packed int32 `a` = F0 + 65536 * F1 (mod 2^32), where F0 / F1 are the exact integer dot products
// sum_k w_k * y_k (w in {-1,0,+1}, y = int8 activation) of tokens 2p / 2p+1, and flush it through this one function. Hence the two kernels are bit-identical by construction.
const uint PF8_MASK = 0x00FF00FFu;

// c0 / c1: running fp32 sums of the two tokens of the pair; dr: weight scale of the row for this block; s0 / s1: activation scales (token, block).
void pf8_flush(const uint a_u, const float dr, const float s0, const float s1, inout float c0, inout float c1) {
    const int a = int(a_u);
    const int f0 = bitfieldExtract(a, 0, 16);   // sign-extended low field
    const int f1 = (a - f0) >> 16;              // high field (undoes the borrow of a negative f0)
    c0 = fma(float(f0), dr * s0, c0);
    c1 = fma(float(f1), dr * s1, c1);
}
