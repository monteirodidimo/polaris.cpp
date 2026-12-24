// Polaris F-4 (patch 1036, GGML_VK_POLARIS_GDNRAW=1): the gates of a Gated DeltaNet layer computed inside the GDN shader, from the raw projections.
// The expressions are EXACTLY those of the chain the graph used to run before the GDN node, in the same order, each one rounded to FP32 before the next:
//   ADD(alpha, dt) -> SOFTPLUS (unary.comp op_softplus: threshold 20, log(1 + exp(x))) -> MUL(A)      g    = softplus(alpha + dt) * A   (the shader then applies exp(g))
//   SIGMOID (unary.comp op_sigmoid: 1 / (1 + exp(-x)))                                                beta = sigmoid(beta_raw)
// `precise` forbids the contraction / reassociation of these operations (the separate dispatches could never be contracted across); it lives in functions of its own
// because glslang propagates it to everything that feeds the variable.
float gdn_raw_g(float alpha, float dt, float a) {
    precise float s = alpha + dt;
    precise float sp = (s > 20.0f) ? s : log(1.0f + exp(s));
    precise float g = sp * a;
    return g;
}

float gdn_raw_beta(float b) {
    precise float e = exp(-b);
    precise float r = 1.0f / (1.0f + e);
    return r;
}
