// Used by: qmv4, qkv4, qmvadd4, qmlp4.
//
// Shared Metal helpers for the 4-bit affine layout (MLX's): eight 4-bit values per uint32, the
// first in the lowest bits; w = scale * q + bias per group of values along a row. Passed as the
// `header` of each mx.fast.metal_kernel that uses them (an implementation's body cannot
// #include a file itself).

// Loads `VPT` activations, each pre-divided by its nibble's place in a 16-bit word (1, 16, 256,
// 4096), so a masked word needs no shift: (h & 0x00f0) * (x / 16) == q * x. Returns their sum,
// which the bias term needs: sum(scale * q * x + bias * x) = scale * dot + bias * sum(x).
template <typename T, int VPT>
inline float omnia_q4_load_x(const device T* x, thread float* xv) {
  float sum = 0.0f;
  for (int i = 0; i < VPT; i += 4) {
    float a = float(x[i]);
    float b = float(x[i + 1]);
    float c = float(x[i + 2]);
    float d = float(x[i + 3]);
    sum += a + b + c + d;
    xv[i] = a;
    xv[i + 1] = b * (1.0f / 16.0f);
    xv[i + 2] = c * (1.0f / 256.0f);
    xv[i + 3] = d * (1.0f / 4096.0f);
  }
  return sum;
}

// The dot product of `VPT` packed 4-bit values (read as 16-bit words, four values each) with
// activations loaded by omnia_q4_load_x.
template <int VPT>
inline float omnia_q4_dot(const device uint16_t* w, const thread float* xv) {
  float dot = 0.0f;
  for (int i = 0; i < VPT / 4; ++i) {
    uint16_t h = w[i];
    dot += xv[4 * i] * float(h & 0x000f) + xv[4 * i + 1] * float(h & 0x00f0) +
           xv[4 * i + 2] * float(h & 0x0f00) + xv[4 * i + 3] * float(h & 0xf000);
  }
  return dot;
}
