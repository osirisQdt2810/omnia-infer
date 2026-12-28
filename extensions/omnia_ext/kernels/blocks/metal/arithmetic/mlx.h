// Used by: qkv4, qkrope, qmvadd4, qmlp4.
//
// MLX's own arithmetic, reproduced step for step for the fused decode ops (qkv4, qkrope, qmvadd4,
// qmlp4), so that a fused kernel's result is bit-identical to the stock ops it replaces (mlx
// 0.29: kernels/quantized.h qmv_fast, kernels/rms_norm.metal rms_single_row,
// kernels/rope.metal rope_single, unary_ops.h Sigmoid). Passed as the `header` of each
// mx.fast.metal_kernel that uses them; MLX's own utils.h (bfloat16_t and its math) is in scope.
//
// The order of every sum matters: a lane of a 32-lane simdgroup takes 16 values of a row per
// 512-value block, as MLX's qmv_fast does, and a row's partial sums meet in one simd_sum. Which
// rows a simdgroup takes, and how many simdgroups a threadgroup has, changes nothing.

// MLX's load_vector<T, float, 16, 4>: the activations' sum in T arithmetic (as MLX adds them), and
// each activation pre-divided by its nibble's place in a 16-bit word.
template <typename T, int VPT, typename XP>
inline float omnia_exact_load(XP x, thread float* xv) {
  float sum = 0;
  for (int i = 0; i < VPT; i += 4) {
    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
    xv[i] = x[i];
    xv[i + 1] = x[i + 1] / 16.0f;
    xv[i + 2] = x[i + 2] / 256.0f;
    xv[i + 3] = x[i + 3] / 4096.0f;
  }
  return sum;
}

// MLX's qdot<float, VPT, 4>: one lane's share of a row, scale * dot + bias * sum(x).
template <int VPT>
inline float omnia_exact_qdot(const device uint8_t* w, const thread float* xv, float scale,
                              float bias, float sum) {
  const device uint16_t* ws = (const device uint16_t*)w;
  float accum = 0;
  for (int i = 0; i < (VPT / 4); i++) {
    accum += (xv[4 * i] * (ws[i] & 0x000f) + xv[4 * i + 1] * (ws[i] & 0x00f0) +
              xv[4 * i + 2] * (ws[i] & 0x0f00) + xv[4 * i + 3] * (ws[i] & 0xf000));
  }
  return scale * accum + sum * bias;
}

// MLX's rms_single_row over K values (K % 128 == 0, K <= 4096: MLX's K / 4 threads, K / 128
// simdgroups), computed by a threadgroup of SG simdgroups in the same order: 1 / rms. `sums` is
// threadgroup memory of 32 floats; every thread of the threadgroup must call it.
template <typename T, uint K, uint SG>
inline float omnia_exact_rms_inv(const device T* x, float eps, uint sg, uint lane,
                                 threadgroup float* sums) {
  constexpr uint MLX_SG = K / 128;
  for (uint v = sg; v < MLX_SG; v += SG) {
    const device T* xi = x + (v * 32 + lane) * 4;
    float acc = 0;
    for (int i = 0; i < 4; i++) {
      float e = xi[i];
      acc += e * e;
    }
    acc = simd_sum(acc);
    if (lane == 0) {
      sums[v] = acc;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc = simd_sum(lane < MLX_SG ? sums[lane] : 0.0f);
  return metal::precise::rsqrt(acc / K + eps);
}

// x normalised by MLX's rms_norm into threadgroup memory: w * T(x * inv), K values, by a
// threadgroup of SG simdgroups (every thread calls it; a barrier ends it).
template <typename T, uint K, uint SG>
inline void omnia_exact_normalise(const device T* x, const device T* w, float inv, uint t,
                                  threadgroup T* xs) {
  for (uint i = t * 4; i < K; i += SG * 32 * 4) {
    for (uint j = 0; j < 4; j++) {
      xs[i + j] = w[i + j] * static_cast<T>(x[i + j] * inv);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// MLX's Sigmoid functor, in T.
template <typename T>
inline T omnia_exact_sigmoid(T x) {
  auto y = 1 / (1 + metal::exp(metal::abs(x)));
  return (x < 0) ? y : 1 - y;
}
