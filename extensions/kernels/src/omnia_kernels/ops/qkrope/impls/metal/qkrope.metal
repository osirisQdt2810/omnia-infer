// qkrope, Metal: each query and key head normalised (MLX's rms_single_row over D: one
// simdgroup, lane l summing values 4l..4l+3) and rotated (MLX's rope_single, non-traditional),
// one decode row. The body of an mx.fast.metal_kernel; include/metal/mlx_exact.h is its header.
// Every step is MLX's own, so the result is bit-identical to the stock two norms and two RoPEs.
//
// One simdgroup per head, SGS heads per threadgroup; the query heads first, then the keys.
// Constants, written before this body by impl.py: T, D (64 or 128), HQ, HK, SGS, EPS,
// LOG2_BASE (log2 of RoPE's base, as MLX passes it), SCALE.

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint head = threadgroup_position_in_grid.x * SGS + sg;
threadgroup T xs_all[SGS * D];
threadgroup T* xs = xs_all + sg * D;
const bool live = head < HQ + HK;
const bool is_q = head < HQ;
const uint row = is_q ? head : head - HQ;
const device T* x = is_q ? q + row * D : k + row * D;
const device T* w = is_q ? qw : kw;
const bool reads = live && lane * 4 < D;
float acc = 0;
if (reads) {
  for (uint i = 0; i < 4; i++) {
    float e = x[lane * 4 + i];
    acc += e * e;
  }
}
acc = simd_sum(acc);
acc = simd_sum(lane == 0 ? acc : 0.0f);
const float inv = metal::precise::rsqrt(acc / D + EPS);
if (reads) {
  for (uint i = 0; i < 4; i++) {
    const uint j = lane * 4 + i;
    xs[j] = w[j] * static_cast<T>(x[j] * inv);
  }
}
simdgroup_barrier(mem_flags::mem_threadgroup);
if (live) {
  device T* out = is_q ? qo + row * D : ko + row * D;
  constexpr uint HALF = D / 2;
  const float L = SCALE * static_cast<float>(offset);
  for (uint p = lane; p < HALF; p += 32) {
    const float d = static_cast<float>(p) / static_cast<float>(HALF);
    const float theta = L * metal::exp2(-d * LOG2_BASE);
    const float c = metal::fast::cos(theta);
    const float s = metal::fast::sin(theta);
    const float x1 = static_cast<float>(xs[p]);
    const float x2 = static_cast<float>(xs[p + HALF]);
    out[p] = static_cast<T>(x1 * c - x2 * s);
    out[p + HALF] = static_cast<T>(x1 * s + x2 * c);
  }
}
