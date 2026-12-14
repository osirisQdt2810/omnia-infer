// qmlp4's first launch, Metal, MLX's order: act[n] = silu(gate(x)[n]) * up(x)[n],
// x = rms_norm(h), one decode row. The body of an mx.fast.metal_kernel; include/metal/mlx_exact.h is its header. Every step
// is MLX's own (the norm, both rows in qmv_fast order, each rounded to T, then SiLU and the
// product in T), so act is bit-identical to the stock norm, gate, up, silu and multiply.
//
// Each threadgroup normalises h into threadgroup memory itself (h is 5 KB: cheaper than another
// launch), then computes SG * ROWS rows of both gate and up, ROWS per simdgroup, from one read
// of the activations.
// Constants, written before this body by impl.py: T, K, GS, ROWS, SG, EPS.

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr uint VPT = 16;
constexpr uint BLOCK = VPT * 32;
constexpr uint GROUPS = K / GS;
constexpr uint ROW_BYTES = K / 2;
threadgroup float sums[32];
threadgroup T xs[K];
const float inv = omnia_exact_rms_inv<T, K, SG>(h, EPS, sg, lane, sums);
omnia_exact_normalise<T, K, SG>(h, nw, inv, sg * 32 + lane, xs);
const uint row0 = threadgroup_position_in_grid.x * (SG * ROWS) + sg * ROWS;
float rg[ROWS] = {0.0f};
float ru[ROWS] = {0.0f};
float xv[VPT];
for (uint kk = 0; kk < K; kk += BLOCK) {
  const uint col = kk + lane * VPT;
  const float sum = omnia_exact_load<T, VPT>(xs + col, xv);
  const uint g = col / GS;
  for (uint r = 0; r < ROWS; ++r) {
    const uint row = row0 + r;
    const uint off = row * ROW_BYTES + col / 2;
    rg[r] += omnia_exact_qdot<VPT>((const device uint8_t*)wg + off, xv, sg_[row * GROUPS + g],
                                   bg[row * GROUPS + g], sum);
    ru[r] += omnia_exact_qdot<VPT>((const device uint8_t*)wu + off, xv, su[row * GROUPS + g],
                                   bu[row * GROUPS + g], sum);
  }
}
for (uint r = 0; r < ROWS; ++r) {
  const float gate = simd_sum(rg[r]);
  const float up = simd_sum(ru[r]);
  if (lane == 0) {
    const T g = static_cast<T>(gate);
    const T silu = g * omnia_exact_sigmoid(g);
    act[row0 + r] = silu * static_cast<T>(up);
  }
}
