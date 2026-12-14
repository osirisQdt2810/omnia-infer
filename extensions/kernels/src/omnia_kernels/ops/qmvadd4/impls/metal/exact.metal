// qmvadd4, Metal: y[n] = r[n] + T(sum_k x[k] * (scale * q[n, k] + bias)), one decode row.
// The body of an mx.fast.metal_kernel; include/metal/mlx_exact.h is its header. Each row is
// summed in MLX's qmv_fast order and rounded to T before the add, as the stock projection and
// add are, so the result is bit-identical to them.
//
// A threadgroup of SG simdgroups computes SG * ROWS rows, ROWS per simdgroup.
// Constants, written before this body by impl.py: T, K, GS, ROWS, SG, ADD (false: no residual;
// r is then not read).

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
constexpr uint VPT = 16;
constexpr uint BLOCK = VPT * 32;
constexpr uint GROUPS = K / GS;
constexpr uint ROW_BYTES = K / 2;
const uint row0 = threadgroup_position_in_grid.x * (SG * ROWS) + sg * ROWS;
float acc[ROWS] = {0.0f};
float xv[VPT];
for (uint kk = 0; kk < K; kk += BLOCK) {
  const uint col = kk + lane * VPT;
  const float sum = omnia_exact_load<T, VPT>(x + col, xv);
  const uint g = col / GS;
  for (uint r = 0; r < ROWS; ++r) {
    const uint row = row0 + r;
    acc[r] += omnia_exact_qdot<VPT>((const device uint8_t*)w + row * ROW_BYTES + col / 2, xv,
                                    scales[row * GROUPS + g], biases[row * GROUPS + g], sum);
  }
}
for (uint r = 0; r < ROWS; ++r) {
  const float s = simd_sum(acc[r]);
  if (lane == 0) {
    if (ADD) {
      y[row0 + r] = res[row0 + r] + static_cast<T>(s);
    } else {
      y[row0 + r] = static_cast<T>(s);
    }
  }
}
