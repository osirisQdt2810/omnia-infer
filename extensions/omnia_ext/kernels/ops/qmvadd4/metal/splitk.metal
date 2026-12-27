// qmvadd4, Metal, split-k: y[n] = r[n] + T(sum_k x[k] * (scale * q[n, k] + bias)), one decode
// row. The body of an mx.fast.metal_kernel; quantization/four_bit.h and threading/parallel_rows.h are its header.
// A threadgroup of SG simdgroups computes ROWS rows, every thread its own chunks of k.
// Constants, written before this body by splitk.py: T, K, GS, ROWS, SG, VPT, ADD (false: no
// residual; r is then not read).

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint t = sg * 32 + lane;
const uint row0 = threadgroup_position_in_grid.x * ROWS;
threadgroup float partial[SG * ROWS];
float acc[ROWS] = {0.0f};
omnia_splitk_rows<T, K, GS, ROWS, VPT, SG * 32>(x, w, scales, biases, row0, t, acc);
const float s = omnia_splitk_reduce<ROWS, SG>(acc, sg, lane, t, partial);
if (t < ROWS) {
  if (ADD) {
    y[row0 + t] = res[row0 + t] + static_cast<T>(s);
  } else {
    y[row0 + t] = static_cast<T>(s);
  }
}
