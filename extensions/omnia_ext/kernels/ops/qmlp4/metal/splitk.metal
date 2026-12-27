// qmlp4's first launch, Metal, split-k: act[n] = silu(gate(x)[n]) * up(x)[n] for x already
// normalised (the stock rms_norm runs before it), one decode row. The body of an
// mx.fast.metal_kernel; quantization/four_bit.h and threading/parallel_rows.h are its header. A threadgroup of SG
// simdgroups computes ROWS rows of both gate and up, every thread its own chunks of k; each row
// is rounded to T before SiLU and the product, as the stock ops round.
// Constants, written before this body by splitk.py: T, K, GS, ROWS, SG, VPT.

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint t = sg * 32 + lane;
const uint row0 = threadgroup_position_in_grid.x * ROWS;
threadgroup float partial[SG * 2 * ROWS];
threadgroup float totals[2 * ROWS];
float acc[2 * ROWS] = {0.0f};
omnia_splitk_rows2<T, K, GS, ROWS, VPT, SG * 32>(x, wg, sg_, bg, wu, su, bu, row0, t, acc);
const float s = omnia_splitk_reduce<2 * ROWS, SG>(acc, sg, lane, t, partial);
if (t < 2 * ROWS) {
  totals[t] = s;
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (t < ROWS) {
  const T g = static_cast<T>(totals[t]);
  const T silu = g * omnia_exact_sigmoid(g);
  act[row0 + t] = silu * static_cast<T>(totals[ROWS + t]);
}
