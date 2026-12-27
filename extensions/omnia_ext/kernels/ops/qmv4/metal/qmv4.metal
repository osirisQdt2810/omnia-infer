// qmv4, Metal: y[n] = sum_k x[k] * (scale * q[n, k] + bias), one decode row (m == 1).
// The body of an mx.fast.metal_kernel; quantization/four_bit.h is its header.
//
// One threadgroup computes ROWS output rows. Its SG simdgroups split k between them: thread t
// of the threadgroup takes the chunks of VPT columns t, t + 32 * SG, ...; each simdgroup sums
// its lanes, and the first ROWS threads add the simdgroups' sums. Splitting k keeps many
// threads in flight on the smaller shapes, where one simdgroup per row group waits on memory.
//
// Constants, written before this body by impl.py (one kernel per set): T (the activations'
// Metal type), K (columns), GS (group size), ROWS, SG, VPT (values per thread per chunk; it
// divides GS and K).

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint t = sg * 32 + lane;
const uint row0 = threadgroup_position_in_grid.x * ROWS;
constexpr uint GROUPS = K / GS;
constexpr uint CHUNKS = K / VPT;

threadgroup float partial[SG * ROWS];
float acc[ROWS] = {0.0f};
float xv[VPT];
for (uint c = t; c < CHUNKS; c += SG * 32) {
  const uint col = c * VPT;
  const float xsum = omnia_q4_load_x<T, VPT>(x + col, xv);
  const uint g = col / GS;
  for (uint r = 0; r < ROWS; ++r) {
    const uint row = row0 + r;
    const device uint16_t* wr = (const device uint16_t*)(w + (row * K + col) / 8);
    const float dot = omnia_q4_dot<VPT>(wr, xv);
    acc[r] += float(scales[row * GROUPS + g]) * dot + float(biases[row * GROUPS + g]) * xsum;
  }
}
for (uint r = 0; r < ROWS; ++r) {
  const float s = simd_sum(acc[r]);
  if (lane == 0) {
    partial[sg * ROWS + r] = s;
  }
}
threadgroup_barrier(mem_flags::mem_threadgroup);
if (t < ROWS) {
  float s = 0.0f;
  for (uint i = 0; i < SG; ++i) {
    s += partial[i * ROWS + t];
  }
  y[row0 + t] = T(s);
}
