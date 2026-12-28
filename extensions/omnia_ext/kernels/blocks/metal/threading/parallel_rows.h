// Used by: qkv4, qmvadd4, qmlp4.
//
// Split-k helpers for the fused decode ops' fast kernels (qkv4, qmvadd4, qmlp4 metal_v1): every
// thread of a threadgroup takes its own chunks of k for the threadgroup's rows, so a row is read
// by SG simdgroups at once (more bytes in flight than MLX's one simdgroup a row: about 5-15% more
// bandwidth on Qwen3 4B's decode shapes in a dependent chain). Needs quantization/four_bit.h before it. The sums
// meet in another order than MLX's, so results agree with the stock ops to the dtype's rounding,
// not bit for bit (the exact kernels are arithmetic/mlx.h's).

// ROWS rows of a 4-bit matrix (row stride K / 8 words) against x, over thread t's chunks of VPT
// columns (t, t + NT, ...; NT threads in the threadgroup), added into acc.
template <typename T, uint K, uint GS, uint ROWS, uint VPT, uint NT, typename XP>
inline void omnia_splitk_rows(XP x, const device uint32_t* w, const device T* scales,
                              const device T* biases, uint row0, uint t, thread float* acc) {
  constexpr uint GROUPS = K / GS;
  thread float xv[VPT];
  for (uint c = t; c < K / VPT; c += NT) {
    const uint col = c * VPT;
    const float xsum = omnia_q4_load_x<T, VPT>(x + col, xv);
    const uint g = col / GS;
    for (uint r = 0; r < ROWS; ++r) {
      const uint row = row0 + r;
      const device uint16_t* wr = (const device uint16_t*)(w + (row * K + col) / 8);
      acc[r] += float(scales[row * GROUPS + g]) * omnia_q4_dot<VPT>(wr, xv) +
                float(biases[row * GROUPS + g]) * xsum;
    }
  }
}

// The same for two matrices of one shape against one x (an MLP's gate and up), each chunk of x
// read once: the first's rows into acc[0, ROWS), the second's into acc[ROWS, 2 * ROWS).
template <typename T, uint K, uint GS, uint ROWS, uint VPT, uint NT, typename XP>
inline void omnia_splitk_rows2(XP x, const device uint32_t* wa, const device T* sa,
                               const device T* ba, const device uint32_t* wb,
                               const device T* sb, const device T* bb, uint row0, uint t,
                               thread float* acc) {
  constexpr uint GROUPS = K / GS;
  thread float xv[VPT];
  for (uint c = t; c < K / VPT; c += NT) {
    const uint col = c * VPT;
    const float xsum = omnia_q4_load_x<T, VPT>(x + col, xv);
    const uint g = col / GS;
    for (uint r = 0; r < ROWS; ++r) {
      const uint row = row0 + r;
      const uint word = (row * K + col) / 8;
      const uint group = row * GROUPS + g;
      acc[r] += float(sa[group]) * omnia_q4_dot<VPT>((const device uint16_t*)(wa + word), xv) +
                float(ba[group]) * xsum;
      acc[ROWS + r] +=
          float(sb[group]) * omnia_q4_dot<VPT>((const device uint16_t*)(wb + word), xv) +
          float(bb[group]) * xsum;
    }
  }
}

// The threadgroup's sums of acc[r]: SG simdgroups' partial sums meet in `partial` (SG * N
// floats); thread r < N returns row r's total (others return 0). Every thread calls it.
template <uint N, uint SG>
inline float omnia_splitk_reduce(thread float* acc, uint sg, uint lane, uint t,
                                 threadgroup float* partial) {
  for (uint r = 0; r < N; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0) {
      partial[sg * N + r] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  if (t < N) {
    for (uint i = 0; i < SG; ++i) {
      total += partial[i * N + t];
    }
  }
  return total;
}
