// qkv4, Metal, MLX's order: q, k, v = projections of x = rms_norm(h), one decode row. The body
// of an mx.fast.metal_kernel; include/metal/mlx_exact.h is its header. The norm and every row are MLX's
// own order (rounded to T), so q, k and v are bit-identical to the stock norm and projections.
//
// The grid covers NQ + 2 * NKV rows, SG * ROWS per threadgroup: the first threadgroups take q's
// rows, then k's, then v's. Each normalises h into threadgroup memory itself first.
// Constants, written before this body by impl.py: T, K, GS, ROWS, SG, EPS, NQ, NKV.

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
uint row0 = threadgroup_position_in_grid.x * (SG * ROWS) + sg * ROWS;
const device uint8_t* w;
const device T* sc;
const device T* bi;
device T* out;
if (row0 < NQ) {
  w = (const device uint8_t*)wq;
  sc = sq;
  bi = bq;
  out = q;
} else if (row0 < NQ + NKV) {
  row0 -= NQ;
  w = (const device uint8_t*)wk;
  sc = sk;
  bi = bk;
  out = k;
} else {
  row0 -= NQ + NKV;
  w = (const device uint8_t*)wv;
  sc = sv;
  bi = bv;
  out = v;
}
float acc[ROWS] = {0.0f};
float xv[VPT];
for (uint kk = 0; kk < K; kk += BLOCK) {
  const uint col = kk + lane * VPT;
  const float sum = omnia_exact_load<T, VPT>(xs + col, xv);
  const uint g = col / GS;
  for (uint r = 0; r < ROWS; ++r) {
    const uint row = row0 + r;
    acc[r] += omnia_exact_qdot<VPT>(w + row * ROW_BYTES + col / 2, xv, sc[row * GROUPS + g],
                                    bi[row * GROUPS + g], sum);
  }
}
for (uint r = 0; r < ROWS; ++r) {
  const float s = simd_sum(acc[r]);
  if (lane == 0) {
    out[row0 + r] = static_cast<T>(s);
  }
}
