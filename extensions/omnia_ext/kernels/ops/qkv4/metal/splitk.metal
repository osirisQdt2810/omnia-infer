// qkv4, Metal, split-k: q, k, v = projections of x, already normalised (the stock rms_norm runs
// before it), one decode row. The body of an mx.fast.metal_kernel; quantization/four_bit.h and
// threading/parallel_rows.h are its header. The grid covers NQ + 2 * NKV rows, ROWS per threadgroup (q's rows
// first, then k's, then v's), every thread its own chunks of k.
// Constants, written before this body by splitk.py: T, K, GS, ROWS, SG, VPT, NQ, NKV.

const uint lane = thread_index_in_simdgroup;
const uint sg = simdgroup_index_in_threadgroup;
const uint t = sg * 32 + lane;
uint row0 = threadgroup_position_in_grid.x * ROWS;
const device uint32_t* w;
const device T* sc;
const device T* bi;
device T* out;
if (row0 < NQ) {
  w = wq;
  sc = sq;
  bi = bq;
  out = q;
} else if (row0 < NQ + NKV) {
  row0 -= NQ;
  w = wk;
  sc = sk;
  bi = bk;
  out = k;
} else {
  row0 -= NQ + NKV;
  w = wv;
  sc = sv;
  bi = bv;
  out = v;
}
threadgroup float partial[SG * ROWS];
float acc[ROWS] = {0.0f};
omnia_splitk_rows<T, K, GS, ROWS, VPT, SG * 32>(x, w, sc, bi, row0, t, acc);
const float s = omnia_splitk_reduce<ROWS, SG>(acc, sg, lane, t, partial);
if (t < ROWS) {
  out[row0 + t] = static_cast<T>(s);
}
