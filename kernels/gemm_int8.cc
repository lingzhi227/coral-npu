// Custom int8 GEMM for Coral NPU (RVV 1.0, VLEN=128).
// C[M x N] (int32) = A[M x K] (int8) * B[K x N] (int8), all row-major.
// Same contract as the official kernel: A or B is symmetric (no -128 on both
// sides), so the sum of two int8 products always fits in int16.
//
// What the microbenchmarks showed (docs/log.md, runs 1-3):
//  - MAC and ALU units: 2 uops/cycle each; dispatch: about 3 uops/cycle.
//  - Vector loads cost about 2 cycles per instruction plus 1 cycle per 16
//    bytes, so small loads are expensive: one m8 load of 128 bytes takes 10
//    cycles, eight m1 loads of the same bytes take 24.
//  - Scalar loads have 4 cycles latency; strided vector loads are very slow.
//
// v2 design:
//  - B is packed once (weights are constant in inference): for each 32-column
//    panel, every group of 4 k-rows is stored as 128 contiguous bytes, so a
//    single vle8 m8 brings in 4 k-rows x 32 columns.
//  - Micro-kernel: 2 rows of A x 32 columns. Each loaded B row is used by both
//    rows of A. Two k-steps are summed in int16 (vwmul + vwmacc, e8m2), then
//    widened into int32 accumulators (vwadd.wv, e16m4): exact int32 result.
//  - Registers: B v24-v31 (one m8 group), acc row0 v8-v15, acc row1 v16-v23,
//    int16 temps v0-v3 (row0) and v4-v7 (row1). All 32 registers are used.
#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

#define LZ_VCLOB                                                             \
  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",  \
      "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",  \
      "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",  \
      "vl", "vtype"

static inline size_t round_up(size_t x, size_t m) { return (x + m - 1) / m * m; }

// A bytes k..k+3 of one row as a 32-bit word; bytes at or past K are zero.
static inline uint32_t a_bundle(const int8_t *row, size_t k, size_t K) {
  uint32_t v = 0;
  if (k + 4 <= K) {
    // Plain scalar lw (misaligned addresses are handled by the core). A C
    // memcpy here was compiled into a vector load plus vmv.x.s, which stalls
    // on the vector pipeline (run 4).
    asm("lw %0, 0(%1)" : "=r"(v) : "r"(row + k), "m"(*(const int8_t(*)[4])(row + k)));
  } else {
    for (size_t i = 0; k + i < K; ++i) v |= (uint32_t)(uint8_t)row[k + i] << (8 * i);
  }
  return v;
}

extern "C" {

// Packed size in bytes for B[K x N].
size_t lz_packed_b_size(size_t K, size_t N) { return round_up(K, 4) * round_up(N, 32); }

// Pack B[K x N] into 32-column panels of 4-row groups (zero padded).
void lz_pack_b(const int8_t *B, int8_t *Bp, size_t K, size_t N) {
  const size_t Kp = round_up(K, 4);
  for (size_t n0 = 0; n0 < N; n0 += 32) {
    int8_t *panel = Bp + (n0 / 32) * Kp * 32;
    for (size_t k = 0; k < Kp; ++k) {
      int8_t *dst = panel + (k / 4) * 128 + (k % 4) * 32;
      for (size_t j = 0; j < 32; ++j) {
        dst[j] = (k < K && n0 + j < N) ? B[k * N + n0 + j] : 0;
      }
    }
  }
}

}  // extern "C"

// One group of 4 k-steps for rows (r0, r1). B group already in v24-v31:
// k+0 in v24-v25, k+1 in v26-v27, k+2 in v28-v29, k+3 in v30-v31.
#define GROUP2                                     \
  "vsetvli zero, %[v32], e8, m2, ta, ma\n"         \
  "vwmul.vx v0, v24, %[x0]\n"                      \
  "vwmul.vx v4, v24, %[x1]\n"                      \
  "srli %[t0], %[x0], 8\n"                         \
  "srli %[t1], %[x1], 8\n"                         \
  "vwmacc.vx v0, %[t0], v26\n"                     \
  "vwmacc.vx v4, %[t1], v26\n"                     \
  "vsetvli zero, %[v32], e16, m4, ta, ma\n"        \
  "vwadd.wv v8, v8, v0\n"                          \
  "vwadd.wv v16, v16, v4\n"                        \
  "vsetvli zero, %[v32], e8, m2, ta, ma\n"         \
  "srli %[t0], %[x0], 16\n"                        \
  "srli %[t1], %[x1], 16\n"                        \
  "vwmul.vx v0, v28, %[t0]\n"                      \
  "vwmul.vx v4, v28, %[t1]\n"                      \
  "srli %[t0], %[x0], 24\n"                        \
  "srli %[t1], %[x1], 24\n"                        \
  "vwmacc.vx v0, %[t0], v30\n"                     \
  "vwmacc.vx v4, %[t1], v30\n"                     \
  "vsetvli zero, %[v32], e16, m4, ta, ma\n"        \
  "vwadd.wv v8, v8, v0\n"                          \
  "vwadd.wv v16, v16, v4\n"

// The k-loop of one tile is a single asm block: next A bundles are loaded one
// group ahead (software pipelining), and the only loop control is one counter.
// A compiler-generated loop cost about 6 cycles more per group (run 10).
#define GROUP1                                     \
  "vsetvli zero, %[v32], e8, m2, ta, ma\n"         \
  "vwmul.vx v0, v24, %[x0]\n"                      \
  "srli %[t0], %[x0], 8\n"                         \
  "vwmacc.vx v0, %[t0], v26\n"                     \
  "srli %[t0], %[x0], 16\n"                        \
  "vwmul.vx v4, v28, %[t0]\n"                      \
  "srli %[t0], %[x0], 24\n"                        \
  "vwmacc.vx v4, %[t0], v30\n"                     \
  "vsetvli zero, %[v32], e16, m4, ta, ma\n"        \
  "vwadd.wv v8, v8, v0\n"                          \
  "vwadd.wv v8, v8, v4\n"

#define LOADB "vsetvli zero, %[v128], e8, m8, ta, ma\n vle8.v v24, (%[pb])\n"

// 2 rows of A x one 32-column panel of packed B.
static void tile_2x32(const int8_t *A0, const int8_t *A1, const int8_t *panel,
                      int32_t *C0, int32_t *C1, size_t K, size_t vl) {
  asm volatile(
      "vsetvli zero, %0, e32, m8, ta, ma\n"
      "vmv.v.i v8, 0\n vmv.v.i v16, 0\n" ::"r"(32)
      : LZ_VCLOB);
  const int8_t *pb = panel;
  const size_t ng = K / 4;  // groups with all 4 A bytes inside the row
  if (ng > 0) {
    const int8_t *pa0 = A0, *pa1 = A1;
    size_t cnt = ng - 1;
    uint32_t x0, x1, n0, n1, t0, t1;
    asm volatile(
        "lw %[x0], 0(%[pa0])\n"
        "lw %[x1], 0(%[pa1])\n"
        "beqz %[cnt], 2f\n"
        "1:\n"
        "lw %[n0], 4(%[pa0])\n"
        "lw %[n1], 4(%[pa1])\n" LOADB GROUP2
        "addi %[pb], %[pb], 128\n"
        "addi %[pa0], %[pa0], 4\n"
        "addi %[pa1], %[pa1], 4\n"
        "mv %[x0], %[n0]\n"
        "mv %[x1], %[n1]\n"
        "addi %[cnt], %[cnt], -1\n"
        "bnez %[cnt], 1b\n"
        "2:\n" LOADB GROUP2
        "addi %[pb], %[pb], 128\n"
        : [pa0] "+r"(pa0), [pa1] "+r"(pa1), [pb] "+r"(pb), [cnt] "+r"(cnt),
          [x0] "=&r"(x0), [x1] "=&r"(x1), [n0] "=&r"(n0), [n1] "=&r"(n1),
          [t0] "=&r"(t0), [t1] "=&r"(t1)
        : [v32] "r"(32), [v128] "r"(128)
        : LZ_VCLOB, "memory");
  }
  if (K % 4) {  // last partial group: A bytes past K are zero, B rows are zero
    uint32_t x0 = a_bundle(A0, ng * 4, K), x1 = a_bundle(A1, ng * 4, K), t0, t1;
    asm volatile(LOADB GROUP2
                 : [t0] "=&r"(t0), [t1] "=&r"(t1)
                 : [pb] "r"(pb), [x0] "r"(x0), [x1] "r"(x1), [v32] "r"(32),
                   [v128] "r"(128)
                 : LZ_VCLOB, "memory");
  }
  asm volatile(
      "vsetvli zero, %[vl], e32, m8, ta, ma\n"
      "vse32.v v8, (%[c0])\n"
      "vse32.v v16, (%[c1])\n" ::[vl] "r"(vl),
      [c0] "r"(C0), [c1] "r"(C1)
      : LZ_VCLOB, "memory");
}

// 1 row of A x one 32-column panel (leftover row, and M == 1).
static void tile_1x32(const int8_t *A0, const int8_t *panel, int32_t *C0, size_t K,
                      size_t vl) {
  asm volatile(
      "vsetvli zero, %0, e32, m8, ta, ma\n"
      "vmv.v.i v8, 0\n" ::"r"(32)
      : LZ_VCLOB);
  const int8_t *pb = panel;
  const size_t ng = K / 4;
  if (ng > 0) {
    const int8_t *pa0 = A0;
    size_t cnt = ng - 1;
    uint32_t x0, n0, t0;
    asm volatile(
        "lw %[x0], 0(%[pa0])\n"
        "beqz %[cnt], 2f\n"
        "1:\n"
        "lw %[n0], 4(%[pa0])\n" LOADB GROUP1
        "addi %[pb], %[pb], 128\n"
        "addi %[pa0], %[pa0], 4\n"
        "mv %[x0], %[n0]\n"
        "addi %[cnt], %[cnt], -1\n"
        "bnez %[cnt], 1b\n"
        "2:\n" LOADB GROUP1
        "addi %[pb], %[pb], 128\n"
        : [pa0] "+r"(pa0), [pb] "+r"(pb), [cnt] "+r"(cnt), [x0] "=&r"(x0),
          [n0] "=&r"(n0), [t0] "=&r"(t0)
        : [v32] "r"(32), [v128] "r"(128)
        : LZ_VCLOB, "memory");
  }
  if (K % 4) {
    uint32_t x0 = a_bundle(A0, ng * 4, K), t0;
    asm volatile(LOADB GROUP1
                 : [t0] "=&r"(t0)
                 : [pb] "r"(pb), [x0] "r"(x0), [v32] "r"(32), [v128] "r"(128)
                 : LZ_VCLOB, "memory");
  }
  asm volatile(
      "vsetvli zero, %[vl], e32, m8, ta, ma\n"
      "vse32.v v8, (%[c0])\n" ::[vl] "r"(vl),
      [c0] "r"(C0)
      : LZ_VCLOB, "memory");
}

extern "C" {

// C = A * B with B already packed by lz_pack_b.
void lz_matmul_int8_packed(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
                           int32_t *__restrict__ C, size_t M, size_t K, size_t N) {
  const size_t Kp = round_up(K, 4);
  for (size_t n0 = 0; n0 < N; n0 += 32) {
    const size_t vl = N - n0 < 32 ? N - n0 : 32;
    const int8_t *panel = Bp + (n0 / 32) * Kp * 32;
    size_t m = 0;
    for (; m + 2 <= M; m += 2) {
      tile_2x32(A + m * K, A + (m + 1) * K, panel, C + m * N + n0, C + (m + 1) * N + n0,
                K, vl);
    }
    if (m < M) tile_1x32(A + m * K, panel, C + m * N + n0, K, vl);
  }
}

}  // extern "C"

// ---------------------------------------------------------------------------
// v3: one row of A x 64 columns, B packed in k-pairs.
// Timing model from microbench5 (docs/log.md): the core issues about 1.3-1.5
// instructions per cycle (scalar ones included), MAC and ALU latency is 4
// cycles, and dispatch is in order. So the kernel must use few, large
// instructions. Per k-pair: one whole-register load (vl8re8, no vsetvli),
// vwmul + vwmacc at e8m4 (64 lanes), two vwadd.wv at e16m4: about 9
// instructions per 128 MACs. Registers: B v0-v7 (row k in v0-v3, row k+1 in
// v4-v7), int16 temps v8-v15, int32 acc v16-v23 (lanes 0-31), v24-v31 (32-63).

extern "C" {

// +128: the pipelined kernel reads one k-pair past the end of a panel.
size_t lz_packed_b64_size(size_t K, size_t N) { return round_up(K, 2) * round_up(N, 64) + 128; }

// Pack B[K x N] into 64-column panels; inside a panel, each k-pair is 128
// contiguous bytes (row k, then row k+1). Zero padded.
void lz_pack_b64(const int8_t *B, int8_t *Bp, size_t K, size_t N) {
  const size_t Kp = round_up(K, 2);
  for (size_t n0 = 0; n0 < N; n0 += 64) {
    int8_t *panel = Bp + (n0 / 64) * Kp * 64;
    for (size_t k = 0; k < Kp; ++k) {
      int8_t *dst = panel + k * 64;
      for (size_t j = 0; j < 64; ++j) {
        dst[j] = (k < K && n0 + j < N) ? B[k * N + n0 + j] : 0;
      }
    }
  }
}

}  // extern "C"

// One k-pair: B pair at (pb), A bytes in the low bytes of XA (k) and XB (k+1).
#define PAIR64(XA, XB)                         \
  "vl8re8.v v0, (%[pb])\n"                     \
  "addi %[pb], %[pb], 128\n"                   \
  "vsetvli zero, %[v64], e8, m4, ta, ma\n"     \
  "vwmul.vx v8, v0, " XA "\n"                  \
  "vwmacc.vx v8, " XB ", v4\n"                 \
  "vsetvli zero, %[v32], e16, m4, ta, ma\n"    \
  "vwadd.wv v16, v16, v8\n"                    \
  "vwadd.wv v24, v24, v12\n"

static void tile_1x64(const int8_t *A0, const int8_t *panel, int32_t *C0, size_t K,
                      size_t vl) {
  asm volatile(
      "vsetvli zero, %0, e32, m8, ta, ma\n"
      "vmv.v.i v16, 0\n vmv.v.i v24, 0\n" ::"r"(32)
      : LZ_VCLOB);
  const int8_t *pb = panel;
  const size_t ng = K / 4;  // groups of 4 k (two k-pairs) fully inside the row
  if (ng > 0) {
    const int8_t *pa = A0;
    size_t cnt = ng - 1;
    uint32_t x, n, t1, t2, t3;
    asm volatile(
        "lw %[x], 0(%[pa])\n"
        "beqz %[cnt], 2f\n"
        "1:\n"
        "lw %[n], 4(%[pa])\n"
        "srli %[t1], %[x], 8\n" PAIR64("%[x]", "%[t1]")
        "srli %[t2], %[x], 16\n"
        "srli %[t3], %[x], 24\n" PAIR64("%[t2]", "%[t3]")
        "addi %[pa], %[pa], 4\n"
        "mv %[x], %[n]\n"
        "addi %[cnt], %[cnt], -1\n"
        "bnez %[cnt], 1b\n"
        "2:\n"
        "srli %[t1], %[x], 8\n" PAIR64("%[x]", "%[t1]")
        "srli %[t2], %[x], 16\n"
        "srli %[t3], %[x], 24\n" PAIR64("%[t2]", "%[t3]")
        : [pa] "+r"(pa), [pb] "+r"(pb), [cnt] "+r"(cnt), [x] "=&r"(x), [n] "=&r"(n),
          [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3)
        : [v32] "r"(32), [v64] "r"(64)
        : LZ_VCLOB, "memory");
  }
  for (size_t k = ng * 4; k < K; k += 2) {  // remaining 1-3 k (B rows past K are 0)
    int32_t xa = A0[k], xb = (k + 1 < K) ? A0[k + 1] : 0;
    asm volatile(PAIR64("%[xa]", "%[xb]")
                 : [pb] "+r"(pb)
                 : [xa] "r"(xa), [xb] "r"(xb), [v32] "r"(32), [v64] "r"(64)
                 : LZ_VCLOB, "memory");
  }
  size_t lo = vl < 32 ? vl : 32, hi = vl - lo;
  asm volatile(
      "vsetvli zero, %[lo], e32, m8, ta, ma\n"
      "vse32.v v16, (%[c])\n" ::[lo] "r"(lo), [c] "r"(C0)
      : LZ_VCLOB, "memory");
  if (hi)
    asm volatile(
        "vsetvli zero, %[hi], e32, m8, ta, ma\n"
        "vse32.v v24, (%[c])\n" ::[hi] "r"(hi), [c] "r"(C0 + 32)
        : LZ_VCLOB, "memory");
}

extern "C" {

// C = A * B with B packed by lz_pack_b64.
void lz_matmul_int8_p64(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
                        int32_t *__restrict__ C, size_t M, size_t K, size_t N) {
  const size_t Kp = round_up(K, 2);
  for (size_t n0 = 0; n0 < N; n0 += 64) {
    const size_t vl = N - n0 < 64 ? N - n0 : 64;
    const int8_t *panel = Bp + (n0 / 64) * Kp * 64;
    for (size_t m = 0; m < M; ++m) tile_1x64(A + m * K, panel, C + m * N + n0, K, vl);
  }
}

}  // extern "C"

// ---------------------------------------------------------------------------
// v3b: same tile, but B rows are loaded one k-pair ahead with two m4
// whole-register loads: the next row k goes into v0 as soon as the vwmul that
// reads v0 is dispatched, the next row k+1 into v4 after the vwmacc. The loads
// then run under the current pair's multiplies and adds (run 14 showed about
// 3.5 cycles per pair lost waiting for the single m8 load).
// pb points at the next pair, pc = pb + 64.
#define PAIR64P(XA, XB)                        \
  "vsetvli zero, %[v64], e8, m4, ta, ma\n"     \
  "vwmul.vx v8, v0, " XA "\n"                  \
  "vl4re8.v v0, (%[pb])\n"                     \
  "vwmacc.vx v8, " XB ", v4\n"                 \
  "vl4re8.v v4, (%[pc])\n"                     \
  "addi %[pb], %[pb], 128\n"                   \
  "addi %[pc], %[pc], 128\n"                   \
  "vsetvli zero, %[v32], e16, m4, ta, ma\n"    \
  "vwadd.wv v16, v16, v8\n"                    \
  "vwadd.wv v24, v24, v12\n"

static void tile_1x64p(const int8_t *A0, const int8_t *panel, int32_t *C0, size_t K,
                       size_t vl) {
  const int8_t *pb = panel, *pc = panel + 64;
  asm volatile(
      "vsetvli zero, %[v32], e32, m8, ta, ma\n"
      "vmv.v.i v16, 0\n vmv.v.i v24, 0\n"
      "vl4re8.v v0, (%[pb])\n"
      "vl4re8.v v4, (%[pc])\n"
      "addi %[pb], %[pb], 128\n"
      "addi %[pc], %[pc], 128\n"
      : [pb] "+r"(pb), [pc] "+r"(pc)
      : [v32] "r"(32)
      : LZ_VCLOB, "memory");
  const size_t ng = K / 4;
  if (ng > 0) {
    const int8_t *pa = A0;
    size_t cnt = ng - 1;
    uint32_t x, n, t1, t2, t3;
    asm volatile(
        "lw %[x], 0(%[pa])\n"
        "beqz %[cnt], 2f\n"
        "1:\n"
        "lw %[n], 4(%[pa])\n"
        "srli %[t1], %[x], 8\n" PAIR64P("%[x]", "%[t1]")
        "srli %[t2], %[x], 16\n"
        "srli %[t3], %[x], 24\n" PAIR64P("%[t2]", "%[t3]")
        "addi %[pa], %[pa], 4\n"
        "mv %[x], %[n]\n"
        "addi %[cnt], %[cnt], -1\n"
        "bnez %[cnt], 1b\n"
        "2:\n"
        "srli %[t1], %[x], 8\n" PAIR64P("%[x]", "%[t1]")
        "srli %[t2], %[x], 16\n"
        "srli %[t3], %[x], 24\n" PAIR64P("%[t2]", "%[t3]")
        : [pa] "+r"(pa), [pb] "+r"(pb), [pc] "+r"(pc), [cnt] "+r"(cnt), [x] "=&r"(x),
          [n] "=&r"(n), [t1] "=&r"(t1), [t2] "=&r"(t2), [t3] "=&r"(t3)
        : [v32] "r"(32), [v64] "r"(64)
        : LZ_VCLOB, "memory");
  }
  for (size_t k = ng * 4; k < K; k += 2) {
    int32_t xa = A0[k], xb = (k + 1 < K) ? A0[k + 1] : 0;
    asm volatile(PAIR64P("%[xa]", "%[xb]")
                 : [pb] "+r"(pb), [pc] "+r"(pc)
                 : [xa] "r"(xa), [xb] "r"(xb), [v32] "r"(32), [v64] "r"(64)
                 : LZ_VCLOB, "memory");
  }
  size_t lo = vl < 32 ? vl : 32, hi = vl - lo;
  asm volatile(
      "vsetvli zero, %[lo], e32, m8, ta, ma\n"
      "vse32.v v16, (%[c])\n" ::[lo] "r"(lo), [c] "r"(C0)
      : LZ_VCLOB, "memory");
  if (hi)
    asm volatile(
        "vsetvli zero, %[hi], e32, m8, ta, ma\n"
        "vse32.v v24, (%[c])\n" ::[hi] "r"(hi), [c] "r"(C0 + 32)
        : LZ_VCLOB, "memory");
}

extern "C" {

// variant 0: v3 (m8 load per pair); variant 1: v3b (pipelined m4 loads).
uint32_t lz_variant = 1;

void lz_matmul_int8_p64v(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
                         int32_t *__restrict__ C, size_t M, size_t K, size_t N) {
  const size_t Kp = round_up(K, 2);
  for (size_t n0 = 0; n0 < N; n0 += 64) {
    const size_t vl = N - n0 < 64 ? N - n0 : 64;
    const int8_t *panel = Bp + (n0 / 64) * Kp * 64;
    for (size_t m = 0; m < M; ++m) {
      if (lz_variant == 1)
        tile_1x64p(A + m * K, panel, C + m * N + n0, K, vl);
      else
        tile_1x64(A + m * K, panel, C + m * N + n0, K, vl);
    }
  }
}

}  // extern "C"

// ---------------------------------------------------------------------------
// v4: 2 rows of A x 32 columns, B packed as in lz_pack_b (32-column panels,
// k-rows of 32 bytes in order), so one k-pair is 64 contiguous bytes: one
// whole-register m4 load (vl4re8) per pair, shared by both rows. Two B
// buffers (v0-v3, v4-v7): the next pair is loaded while the current one is
// used. Registers: B v0-v7, temps v8-v11 (row0) v12-v15 (row1), acc v16-v23
// (row0, e32m8) v24-v31 (row1). Loads per MAC are half of v3's.
#define P2(VB, XA0, XA1, XB0, XB1)               \
  "vsetvli zero, %[v32], e8, m2, ta, ma\n"       \
  "vwmul.vx v8, " VB ", " XA0 "\n"               \
  "vwmul.vx v12, " VB ", " XA1 "\n"

static void tile_2x32b(const int8_t *A0, const int8_t *A1, const int8_t *panel,
                       int32_t *C0, int32_t *C1, size_t K, size_t vl) {
  const int8_t *pb = panel;
  asm volatile(
      "vsetvli zero, %[v32], e32, m8, ta, ma\n"
      "vmv.v.i v16, 0\n vmv.v.i v24, 0\n"
      "vl4re8.v v0, (%[pb])\n"
      "addi %[pb], %[pb], 64\n"
      : [pb] "+r"(pb)
      : [v32] "r"(32)
      : LZ_VCLOB, "memory");
  const size_t ng = K / 4;
  if (ng > 0) {
    const int8_t *pa0 = A0, *pa1 = A1;
    size_t cnt = ng - 1;
    uint32_t x0, x1, n0, n1, t0, t1;
#define GROUP_2x32B                                \
  "vl4re8.v v4, (%[pb])\n"                         \
  "addi %[pb], %[pb], 64\n"                        \
  "vsetvli zero, %[v32], e8, m2, ta, ma\n"         \
  "vwmul.vx v8, v0, %[x0]\n"                       \
  "vwmul.vx v12, v0, %[x1]\n"                      \
  "srli %[t0], %[x0], 8\n"                         \
  "srli %[t1], %[x1], 8\n"                         \
  "vwmacc.vx v8, %[t0], v2\n"                      \
  "vwmacc.vx v12, %[t1], v2\n"                     \
  "vsetvli zero, %[v32], e16, m4, ta, ma\n"        \
  "vwadd.wv v16, v16, v8\n"                        \
  "vwadd.wv v24, v24, v12\n"                       \
  "vl4re8.v v0, (%[pb])\n"                         \
  "addi %[pb], %[pb], 64\n"                        \
  "vsetvli zero, %[v32], e8, m2, ta, ma\n"         \
  "srli %[t0], %[x0], 16\n"                        \
  "srli %[t1], %[x1], 16\n"                        \
  "vwmul.vx v8, v4, %[t0]\n"                       \
  "vwmul.vx v12, v4, %[t1]\n"                      \
  "srli %[t0], %[x0], 24\n"                        \
  "srli %[t1], %[x1], 24\n"                        \
  "vwmacc.vx v8, %[t0], v6\n"                      \
  "vwmacc.vx v12, %[t1], v6\n"                     \
  "vsetvli zero, %[v32], e16, m4, ta, ma\n"        \
  "vwadd.wv v16, v16, v8\n"                        \
  "vwadd.wv v24, v24, v12\n"
    asm volatile(
        "lw %[x0], 0(%[pa0])\n"
        "lw %[x1], 0(%[pa1])\n"
        "beqz %[cnt], 2f\n"
        "1:\n"
        "lw %[n0], 4(%[pa0])\n"
        "lw %[n1], 4(%[pa1])\n" GROUP_2x32B
        "addi %[pa0], %[pa0], 4\n"
        "addi %[pa1], %[pa1], 4\n"
        "mv %[x0], %[n0]\n"
        "mv %[x1], %[n1]\n"
        "addi %[cnt], %[cnt], -1\n"
        "bnez %[cnt], 1b\n"
        "2:\n" GROUP_2x32B
        : [pa0] "+r"(pa0), [pa1] "+r"(pa1), [pb] "+r"(pb), [cnt] "+r"(cnt),
          [x0] "=&r"(x0), [x1] "=&r"(x1), [n0] "=&r"(n0), [n1] "=&r"(n1),
          [t0] "=&r"(t0), [t1] "=&r"(t1)
        : [v32] "r"(32)
        : LZ_VCLOB, "memory");
  }
  // Remaining 1-3 k: one k at a time with the pair already in v0-v3 / next.
  for (size_t k = ng * 4; k < K; k += 2) {
    int32_t a0 = A0[k], a1 = A1[k];
    int32_t b0 = (k + 1 < K) ? A0[k + 1] : 0, b1 = (k + 1 < K) ? A1[k + 1] : 0;
    asm volatile(
        "vsetvli zero, %[v32], e8, m2, ta, ma\n"
        "vwmul.vx v8, v0, %[a0]\n"
        "vwmul.vx v12, v0, %[a1]\n"
        "vwmacc.vx v8, %[b0], v2\n"
        "vwmacc.vx v12, %[b1], v2\n"
        "vsetvli zero, %[v32], e16, m4, ta, ma\n"
        "vwadd.wv v16, v16, v8\n"
        "vwadd.wv v24, v24, v12\n"
        "vl4re8.v v0, (%[pb])\n"
        "addi %[pb], %[pb], 64\n"
        : [pb] "+r"(pb)
        : [a0] "r"(a0), [a1] "r"(a1), [b0] "r"(b0), [b1] "r"(b1), [v32] "r"(32)
        : LZ_VCLOB, "memory");
  }
  asm volatile(
      "vsetvli zero, %[vl], e32, m8, ta, ma\n"
      "vse32.v v16, (%[c0])\n"
      "vse32.v v24, (%[c1])\n" ::[vl] "r"(vl),
      [c0] "r"(C0), [c1] "r"(C1)
      : LZ_VCLOB, "memory");
}

static void tile_1x32b(const int8_t *A0, const int8_t *panel, int32_t *C0, size_t K,
                       size_t vl) {
  // Leftover row: reuse the 2-row tile with a zero row would waste MACs; use
  // the v2 1x32 tile (packed layout is the same).
  tile_1x32(A0, panel, C0, K, vl);
}

extern "C" {

void lz_matmul_int8_v4(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
                       int32_t *__restrict__ C, size_t M, size_t K, size_t N) {
  const size_t Kp = round_up(K, 4);
  for (size_t n0 = 0; n0 < N; n0 += 32) {
    const size_t vl = N - n0 < 32 ? N - n0 : 32;
    const int8_t *panel = Bp + (n0 / 32) * Kp * 32;
    size_t m = 0;
    for (; m + 2 <= M; m += 2)
      tile_2x32b(A + m * K, A + (m + 1) * K, panel, C + m * N + n0, C + (m + 1) * N + n0,
                 K, vl);
    if (m < M) tile_1x32b(A + m * K, panel, C + m * N + n0, K, vl);
  }
}

}  // extern "C"

// ---------------------------------------------------------------------------
// Vectorized packing (the scalar versions above cost about 10x the GEMM).
extern "C" {

// v3 layout: 64-column panels, k-rows of 64 bytes, K padded to even.
void lz_pack_b64_vec(const int8_t *B, int8_t *Bp, size_t K, size_t N) {
  const size_t Kp = round_up(K, 2);
  for (size_t n0 = 0; n0 < N; n0 += 64) {
    const size_t w = N - n0 < 64 ? N - n0 : 64;
    int8_t *dst = Bp + (n0 / 64) * Kp * 64;
    for (size_t k = 0; k < Kp; ++k, dst += 64) {
      // zero the 64-byte row, then load the valid lanes with tail-undisturbed
      asm volatile(
          "vsetvli zero, %[v64], e8, m4, ta, ma\n"
          "vmv.v.i v0, 0\n" ::[v64] "r"(64)
          : LZ_VCLOB);
      if (k < K)
        asm volatile(
            "vsetvli zero, %[w], e8, m4, tu, ma\n"
            "vle8.v v0, (%[src])\n" ::[w] "r"(w),
            [src] "r"(B + k * N + n0)
            : LZ_VCLOB, "memory");
      asm volatile(
          "vsetvli zero, %[v64], e8, m4, ta, ma\n"
          "vse8.v v0, (%[dst])\n" ::[v64] "r"(64),
          [dst] "r"(dst)
          : LZ_VCLOB, "memory");
    }
  }
}

// v4 layout (same as lz_pack_b): 32-column panels, k-rows of 32 bytes, K
// padded to a multiple of 4.
void lz_pack_b_vec(const int8_t *B, int8_t *Bp, size_t K, size_t N) {
  const size_t Kp = round_up(K, 4);
  for (size_t n0 = 0; n0 < N; n0 += 32) {
    const size_t w = N - n0 < 32 ? N - n0 : 32;
    int8_t *dst = Bp + (n0 / 32) * Kp * 32;
    for (size_t k = 0; k < Kp; ++k, dst += 32) {
      asm volatile(
          "vsetvli zero, %[v32], e8, m2, ta, ma\n"
          "vmv.v.i v0, 0\n" ::[v32] "r"(32)
          : LZ_VCLOB);
      if (k < K)
        asm volatile(
            "vsetvli zero, %[w], e8, m2, tu, ma\n"
            "vle8.v v0, (%[src])\n" ::[w] "r"(w),
            [src] "r"(B + k * N + n0)
            : LZ_VCLOB, "memory");
      asm volatile(
          "vsetvli zero, %[v32], e8, m2, ta, ma\n"
          "vse8.v v0, (%[dst])\n" ::[v32] "r"(32),
          [dst] "r"(dst)
          : LZ_VCLOB, "memory");
    }
  }
}

// Public entry: pick the tile by shape. N <= 32: 2x32 tile (v4), else 1x64
// tile (v3). Packing layout follows the choice.
size_t lz_gemm_packed_size(size_t K, size_t N) {
  return N <= 32 ? round_up(K, 4) * 32 + 64 : round_up(K, 2) * round_up(N, 64) + 128;
}
void lz_gemm_pack(const int8_t *B, int8_t *Bp, size_t K, size_t N) {
  if (N <= 32)
    lz_pack_b_vec(B, Bp, K, N);
  else
    lz_pack_b64_vec(B, Bp, K, N);
}
void lz_gemm(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
             int32_t *__restrict__ C, size_t M, size_t K, size_t N) {
  if (N <= 32) {
    lz_matmul_int8_v4(A, Bp, C, M, K, N);
  } else {
    const size_t Kp = round_up(K, 2);
    for (size_t n0 = 0; n0 < N; n0 += 64) {
      const size_t vl = N - n0 < 64 ? N - n0 : 64;
      const int8_t *panel = Bp + (n0 / 64) * Kp * 64;
      for (size_t m = 0; m < M; ++m) tile_1x64(A + m * K, panel, C + m * N + n0, K, vl);
    }
  }
}

}  // extern "C"
