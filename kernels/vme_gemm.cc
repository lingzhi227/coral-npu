// int8 GEMM on the Coral NPU matrix engine (VME / Zvt), exact int32 output.
// C[M x N] = A[M x K] * B[K x N], all row-major, any M, N, K.
//
// Measured on the RTL model (docs/log.md, runs 18-20):
//  - vtmms (16x16x4 int8 -> int32 tile) issues every 4 cycles: 256 MAC/cycle.
//  - int32 accumulators exist only at tiles 0, 4, 8, 12.
//  - a vl8re8 load (128 B) costs 10 cycles; the best reuse with 4 tiles is a
//    2x2 tile block (32x32 of C), which needs 256 B per 4096 MACs, so the
//    kernel is load-bound at 204.8 MAC/cycle when loads are pipelined.
//
// Layout: both operands k-major in 32-wide panels, 4 k-rows per step:
//  - At panel (32 rows of A): for each k, A[m0..m0+31][k] (32 bytes)
//  - B panel (32 columns of B): for each k, B[k][n0..n0+31] (32 bytes)
// A step (4 k) is 128 contiguous bytes; one vl8re8 puts k-row j of the low
// 16 m in v(2j) and of the high 16 m in v(2j+1), which is exactly the vtmms
// operand layout with bases v and v+1.
#include <stddef.h>
#include <stdint.h>

#include "lz/zvt.h"

static inline size_t rup(size_t x, size_t m) { return (x + m - 1) / m * m; }

extern "C" {

// K is padded to a multiple of 8 (two steps per loop iteration); one extra
// step of slack at the end of each buffer for the pipelined over-read.
size_t vme_packed_a_size(size_t M, size_t K) { return rup(M, 32) * rup(K, 8) + 128; }
size_t vme_packed_b_size(size_t K, size_t N) { return rup(N, 32) * rup(K, 8) + 128; }

// At: transpose A into k-major 32-row panels (zero padded).
void vme_pack_a(const int8_t *A, int8_t *At, size_t M, size_t K) {
  const size_t Kp = rup(K, 8);
  for (size_t m0 = 0; m0 < M; m0 += 32) {
    int8_t *panel = At + (m0 / 32) * Kp * 32;
    for (size_t k = 0; k < Kp; ++k) {
      for (size_t j = 0; j < 32; ++j) {
        panel[k * 32 + j] = (k < K && m0 + j < M) ? A[(m0 + j) * K + k] : 0;
      }
    }
  }
}

// B: 32-column panels, k-rows of 32 bytes (zero padded). Vectorized copy.
void vme_pack_b(const int8_t *B, int8_t *Bp, size_t K, size_t N) {
  const size_t Kp = rup(K, 8);
  for (size_t n0 = 0; n0 < N; n0 += 32) {
    const size_t w = N - n0 < 32 ? N - n0 : 32;
    int8_t *dst = Bp + (n0 / 32) * Kp * 32;
    for (size_t k = 0; k < Kp; ++k, dst += 32) {
      asm volatile("vsetvli zero, %0, e8, m2, ta, ma\n vmv.v.i v8, 0\n" ::"r"(32)
                   : "v8", "v9", "vl", "vtype");
      if (k < K)
        asm volatile("vsetvli zero, %0, e8, m2, tu, ma\n vle8.v v8, (%1)\n" ::"r"(w),
                     "r"(B + k * N + n0)
                     : "v8", "v9", "vl", "vtype", "memory");
      asm volatile("vsetvli zero, %0, e8, m2, ta, ma\n vse8.v v8, (%1)\n" ::"r"(32), "r"(dst)
                   : "v8", "v9", "vl", "vtype", "memory");
    }
  }
}

}  // extern "C"

#define VCLOB                                                                 \
  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",   \
      "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",   \
      "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",   \
      "vl", "vtype"

// Tile (t) row (r) of the 32x32 block -> C row, `cols` valid columns.
static inline void store_tile_rows(uint32_t tile, int32_t *c, size_t ldc, size_t rows) {
  for (size_t r = 0; r < rows; ++r) {
    asm volatile(".insn r 0b0100111, 0b111, 0b0101001, zero, %0, %1\n" ::"r"(c + r * ldc),
                 "r"(ZvtTss(tile, r))
                 : "memory");
  }
}

// One 32x32 block of C over all K.
static void block_32x32(const int8_t *pa, const int8_t *pb, size_t steps, int32_t *C, size_t ldc,
                        size_t rows, size_t cols) {
  // Zero the 4 accumulator tiles (tile-move configuration), then int8 config.
  zvt_config_moves();
  asm volatile(".word %0\n.word %1\n.word %2\n.word %3\n" ::"i"(ZvtZero(0)), "i"(ZvtZero(4)),
               "i"(ZvtZero(8)), "i"(ZvtZero(12))
               : "memory");
  zvt_config_int8(4);
  size_t iters = steps / 2;  // steps is even (K padded to 8)
  asm volatile(
      "vl8re8.v v0, (%[pa])\n"
      "vl8re8.v v16, (%[pb])\n"
      "addi %[pa], %[pa], 128\n"
      "addi %[pb], %[pb], 128\n"
      "1:\n"
      "vl8re8.v v8, (%[pa])\n"
      "vl8re8.v v24, (%[pb])\n"
      "addi %[pa], %[pa], 128\n"
      "addi %[pb], %[pb], 128\n"
      ".word %[m00]\n.word %[m01]\n.word %[m02]\n.word %[m03]\n"
      "vl8re8.v v0, (%[pa])\n"
      "vl8re8.v v16, (%[pb])\n"
      "addi %[pa], %[pa], 128\n"
      "addi %[pb], %[pb], 128\n"
      ".word %[m10]\n.word %[m11]\n.word %[m12]\n.word %[m13]\n"
      "addi %[n], %[n], -1\n"
      "bnez %[n], 1b\n"
      : [pa] "+r"(pa), [pb] "+r"(pb), [n] "+r"(iters)
      : [m00] "i"(ZvtMms(0, 0, 16)), [m01] "i"(ZvtMms(4, 0, 17)), [m02] "i"(ZvtMms(8, 1, 16)),
        [m03] "i"(ZvtMms(12, 1, 17)), [m10] "i"(ZvtMms(0, 8, 24)), [m11] "i"(ZvtMms(4, 8, 25)),
        [m12] "i"(ZvtMms(8, 9, 24)), [m13] "i"(ZvtMms(12, 9, 25))
      : VCLOB, "memory");
  // Store: tiles 0 (rows 0-15, cols 0-15), 4 (rows 0-15, cols 16-31),
  //        8 (rows 16-31, cols 0-15), 12 (rows 16-31, cols 16-31).
  zvt_config_moves();
  const size_t r0 = rows < 16 ? rows : 16, r1 = rows > 16 ? rows - 16 : 0;
  const size_t c0 = cols < 16 ? cols : 16, c1 = cols > 16 ? cols - 16 : 0;
  asm volatile(".insn r 0b1010111, 0b111, 0b1000100, x0, %0, x0\n" ::"r"(c0) : "vl", "memory");
  store_tile_rows(0, C, ldc, r0);
  store_tile_rows(8, C + 16 * ldc, ldc, r1);
  if (c1) {
    asm volatile(".insn r 0b1010111, 0b111, 0b1000100, x0, %0, x0\n" ::"r"(c1) : "vl", "memory");
    store_tile_rows(4, C + 16, ldc, r0);
    store_tile_rows(12, C + 16 * ldc + 16, ldc, r1);
  }
}

extern "C" {

void vme_gemm(const int8_t *At, const int8_t *Bp, int32_t *C, size_t M, size_t K, size_t N) {
  const size_t Kp = rup(K, 8), steps = Kp / 4;
  for (size_t m0 = 0; m0 < M; m0 += 32) {
    const int8_t *pa = At + (m0 / 32) * Kp * 32;
    const size_t rows = M - m0 < 32 ? M - m0 : 32;
    for (size_t n0 = 0; n0 < N; n0 += 32) {
      const int8_t *pb = Bp + (n0 / 32) * Kp * 32;
      const size_t cols = N - n0 < 32 ? N - n0 : 32;
      block_32x32(pa, pb, steps, C + m0 * N + n0, N, rows, cols);
    }
  }
  asm volatile("fence" ::: "memory");  // all tile stores done before the caller reads time
}

}  // extern "C"


// Load rows [m0, m0+16) of A (only rows < M), columns [k0, k0+16), into int8
// tile 0 (row access). Rows >= M and columns >= K hold stale data: they only
// reach C rows that are never stored, or meet B rows that are zero (B is
// zero padded past K), so they cannot change the result. The last row of A
// is staged through a 16-byte buffer when the block runs past K, so A is
// never read past its end.
static int8_t g_row_tmp[16] __attribute__((aligned(16), section(".data")));
static inline void tile0_load_rows(const int8_t *A, size_t M, size_t K, size_t m0, size_t k0) {
  for (uint32_t r = 0; r < 16 && m0 + r < M; ++r) {
    const int8_t *src = A + (m0 + r) * K + k0;
    if (m0 + r == M - 1 && k0 + 16 > K) {
      for (size_t i = 0; i < 16; ++i) g_row_tmp[i] = (k0 + i < K) ? src[i] : 0;
      src = g_row_tmp;
    }
    asm volatile(".insn r 0b0000111, 0b111, 0b0001001, zero, %0, %1\n" ::"r"(src), "r"(r)
                 : "memory");
  }
}
static inline void tile_cfg_int8_moves() {
  asm volatile(ZVT_CONFIG_STR("%0", "%1", "%2", "%2")::"r"((16u << 10) | 3u), "r"(0xC0), "r"(16)
               : "vl", "vtype", "memory");
}

// A^T packing with the matrix engine's transpose path: load 16 rows of a
// 16x16 int8 block into tile 0 (vtle8, row access), store its 16 columns
// (vtse8, column access) into the k-major 32-row panel. All blocks, edges
// included, go through the tile (scalar packing was 35x slower, run 22).
extern "C" {

void vme_pack_a_tr(const int8_t *A, int8_t *At, size_t M, size_t K) {
  const size_t Kp = rup(K, 8);
  tile_cfg_int8_moves();
  for (size_t m0 = 0; m0 < M; m0 += 16) {
    int8_t *panel = At + (m0 / 32) * Kp * 32 + (m0 % 32);
    for (size_t k0 = 0; k0 < Kp; k0 += 16) {
      tile0_load_rows(A, M, K, m0, k0);
      const size_t nc = Kp - k0 < 16 ? Kp - k0 : 16;
      for (uint32_t c = 0; c < nc; ++c)
        asm volatile(".insn r 0b0100111, 0b111, 0b0001001, zero, %0, %1\n" ::"r"(
                         panel + (k0 + c) * 32),
                     "r"((1u << 24) | c)
                     : "memory");
    }
  }
}

}  // extern "C"

// ---------------------------------------------------------------------------
// Small-M path (M <= 16): one 16x64 block of C per pass, tiles 0/4/8/12 along
// N, so all 16 PE rows do useful work (the 32x32 path wastes half for M=16).
// A16 layout: one 128-byte chunk holds two k-steps (8 k x 16 m): 32-byte row
// j = [A^T[4s+j] (16 m) | A^T[4s+4+j] (16 m)], so one vl8re8 gives step s at
// base v0 (even rows) and step s+1 at base v1 (odd rows).
// B: the usual 32-wide panels; panels p and p+1 give the 4 n-blocks.
// Per 2 steps: 1 A load + 4 B loads (640 B for 8192 MACs): load bound about
// 164 MAC/cycle. B groups rotate through 3 buffers (v8, v16, v24).
#define MMSW(T, A, B)                                                          \
  ".word (0x3C<<26)|(1<<25)|((" #A ")<<20)|((" #B ")<<15)|((((" #T ")<<1)|1)<<7)|0x77\n"

// One body = 2 k-steps. On entry: A pair in v0-v7, step-s groups in P (panel
// p) and Q (panel p+1). On exit the next pair is in v0-v7, step-(s+2) groups
// in Q and R: the next body uses (Q, R, P).
#define SBODY(P, Q, R)                                                 \
  "vl8re8.v v" #R ", (%[pb0])\n addi %[pb0], %[pb0], 128\n"            \
  MMSW(0, 0, P) MMSW(4, 0, P + 1) MMSW(8, 0, Q) MMSW(12, 0, Q + 1)      \
  "vl8re8.v v" #P ", (%[pb1])\n addi %[pb1], %[pb1], 128\n"            \
  MMSW(0, 1, R) MMSW(4, 1, R + 1) MMSW(8, 1, P) MMSW(12, 1, P + 1)      \
  "vl8re8.v v0, (%[pa])\n addi %[pa], %[pa], 128\n"                    \
  "vl8re8.v v" #Q ", (%[pb0])\n addi %[pb0], %[pb0], 128\n"            \
  "vl8re8.v v" #R ", (%[pb1])\n addi %[pb1], %[pb1], 128\n"

static int8_t g_zero_panel[512 * 32 + 512] __attribute__((aligned(16), section(".data"))) = {0};

static void block_16x64(const int8_t *pa, const int8_t *pb0, const int8_t *pb1, size_t steps,
                        int32_t *C, size_t ldc, size_t rows, size_t cols) {
  zvt_config_moves();
  asm volatile(".word %0\n.word %1\n.word %2\n.word %3\n" ::"i"(ZvtZero(0)), "i"(ZvtZero(4)),
               "i"(ZvtZero(8)), "i"(ZvtZero(12))
               : "memory");
  zvt_config_int8(4);
  size_t bodies = steps / 2, triples = bodies / 3, rem = bodies % 3;
  asm volatile(
      "vl8re8.v v0, (%[pa])\n addi %[pa], %[pa], 128\n"
      "vl8re8.v v8, (%[pb0])\n addi %[pb0], %[pb0], 128\n"
      "vl8re8.v v16, (%[pb1])\n addi %[pb1], %[pb1], 128\n"
      "beqz %[t], 2f\n"
      "1:\n" SBODY(8, 16, 24) SBODY(16, 24, 8) SBODY(24, 8, 16)
      "addi %[t], %[t], -1\n"
      "bnez %[t], 1b\n"
      "2:\n"
      "beqz %[r], 3f\n" SBODY(8, 16, 24)
      "addi %[r], %[r], -1\n"
      "beqz %[r], 3f\n" SBODY(16, 24, 8)
      "3:\n"
      : [pa] "+r"(pa), [pb0] "+r"(pb0), [pb1] "+r"(pb1), [t] "+r"(triples), [r] "+r"(rem)
      :
      : VCLOB, "memory");
  zvt_config_moves();
  for (uint32_t t = 0; t < 4; ++t) {
    const size_t c0 = 16 * t;
    if (c0 >= cols) break;
    const size_t w = cols - c0 < 16 ? cols - c0 : 16;
    asm volatile(".insn r 0b1010111, 0b111, 0b1000100, x0, %0, x0\n" ::"r"(w) : "vl", "memory");
    store_tile_rows(4 * t, C + c0, ldc, rows);
  }
}

extern "C" {

size_t vme_packed_a16_size(size_t K) { return rup(K, 8) * 16 + 256; }

static inline size_t a16_off(size_t k) { return (k / 8) * 128 + (k % 4) * 32 + ((k / 4) % 2) * 16; }

// Pack A (M <= 16 rows) into the A16 layout with the tile transpose.
void vme_pack_a16(const int8_t *A, int8_t *A16, size_t M, size_t K) {
  const size_t Kp = rup(K, 8);
  tile_cfg_int8_moves();
  for (size_t k0 = 0; k0 < Kp; k0 += 16) {
    tile0_load_rows(A, M, K, 0, k0);
    const size_t nc = Kp - k0 < 16 ? Kp - k0 : 16;
    for (uint32_t c = 0; c < nc; ++c)
      asm volatile(".insn r 0b0100111, 0b111, 0b0001001, zero, %0, %1\n" ::"r"(
                       A16 + a16_off(k0 + c)),
                   "r"((1u << 24) | c)
                   : "memory");
  }
}

// C = A * B for M <= 16; A packed by vme_pack_a16, B by vme_pack_b.
void vme_gemm_small(const int8_t *A16, const int8_t *Bp, int32_t *C, size_t M, size_t K,
                    size_t N) {
  const size_t Kp = rup(K, 8), steps = Kp / 4, npan = (N + 31) / 32;
  for (size_t n0 = 0; n0 < N; n0 += 64) {
    const size_t p = n0 / 32;
    const int8_t *pb0 = Bp + p * Kp * 32;
    const int8_t *pb1 = (p + 1 < npan) ? Bp + (p + 1) * Kp * 32 : g_zero_panel;
    const size_t cols = N - n0 < 64 ? N - n0 : 64;
    block_16x64(A16, pb0, pb1, steps, C + n0, N, M, cols);
  }
  asm volatile("fence" ::: "memory");
}

}  // extern "C"
