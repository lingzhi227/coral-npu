// VME microbenchmarks: throughput and latency of vtmms (int8 tile matmul,
// 1024 MACs each with tk=4), and the cost of feeding it from DTCM.
// Also a correctness check of one 16x16x4 product against the harness.
#include <stdint.h>

#include "lz/zvt.h"
#include "sw/utils/utils.h"

extern "C" {
uint32_t results[64] __attribute__((aligned(16), section(".data")));
int8_t buf[8192] __attribute__((aligned(16), section(".data")));
// correctness: A rows (4 x 16, k-major), B rows (4 x 16), C out 16x16 int32
int8_t chk_a[64] __attribute__((aligned(16), section(".data")));
int8_t chk_b[64] __attribute__((aligned(16), section(".data")));
int32_t chk_c[256] __attribute__((aligned(16), section(".data")));
int32_t chk_c_hi[256] __attribute__((aligned(16), section(".data")));
uint32_t trap_cause __attribute__((section(".data"))) = 0;
uint32_t trap_pc __attribute__((section(".data"))) = 0;
uint32_t trap_val __attribute__((section(".data"))) = 0;
uint32_t progress __attribute__((section(".data"))) = 0;
}

__attribute__((interrupt)) void lz_trap(void) {
  asm volatile("csrr %0, mcause\n csrr %1, mepc\n csrr %2, mtval"
               : "=r"(trap_cause), "=r"(trap_pc), "=r"(trap_val));
  asm volatile(".word 0x08000073");  // mpause: halt
}

#define W(x) ".word " #x "\n"
#define STR2(x) #x
#define STR(x) STR2(x)

#define VCLOB                                                                 \
  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",   \
      "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",   \
      "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",   \
      "vl", "vtype"

// Drain: read back one tile row (forces the matrix unit to finish).
static inline void drain() {
  zvt_config_moves();
  register uint32_t a0 asm("a0") = ZvtTss(12, 0);
  asm volatile(".word %0\n vmv.x.s t0, v4\n fence\n" ::"i"(
                   kZvtMvVT),
               "r"(a0)
               : "t0", "v4", "v5", "v6", "v7", "memory");
  for (uint32_t t = 0; t < 12; t += 4) {
    register uint32_t b0 asm("a0") = ZvtTss(t, 0);
    asm volatile(".word %0\n vmv.x.s t0, v4\n" ::"i"(kZvtMvVT), "r"(b0)
                 : "t0", "v4", "v5", "v6", "v7", "memory");
  }
}

static inline void load_operands() {
  zvt_config_int8(4);
  asm volatile(
      "vle8.v v8, (%0)\n vle8.v v10, (%0)\n vle8.v v12, (%0)\n vle8.v v14, (%0)\n"
      "vle8.v v16, (%0)\n vle8.v v18, (%0)\n vle8.v v20, (%0)\n vle8.v v22, (%0)\n" ::"r"(buf)
      : VCLOB, "memory");
}

#define MMS(t) ".word " STR(ZVT_MMS_##t) "\n"
// Precomputed words for tiles 0..15 with A=v8, B=v16.
enum : uint32_t {
  ZVT_MMS_0 = ZvtMms(0, 8, 16), ZVT_MMS_1 = ZvtMms(1, 8, 16), ZVT_MMS_2 = ZvtMms(2, 8, 16),
  ZVT_MMS_3 = ZvtMms(3, 8, 16), ZVT_MMS_4 = ZvtMms(4, 8, 16), ZVT_MMS_5 = ZvtMms(5, 8, 16),
  ZVT_MMS_6 = ZvtMms(6, 8, 16), ZVT_MMS_7 = ZvtMms(7, 8, 16), ZVT_MMS_8 = ZvtMms(8, 8, 16),
  ZVT_MMS_9 = ZvtMms(9, 8, 16), ZVT_MMS_10 = ZvtMms(10, 8, 16), ZVT_MMS_11 = ZvtMms(11, 8, 16),
  ZVT_MMS_12 = ZvtMms(12, 8, 16), ZVT_MMS_13 = ZvtMms(13, 8, 16), ZVT_MMS_14 = ZvtMms(14, 8, 16),
  ZVT_MMS_15 = ZvtMms(15, 8, 16),
};

// int32 accumulators exist only at tiles 0, 4, 8, 12 (a 16x16 int32 tile
// spans 4 tile registers); other indices are illegal (run 18: mcause 2).
// 0. 16 vtmms round-robin on the 4 accumulator tiles.
static uint32_t b_mms_4tiles(int iters) {
  load_operands();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile(".rept 4\n.word %0\n.word %1\n.word %2\n.word %3\n.endr\n" ::"i"(ZvtMms(0, 8, 16)),
                 "i"(ZvtMms(4, 8, 16)), "i"(ZvtMms(8, 8, 16)), "i"(ZvtMms(12, 8, 16))
                 : "memory");
  drain();
  return (uint32_t)(mcycle_read() - t0);
}

// 1. 16 vtmms on tile 0 (accumulate chain).
static uint32_t b_mms_1tile(int iters) {
  load_operands();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile(".rept 16\n.word %0\n.endr\n" ::"i"(ZvtMms(0, 8, 16)) : "memory");
  drain();
  return (uint32_t)(mcycle_read() - t0);
}

// 2. 16 vtmms alternating 2 tiles.
static uint32_t b_mms_2tiles(int iters) {
  load_operands();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile(".rept 8\n.word %0\n.word %1\n.endr\n" ::"i"(ZvtMms(0, 8, 16)),
                 "i"(ZvtMms(4, 8, 16))
                 : "memory");
  drain();
  return (uint32_t)(mcycle_read() - t0);
}

// 3. 2x2 micro-kernel step: two vl8re8 (A pair in v8-v15, B pair in v16-v23)
//    then 4 vtmms: A0=v8,A1=v9 x B0=v16,B1=v17. 4096 MACs.
static uint32_t b_step_2x2(int iters) {
  load_operands();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile("vl8re8.v v8, (%[p])\n vl8re8.v v16, (%[q])\n"
                 ".word %0\n.word %1\n.word %2\n.word %3\n" ::"i"(ZvtMms(0, 8, 16)),
                 "i"(ZvtMms(4, 8, 17)), "i"(ZvtMms(8, 9, 16)), "i"(ZvtMms(12, 9, 17)),
                 [p] "r"(buf), [q] "r"(buf + 1024)
                 : VCLOB, "memory");
  drain();
  return (uint32_t)(mcycle_read() - t0);
}

// 4. same step with double-buffered operands: v0-v7/v16-v23 and v8-v15/v24-v31
//    alternate, so the next loads do not wait for the current vtmms. 8192 MACs.
static uint32_t b_step_2x2_db(int iters) {
  load_operands();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile("vl8re8.v v0, (%[p])\n vl8re8.v v16, (%[q])\n"
                 ".word %0\n.word %1\n.word %2\n.word %3\n"
                 "vl8re8.v v8, (%[p])\n vl8re8.v v24, (%[q])\n"
                 ".word %4\n.word %5\n.word %6\n.word %7\n" ::"i"(ZvtMms(0, 0, 16)),
                 "i"(ZvtMms(4, 0, 17)), "i"(ZvtMms(8, 1, 16)), "i"(ZvtMms(12, 1, 17)),
                 "i"(ZvtMms(0, 8, 24)), "i"(ZvtMms(4, 8, 25)), "i"(ZvtMms(8, 9, 24)),
                 "i"(ZvtMms(12, 9, 25)), [p] "r"(buf), [q] "r"(buf + 1024)
                 : VCLOB, "memory");
  drain();
  return (uint32_t)(mcycle_read() - t0);
}

// 5. readback of one tile with vtmv.v.t + vse32 (16 rows).
static uint32_t b_readback_mv(int iters) {
  zvt_config_moves();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i) {
    for (uint32_t r = 0; r < 16; ++r) {
      register uint32_t a0 asm("a0") = ZvtTss(0, r);
      asm volatile(".word %0\n vse32.v v4, (%1)\n" ::"i"(kZvtMvVT), "r"(buf + 64 * r), "r"(a0)
                   : "v4", "v5", "v6", "v7", "memory");
    }
  }
  asm volatile("fence" ::: "memory");
  return (uint32_t)(mcycle_read() - t0);
}

// 6. readback of one tile with vtse32 (tile row straight to memory, 16 rows).
static uint32_t b_readback_vtse(int iters) {
  zvt_config_moves();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i) {
    for (uint32_t r = 0; r < 16; ++r) {
      asm volatile(".insn r 0b0100111, 0b111, 0b0101001, zero, %0, %1\n" ::"r"(buf + 64 * r),
                   "r"(ZvtTss(0, r))
                   : "memory");
    }
  }
  asm volatile("fence" ::: "memory");
  return (uint32_t)(mcycle_read() - t0);
}

// Correctness: one 16x16x4 signed product into tile 3, A at v8 (rows 8,10,12,14)
// and B at v16; then the same with A at v9 / B at v17 ("half-hi" bases) into tile 5.
static void check_product() {
  zvt_config_moves();
  asm volatile(".word %0\n .word %1\n" ::"i"(ZvtZero(0)), "i"(ZvtZero(4)) : "memory");
  zvt_config_int8(4);
  asm volatile(
      "vle8.v v8, (%0)\n vle8.v v10, (%1)\n vle8.v v12, (%2)\n vle8.v v14, (%3)\n"
      "vle8.v v16, (%4)\n vle8.v v18, (%5)\n vle8.v v20, (%6)\n vle8.v v22, (%7)\n"
      "vle8.v v9, (%0)\n vle8.v v11, (%1)\n vle8.v v13, (%2)\n vle8.v v15, (%3)\n"
      "vle8.v v17, (%4)\n vle8.v v19, (%5)\n vle8.v v21, (%6)\n vle8.v v23, (%7)\n"
      ".word %8\n .word %9\n" ::"r"(chk_a),
      "r"(chk_a + 16), "r"(chk_a + 32), "r"(chk_a + 48), "r"(chk_b), "r"(chk_b + 16),
      "r"(chk_b + 32), "r"(chk_b + 48), "i"(ZvtMms(0, 8, 16)), "i"(ZvtMms(4, 9, 17))
      : VCLOB, "memory");
  zvt_config_moves();
  for (uint32_t r = 0; r < 16; ++r) {
    register uint32_t a0 asm("a0") = ZvtTss(0, r);
    asm volatile(".word %0\n vse32.v v4, (%1)\n" ::"i"(kZvtMvVT), "r"(chk_c + 16 * r), "r"(a0)
                 : "v4", "v5", "v6", "v7", "memory");
    register uint32_t b0 asm("a0") = ZvtTss(4, r);
    asm volatile(".word %0\n vse32.v v4, (%1)\n" ::"i"(kZvtMvVT), "r"(chk_c_hi + 16 * r), "r"(b0)
                 : "v4", "v5", "v6", "v7", "memory");
  }
}

// 7. software pipelined: loads for the other buffer are issued before the
//    vtmms of this buffer (whose operands were loaded one step earlier).
//    2 steps per iteration, 8192 MACs.
static uint32_t b_step_pipe(int iters) {
  load_operands();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile("vl8re8.v v8, (%[p])\n vl8re8.v v24, (%[q])\n"
                 ".word %0\n.word %1\n.word %2\n.word %3\n"
                 "vl8re8.v v0, (%[p])\n vl8re8.v v16, (%[q])\n"
                 ".word %4\n.word %5\n.word %6\n.word %7\n" ::"i"(ZvtMms(0, 0, 16)),
                 "i"(ZvtMms(4, 0, 17)), "i"(ZvtMms(8, 1, 16)), "i"(ZvtMms(12, 1, 17)),
                 "i"(ZvtMms(0, 8, 24)), "i"(ZvtMms(4, 8, 25)), "i"(ZvtMms(8, 9, 24)),
                 "i"(ZvtMms(12, 9, 25)), [p] "r"(buf), [q] "r"(buf + 1024)
                 : VCLOB, "memory");
  drain();
  return (uint32_t)(mcycle_read() - t0);
}

// 8. pipelined and interleaved: one load, two vtmms, one load, two vtmms.
static uint32_t b_step_pipe_inter(int iters) {
  load_operands();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile("vl8re8.v v8, (%[p])\n .word %0\n.word %1\n"
                 "vl8re8.v v24, (%[q])\n .word %2\n.word %3\n"
                 "vl8re8.v v0, (%[p])\n .word %4\n.word %5\n"
                 "vl8re8.v v16, (%[q])\n .word %6\n.word %7\n" ::"i"(ZvtMms(0, 0, 16)),
                 "i"(ZvtMms(4, 0, 17)), "i"(ZvtMms(8, 1, 16)), "i"(ZvtMms(12, 1, 17)),
                 "i"(ZvtMms(0, 8, 24)), "i"(ZvtMms(4, 8, 25)), "i"(ZvtMms(8, 9, 24)),
                 "i"(ZvtMms(12, 9, 25)), [p] "r"(buf), [q] "r"(buf + 1024)
                 : VCLOB, "memory");
  drain();
  return (uint32_t)(mcycle_read() - t0);
}

// 9. loads only: 4 x vl8re8 (512 bytes), the LSU limit for 2 steps.
static uint32_t b_loads_only(int iters) {
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile("vl8re8.v v8, (%[p])\n vl8re8.v v24, (%[q])\n"
                 "vl8re8.v v0, (%[p])\n vl8re8.v v16, (%[q])\n" ::[p] "r"(buf),
                 [q] "r"(buf + 1024)
                 : VCLOB, "memory");
  asm volatile("vsetvli zero, zero, e8, m1, ta, ma\n vmv.x.s t0, v16\n fence" ::: "t0", "memory");
  return (uint32_t)(mcycle_read() - t0);
}

// 10. pipelined with m4 loads (A: 2 x vl4re8, B: 2 x vl4re8 per step).
static uint32_t b_step_pipe_m4(int iters) {
  load_operands();
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile("vl4re8.v v8, (%[p])\n vl4re8.v v12, (%[p])\n"
                 "vl4re8.v v24, (%[q])\n vl4re8.v v28, (%[q])\n"
                 ".word %0\n.word %1\n.word %2\n.word %3\n"
                 "vl4re8.v v0, (%[p])\n vl4re8.v v4, (%[p])\n"
                 "vl4re8.v v16, (%[q])\n vl4re8.v v20, (%[q])\n"
                 ".word %4\n.word %5\n.word %6\n.word %7\n" ::"i"(ZvtMms(0, 0, 16)),
                 "i"(ZvtMms(4, 0, 17)), "i"(ZvtMms(8, 1, 16)), "i"(ZvtMms(12, 1, 17)),
                 "i"(ZvtMms(0, 8, 24)), "i"(ZvtMms(4, 8, 25)), "i"(ZvtMms(8, 9, 24)),
                 "i"(ZvtMms(12, 9, 25)), [p] "r"(buf), [q] "r"(buf + 1024)
                 : VCLOB, "memory");
  drain();
  return (uint32_t)(mcycle_read() - t0);
}

typedef uint32_t (*bm_fn)(int);
static const bm_fn kBench[] = {b_mms_4tiles, b_mms_1tile,   b_mms_2tiles,  b_step_2x2,
                               b_step_2x2_db, b_readback_mv, b_readback_vtse,
                               b_step_pipe,   b_step_pipe_inter, b_loads_only, b_step_pipe_m4};

int main() {
  asm volatile("csrw mtvec, %0" ::"r"((uint32_t)(&lz_trap)));
  progress = 1;
  check_product();
  progress = 2;
  const int n = sizeof(kBench) / sizeof(kBench[0]);
  for (int b = 0; b < n; ++b) {
    kBench[b](2);
    results[2 * b] = kBench[b](16);
    results[2 * b + 1] = kBench[b](32);
    progress = 10 + b;
  }
  return 0;
}
