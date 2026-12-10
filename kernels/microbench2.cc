// Microbenchmarks, round 2: cost of vsetvli, dependency chains, and the
// vector load path. Same method as microbench.cc (two iteration counts,
// difference cancels the fixed cost).
#include <riscv_vector.h>
#include <stdint.h>

#include "sw/utils/utils.h"

extern "C" {
uint32_t results[64] __attribute__((aligned(16), section(".data")));
int8_t buf[8192] __attribute__((aligned(16), section(".data")));
int32_t obuf[2048] __attribute__((aligned(16), section(".data")));
}

#define DRAIN()                                                        \
  asm volatile("vsetvli zero, zero, e32, m1, ta, ma\n"                 \
               "vmv.x.s t0, v8\n vmv.x.s t0, v12\n vmv.x.s t0, v16\n"  \
               "vmv.x.s t0, v20\n vmv.x.s t0, v24\n vmv.x.s t0, v28\n" \
               "fence\n" ::                                            \
                   : "t0", "memory")

#define VCLOB                                                                 \
  "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",  \
      "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",   \
      "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "vl",    \
      "vtype"

#define BENCH(NAME, SETUP, BODY, ...)                    \
  static uint32_t NAME(int iters) {                      \
    uint64_t t0 = mcycle_read();                         \
    SETUP;                                               \
    for (int i = 0; i < iters; ++i)                      \
      asm volatile(BODY ::__VA_ARGS__ : VCLOB, "memory"); \
    DRAIN();                                             \
    return (uint32_t)(mcycle_read() - t0);               \
  }

#define NOSETUP (void)0
#define SET(VL, E, M) \
  asm volatile("vsetvli zero, %0, " E ", " M ", ta, ma" ::"r"(VL) : "vl", "vtype")

// 0. Our 4x16 k-pair compute only (no loads): 32 uops, 2 vsetvli. 128 MACs.
BENCH(b_tile4_noload, NOSETUP,
      "vsetvli zero, %[vl], e8, m1, ta, ma\n"
      "vwmul.vx v24, v1, %[s]\n vwmul.vx v26, v1, %[s]\n"
      "vwmul.vx v28, v1, %[s]\n vwmul.vx v30, v1, %[s]\n"
      "vwmacc.vx v24, %[s], v2\n vwmacc.vx v26, %[s], v2\n"
      "vwmacc.vx v28, %[s], v2\n vwmacc.vx v30, %[s], v2\n"
      "vsetvli zero, %[vl], e16, m2, ta, ma\n"
      "vwadd.wv v8, v8, v24\n vwadd.wv v12, v12, v26\n"
      "vwadd.wv v16, v16, v28\n vwadd.wv v20, v20, v30\n",
      [s] "r"(3), [vl] "r"(16))

// 1. Same 32 uops, but the e16 vsetvli replaced by nothing: all ops at e8
//    (vwadd.wv at e8 is a different op, same uop count). Shows vsetvli cost.
BENCH(b_tile4_novset, SET(16, "e8", "m1"),
      "vwmul.vx v24, v1, %[s]\n vwmul.vx v26, v1, %[s]\n"
      "vwmul.vx v28, v1, %[s]\n vwmul.vx v30, v1, %[s]\n"
      "vwmacc.vx v24, %[s], v2\n vwmacc.vx v26, %[s], v2\n"
      "vwmacc.vx v28, %[s], v2\n vwmacc.vx v30, %[s], v2\n"
      "vwadd.wv v8, v8, v24\n vwadd.wv v10, v10, v25\n"
      "vwadd.wv v12, v12, v26\n vwadd.wv v14, v14, v27\n"
      "vwadd.wv v16, v16, v28\n vwadd.wv v18, v18, v29\n"
      "vwadd.wv v20, v20, v30\n vwadd.wv v22, v22, v31\n",
      [s] "r"(3))

// 2. Compute only with 4 vsetvli per body (twice the switches of 0).
BENCH(b_tile4_4vset, NOSETUP,
      "vsetvli zero, %[vl], e8, m1, ta, ma\n"
      "vwmul.vx v24, v1, %[s]\n vwmul.vx v26, v1, %[s]\n"
      "vwmul.vx v28, v1, %[s]\n vwmul.vx v30, v1, %[s]\n"
      "vsetvli zero, %[vl], e8, m1, ta, ma\n"
      "vwmacc.vx v24, %[s], v2\n vwmacc.vx v26, %[s], v2\n"
      "vwmacc.vx v28, %[s], v2\n vwmacc.vx v30, %[s], v2\n"
      "vsetvli zero, %[vl], e16, m2, ta, ma\n"
      "vwadd.wv v8, v8, v24\n vwadd.wv v12, v12, v26\n"
      "vsetvli zero, %[vl], e16, m2, ta, ma\n"
      "vwadd.wv v16, v16, v28\n vwadd.wv v20, v20, v30\n",
      [s] "r"(3), [vl] "r"(16))

// 3. vle8 m1 x16, same address: 16 uops.
BENCH(b_vle8_m1_same, SET(16, "e8", "m1"),
      "vle8.v v8, (%[p])\n vle8.v v9, (%[p])\n vle8.v v10, (%[p])\n vle8.v v11, (%[p])\n"
      "vle8.v v12, (%[p])\n vle8.v v13, (%[p])\n vle8.v v14, (%[p])\n vle8.v v15, (%[p])\n"
      "vle8.v v16, (%[p])\n vle8.v v17, (%[p])\n vle8.v v18, (%[p])\n vle8.v v19, (%[p])\n"
      "vle8.v v20, (%[p])\n vle8.v v21, (%[p])\n vle8.v v22, (%[p])\n vle8.v v23, (%[p])\n",
      [p] "r"(buf))

// 4. vle8 m1 x16, consecutive 16-byte addresses: 16 uops.
BENCH(b_vle8_m1_seq, SET(16, "e8", "m1"),
      "vle8.v v8, (%[p])\n addi t1, %[p], 16\n vle8.v v9, (t1)\n addi t1, %[p], 32\n"
      "vle8.v v10, (t1)\n addi t1, %[p], 48\n vle8.v v11, (t1)\n addi t1, %[p], 64\n"
      "vle8.v v12, (t1)\n addi t1, %[p], 80\n vle8.v v13, (t1)\n addi t1, %[p], 96\n"
      "vle8.v v14, (t1)\n addi t1, %[p], 112\n vle8.v v15, (t1)\n addi t1, %[p], 128\n"
      "vle8.v v16, (t1)\n addi t1, %[p], 144\n vle8.v v17, (t1)\n addi t1, %[p], 160\n"
      "vle8.v v18, (t1)\n addi t1, %[p], 176\n vle8.v v19, (t1)\n addi t1, %[p], 192\n"
      "vle8.v v20, (t1)\n addi t1, %[p], 208\n vle8.v v21, (t1)\n addi t1, %[p], 224\n"
      "vle8.v v22, (t1)\n addi t1, %[p], 240\n vle8.v v23, (t1)\n",
      [p] "r"(buf))

// 5. vle8 m8 x2: 16 uops.
BENCH(b_vle8_m8, SET(128, "e8", "m8"),
      "vle8.v v8, (%[p])\n vle8.v v16, (%[p])\n", [p] "r"(buf))

// 6. vle32 m4 x4: 16 uops.
BENCH(b_vle32_m4, SET(16, "e32", "m4"),
      "vle32.v v8, (%[p])\n vle32.v v12, (%[p])\n vle32.v v16, (%[p])\n vle32.v v20, (%[p])\n",
      [p] "r"(buf))

// 7. Loads mixed with independent MAC work: 4 vle8 m1 + 8 vwmul e8m1 (16 MAC uops).
BENCH(b_load_plus_mac, SET(16, "e8", "m1"),
      "vle8.v v1, (%[p])\n vwmul.vx v8, v4, %[s]\n vwmul.vx v10, v4, %[s]\n"
      "vle8.v v2, (%[p])\n vwmul.vx v12, v4, %[s]\n vwmul.vx v14, v4, %[s]\n"
      "vle8.v v3, (%[p])\n vwmul.vx v16, v4, %[s]\n vwmul.vx v18, v4, %[s]\n"
      "vle8.v v5, (%[p])\n vwmul.vx v20, v4, %[s]\n vwmul.vx v22, v4, %[s]\n",
      [p] "r"(buf), [s] "r"(3))

// 8. vse32 m4 x4 stores: 16 uops.
BENCH(b_vse32_m4, SET(16, "e32", "m4"),
      "vse32.v v8, (%[p])\n vse32.v v12, (%[p])\n vse32.v v16, (%[p])\n vse32.v v20, (%[p])\n",
      [p] "r"(obuf))

// 9. Scalar lw x16 (A-side bundles).
BENCH(b_lw, NOSETUP,
      "lw t1, 0(%[p])\n lw t1, 4(%[p])\n lw t1, 8(%[p])\n lw t1, 12(%[p])\n"
      "lw t1, 16(%[p])\n lw t1, 20(%[p])\n lw t1, 24(%[p])\n lw t1, 28(%[p])\n"
      "lw t1, 32(%[p])\n lw t1, 36(%[p])\n lw t1, 40(%[p])\n lw t1, 44(%[p])\n"
      "lw t1, 48(%[p])\n lw t1, 52(%[p])\n lw t1, 56(%[p])\n lw t1, 60(%[p])\n",
      [p] "r"(buf))

// 10. Strided vector load vlse8 m1 x16 (stride 64): 16 uops of 16 elements.
BENCH(b_vlse8_m1, SET(16, "e8", "m1"),
      "vlse8.v v8, (%[p]), %[st]\n vlse8.v v9, (%[p]), %[st]\n vlse8.v v10, (%[p]), %[st]\n"
      "vlse8.v v11, (%[p]), %[st]\n vlse8.v v12, (%[p]), %[st]\n vlse8.v v13, (%[p]), %[st]\n"
      "vlse8.v v14, (%[p]), %[st]\n vlse8.v v15, (%[p]), %[st]\n",
      [p] "r"(buf), [st] "r"(64))

typedef uint32_t (*bm_fn)(int);
static const bm_fn kBench[] = {
    b_tile4_noload, b_tile4_novset, b_tile4_4vset, b_vle8_m1_same,
    b_vle8_m1_seq,  b_vle8_m8,      b_vle32_m4,    b_load_plus_mac,
    b_vse32_m4,     b_lw,           b_vlse8_m1};

int main() {
  const int n = sizeof(kBench) / sizeof(kBench[0]);
  for (int b = 0; b < n; ++b) {
    kBench[b](8);
    results[2 * b] = kBench[b](64);
    results[2 * b + 1] = kBench[b](128);
  }
  return 0;
}
