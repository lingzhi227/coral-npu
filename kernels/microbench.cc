// Microbenchmarks: steady-state throughput of the vector instructions an int8
// GEMM is built from. Each benchmark runs its body `iters` times; the runner
// measures two iteration counts and the test takes the difference, which
// cancels the fixed start/drain cost.
#include <riscv_vector.h>
#include <stdint.h>

#include "sw/utils/utils.h"

extern "C" {
uint32_t results[64] __attribute__((aligned(16), section(".data")));
int8_t buf[4096] __attribute__((aligned(16), section(".data")));
}

#define DRAIN()                                                       \
  asm volatile("vsetvli zero, zero, e32, m1, ta, ma\n"                \
               "vmv.x.s t0, v8\n vmv.x.s t0, v12\n vmv.x.s t0, v16\n" \
               "vmv.x.s t0, v20\n vmv.x.s t0, v24\n vmv.x.s t0, v28\n" \
               "fence\n" ::: "t0", "memory")

#define VCLOB "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12", "v13", \
              "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",  \
              "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",  \
              "vl", "vtype"

// 1. vwmul.vx e8m2 -> e16m4: 32 MACs, 4 uops per instruction. 4 per iter.
static uint32_t bm_vwmul_e8m2(int iters) {
  uint64_t t0 = mcycle_read();
  asm volatile("vsetvli zero, %0, e8, m2, ta, ma" ::"r"(32) : "vl", "vtype");
  for (int i = 0; i < iters; ++i)
    asm volatile("vwmul.vx v8, v4, %0\n vwmul.vx v12, v4, %0\n"
                 "vwmul.vx v16, v4, %0\n vwmul.vx v20, v4, %0\n" ::"r"(3) : VCLOB);
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

// 2. vwmacc.vx e8m2 -> e16m4: 32 MACs, 4 uops. 4 independent accumulators.
static uint32_t bm_vwmacc_e8m2(int iters) {
  uint64_t t0 = mcycle_read();
  asm volatile("vsetvli zero, %0, e8, m2, ta, ma" ::"r"(32) : "vl", "vtype");
  for (int i = 0; i < iters; ++i)
    asm volatile("vwmacc.vx v8, %0, v4\n vwmacc.vx v12, %0, v4\n"
                 "vwmacc.vx v16, %0, v4\n vwmacc.vx v20, %0, v4\n" ::"r"(3) : VCLOB);
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

// 3. vwadd.wv e16m2 -> e32m4 (ALU): 16 elements, 4 uops. 4 per iter.
static uint32_t bm_vwadd_e16m2(int iters) {
  uint64_t t0 = mcycle_read();
  asm volatile("vsetvli zero, %0, e16, m2, ta, ma" ::"r"(16) : "vl", "vtype");
  for (int i = 0; i < iters; ++i)
    asm volatile("vwadd.wv v8, v8, v4\n vwadd.wv v12, v12, v4\n"
                 "vwadd.wv v16, v16, v4\n vwadd.wv v20, v20, v4\n" ::: VCLOB);
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

// 4. vwmacc.vx e16m2 -> e32m4: 16 MACs, 4 uops (int32 accumulate directly).
static uint32_t bm_vwmacc_e16m2(int iters) {
  uint64_t t0 = mcycle_read();
  asm volatile("vsetvli zero, %0, e16, m2, ta, ma" ::"r"(16) : "vl", "vtype");
  for (int i = 0; i < iters; ++i)
    asm volatile("vwmacc.vx v8, %0, v4\n vwmacc.vx v12, %0, v4\n"
                 "vwmacc.vx v16, %0, v4\n vwmacc.vx v20, %0, v4\n" ::"r"(3) : VCLOB);
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

// 5. vmacc.vx e8m4 (non-widening): 64 MACs, 4 uops.
static uint32_t bm_vmacc_e8m4(int iters) {
  uint64_t t0 = mcycle_read();
  asm volatile("vsetvli zero, %0, e8, m4, ta, ma" ::"r"(64) : "vl", "vtype");
  for (int i = 0; i < iters; ++i)
    asm volatile("vmacc.vx v8, %0, v4\n vmacc.vx v12, %0, v4\n"
                 "vmacc.vx v16, %0, v4\n vmacc.vx v20, %0, v4\n" ::"r"(3) : VCLOB);
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

// 6. vle8.v m4 from DTCM: 64 bytes, 4 uops. 4 per iter.
static uint32_t bm_vle8_m4(int iters) {
  uint64_t t0 = mcycle_read();
  asm volatile("vsetvli zero, %0, e8, m4, ta, ma" ::"r"(64) : "vl", "vtype");
  for (int i = 0; i < iters; ++i)
    asm volatile("vle8.v v8, (%0)\n vle8.v v12, (%0)\n"
                 "vle8.v v16, (%0)\n vle8.v v20, (%0)\n" ::"r"(buf) : VCLOB);
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

// 7. Official GEMV inner body without loads: 2 k-steps x 64 lanes = 128 MACs.
static uint32_t bm_official_noload(int iters) {
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile(
        "vsetvli zero, %[vl], e8, m4, ta, ma\n"
        "vwmul.vx v8, v4, %[s]\n vwmacc.vx v8, %[s], v4\n"
        "vsetvli zero, %[vl2], e16, m4, ta, ma\n"
        "vwadd.wv v16, v16, v8\n vwadd.wv v24, v24, v12\n" ::[s] "r"(3),
        [vl] "r"(64), [vl2] "r"(32) : VCLOB);
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

// 8. Official GEMV inner body with its two row loads: 128 MACs.
static uint32_t bm_official_full(int iters) {
  uint64_t t0 = mcycle_read();
  for (int i = 0; i < iters; ++i)
    asm volatile(
        "vsetvli zero, %[vl], e8, m4, ta, ma\n"
        "vle8.v v4, (%[p])\n vwmul.vx v8, v4, %[s]\n"
        "vle8.v v4, (%[p])\n vwmacc.vx v8, %[s], v4\n"
        "vsetvli zero, %[vl2], e16, m4, ta, ma\n"
        "vwadd.wv v16, v16, v8\n vwadd.wv v24, v24, v12\n" ::[s] "r"(3),
        [vl] "r"(64), [vl2] "r"(32), [p] "r"(buf) : VCLOB);
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

typedef uint32_t (*bm_fn)(int);
static const bm_fn kBench[] = {bm_vwmul_e8m2,   bm_vwmacc_e8m2, bm_vwadd_e16m2,
                               bm_vwmacc_e16m2, bm_vmacc_e8m4,  bm_vle8_m4,
                               bm_official_noload, bm_official_full};

int main() {
  const int n = sizeof(kBench) / sizeof(kBench[0]);
  for (int b = 0; b < n; ++b) {
    kBench[b](8);  // warm the instruction fetch path
    results[2 * b]     = kBench[b](64);
    results[2 * b + 1] = kBench[b](128);
  }
  return 0;
}
