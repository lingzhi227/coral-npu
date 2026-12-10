// Microbenchmarks, round 4: compute schedules. Can the MAC (e8) and ALU (e16)
// phases overlap if the int16 -> int32 widen of k-pair j is issued after the
// multiplies of k-pair j+1 (software pipelining with two sets of temps)?
#include <riscv_vector.h>
#include <stdint.h>

#include "sw/utils/utils.h"

extern "C" {
uint32_t results[64] __attribute__((aligned(16), section(".data")));
}

#define DRAIN()                                                        \
  asm volatile("vsetvli zero, zero, e32, m1, ta, ma\n"                 \
               "vmv.x.s t0, v8\n vmv.x.s t0, v12\n vmv.x.s t0, v16\n"  \
               "vmv.x.s t0, v20\n vmv.x.s t0, v24\n vmv.x.s t0, v28\n" \
               "fence\n" ::                                            \
                   : "t0", "memory")

#define VCLOB                                                                 \
  "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",   \
      "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21",   \
      "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",   \
      "vl", "vtype"

#define BENCH(NAME, BODY, ...)                            \
  static uint32_t NAME(int iters) {                       \
    uint64_t t0 = mcycle_read();                          \
    asm volatile("vsetvli zero, %0, e8, m2, ta, ma" ::"r"(32) : "vl", "vtype"); \
    for (int i = 0; i < iters; ++i)                       \
      asm volatile(BODY ::__VA_ARGS__ : VCLOB, "memory"); \
    DRAIN();                                              \
    return (uint32_t)(mcycle_read() - t0);                \
  }

// 0. Baseline: 2x32 pair, widen right after the multiplies. 128 MACs.
BENCH(s0_2x32_plain,
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[s]\n vwmul.vx v4, v24, %[s]\n"
      "vwmacc.vx v0, %[s], v26\n vwmacc.vx v4, %[s], v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v16, v16, v4\n",
      [s] "r"(3), [v32] "r"(32))

// 1. Same, keep-vl vsetvli (vsetvli zero, zero, ...).
BENCH(s1_2x32_keepvl,
      "vsetvli zero, zero, e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[s]\n vwmul.vx v4, v24, %[s]\n"
      "vwmacc.vx v0, %[s], v26\n vwmacc.vx v4, %[s], v26\n"
      "vsetvli zero, zero, e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v16, v16, v4\n",
      [s] "r"(3))

// 2. 1x32 software pipelined, two temp sets TA=v0, TB=v4; acc v8; B v24/v26.
//    Body = 2 pairs = 128 MACs, 32 uops, 4 vsetvli.
BENCH(s2_1x32_pipe,
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[s]\n vwmacc.vx v0, %[s], v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v4\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v4, v24, %[s]\n vwmacc.vx v4, %[s], v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n",
      [s] "r"(3), [v32] "r"(32))

// 3. 1x32 pipelined, two accumulators (acc v8 and v16) so the widen adds do
//    not chain on one register.
BENCH(s3_1x32_pipe_2acc,
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[s]\n vwmacc.vx v0, %[s], v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v4\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v4, v24, %[s]\n vwmacc.vx v4, %[s], v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v16, v16, v0\n",
      [s] "r"(3), [v32] "r"(32))

// 4. 3x16 (m1) pipelined: rows use temps (v0,v2,v4) and (v1,v3,v5)... as
//    e16m2 pairs: set A = v0,v2,v4 ; set B = v6,v26,v28. acc v8,v12,v16 (e32m4).
//    B operands v30, v31. Body = 2 pairs x 3 rows x 16 lanes = 192 MACs, 48 uops.
BENCH(s4_3x16_pipe,
      "vsetvli zero, %[v16], e8, m1, ta, ma\n"
      "vwmul.vx v0, v30, %[s]\n vwmul.vx v2, v30, %[s]\n vwmul.vx v4, v30, %[s]\n"
      "vwmacc.vx v0, %[s], v31\n vwmacc.vx v2, %[s], v31\n vwmacc.vx v4, %[s], v31\n"
      "vsetvli zero, %[v16], e16, m2, ta, ma\n"
      "vwadd.wv v8, v8, v6\n vwadd.wv v12, v12, v26\n vwadd.wv v16, v16, v28\n"
      "vsetvli zero, %[v16], e8, m1, ta, ma\n"
      "vwmul.vx v6, v30, %[s]\n vwmul.vx v26, v30, %[s]\n vwmul.vx v28, v30, %[s]\n"
      "vwmacc.vx v6, %[s], v31\n vwmacc.vx v26, %[s], v31\n vwmacc.vx v28, %[s], v31\n"
      "vsetvli zero, %[v16], e16, m2, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v12, v12, v2\n vwadd.wv v16, v16, v4\n",
      [s] "r"(3), [v16] "r"(16))

// 5. 2x32 with widen of row0 interleaved between multiplies of row1:
//    order MAC r0, MAC r1(mul), ALU r0, MAC r1(macc), ALU r1. Single temps.
BENCH(s5_2x32_interleave,
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[s]\n vwmacc.vx v0, %[s], v26\n"
      "vwmul.vx v4, v24, %[s]\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmacc.vx v4, %[s], v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v16, v16, v4\n",
      [s] "r"(3), [v32] "r"(32))

// 6. MAC only at e8m2 (16 uops) followed by ALU only (16 uops) on unrelated
//    registers: upper bound for this instruction mix without dependencies.
BENCH(s6_independent_mix,
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[s]\n vwmul.vx v4, v24, %[s]\n"
      "vwmul.vx v0, v26, %[s]\n vwmul.vx v4, v26, %[s]\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v28\n vwadd.wv v16, v16, v28\n",
      [s] "r"(3), [v32] "r"(32))

// 7. s6 with keep-vl vsetvli.
BENCH(s7_independent_keepvl,
      "vsetvli zero, zero, e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[s]\n vwmul.vx v4, v24, %[s]\n"
      "vwmul.vx v0, v26, %[s]\n vwmul.vx v4, v26, %[s]\n"
      "vsetvli zero, zero, e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v28\n vwadd.wv v16, v16, v28\n",
      [s] "r"(3))

// 8. s0 body with no vsetvli at all inside the loop (wrong SEW for the adds,
//    same uop counts: vwadd.wv at e8m2 is 8 uops? no: dest e16m4 = 4 uops), so
//    instead repeat the e8 MAC part twice: 32 MAC uops, upper bound for MAC.
BENCH(s8_mac_only_chain,
      "vwmul.vx v0, v24, %[s]\n vwmul.vx v4, v24, %[s]\n"
      "vwmacc.vx v0, %[s], v26\n vwmacc.vx v4, %[s], v26\n"
      "vwmul.vx v8, v24, %[s]\n vwmul.vx v12, v24, %[s]\n"
      "vwmacc.vx v8, %[s], v26\n vwmacc.vx v12, %[s], v26\n",
      [s] "r"(3))

typedef uint32_t (*bm_fn)(int);
static const bm_fn kBench[] = {s0_2x32_plain, s1_2x32_keepvl,     s2_1x32_pipe,
                               s3_1x32_pipe_2acc, s4_3x16_pipe, s5_2x32_interleave,
                               s6_independent_mix, s7_independent_keepvl,
                               s8_mac_only_chain};

int main() {
  const int n = sizeof(kBench) / sizeof(kBench[0]);
  for (int b = 0; b < n; ++b) {
    kBench[b](8);
    results[2 * b] = kBench[b](64);
    results[2 * b + 1] = kBench[b](128);
  }
  return 0;
}
