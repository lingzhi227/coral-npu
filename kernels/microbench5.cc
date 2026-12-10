// Microbenchmarks, round 5: a timing model of the vector backend.
//  - issue rate of small (m1, 1-uop) instructions
//  - latency of MAC and ALU uops (dependent chains)
//  - does a long load block independent work behind it (16-entry ROB)?
#include <riscv_vector.h>
#include <stdint.h>

#include "sw/utils/utils.h"

extern "C" {
uint32_t results[64] __attribute__((aligned(16), section(".data")));
int8_t buf[8192] __attribute__((aligned(16), section(".data")));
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

#define BENCH(NAME, VL, VT, BODY, ...)                                         \
  static uint32_t NAME(int iters) {                                           \
    uint64_t t0 = mcycle_read();                                              \
    asm volatile("vsetvli zero, %0, " VT ", ta, ma" ::"r"(VL) : "vl", "vtype"); \
    for (int i = 0; i < iters; ++i)                                           \
      asm volatile(BODY ::__VA_ARGS__ : VCLOB, "memory");                     \
    DRAIN();                                                                  \
    return (uint32_t)(mcycle_read() - t0);                                    \
  }

#define X8(S) S S S S S S S S

// 0. 16 independent vadd.vv m1 (ALU, 1 uop each): instruction issue rate.
BENCH(b_vadd_m1_indep, 4, "e32, m1",
      "vadd.vv v1, v20, v21\n vadd.vv v2, v20, v21\n vadd.vv v3, v20, v21\n vadd.vv v4, v20, v21\n"
      "vadd.vv v5, v20, v21\n vadd.vv v6, v20, v21\n vadd.vv v7, v20, v21\n vadd.vv v8, v20, v21\n"
      "vadd.vv v9, v20, v21\n vadd.vv v10, v20, v21\n vadd.vv v11, v20, v21\n vadd.vv v12, v20, v21\n"
      "vadd.vv v13, v20, v21\n vadd.vv v14, v20, v21\n vadd.vv v15, v20, v21\n vadd.vv v16, v20, v21\n")

// 1. 16 dependent vadd.vv m1 (chain on v1): ALU latency.
BENCH(b_vadd_m1_chain, 4, "e32, m1", X8("vadd.vv v1, v1, v21\n vadd.vv v1, v1, v21\n"))

// 2. 16 independent vmul.vv m1 (MAC unit): issue rate for MAC.
BENCH(b_vmul_m1_indep, 4, "e32, m1",
      "vmul.vv v1, v20, v21\n vmul.vv v2, v20, v21\n vmul.vv v3, v20, v21\n vmul.vv v4, v20, v21\n"
      "vmul.vv v5, v20, v21\n vmul.vv v6, v20, v21\n vmul.vv v7, v20, v21\n vmul.vv v8, v20, v21\n"
      "vmul.vv v9, v20, v21\n vmul.vv v10, v20, v21\n vmul.vv v11, v20, v21\n vmul.vv v12, v20, v21\n"
      "vmul.vv v13, v20, v21\n vmul.vv v14, v20, v21\n vmul.vv v15, v20, v21\n vmul.vv v16, v20, v21\n")

// 3. 16 dependent vmacc.vv m1 (chain on v1): MAC latency.
BENCH(b_vmacc_m1_chain, 4, "e32, m1", X8("vmacc.vv v1, v20, v21\n vmacc.vv v1, v20, v21\n"))

// 4. 16 alternating independent vadd + vmul m1: mixed issue rate (ALU+MAC).
BENCH(b_mix_m1_indep, 4, "e32, m1",
      X8("vadd.vv v1, v20, v21\n vmul.vv v2, v20, v21\n"))

// 5. MAC -> ALU dependency: vmul v1; vadd v2, v1 (8 pairs, independent pairs).
BENCH(b_mac_to_alu, 4, "e32, m1",
      "vmul.vv v1, v20, v21\n vadd.vv v9, v1, v21\n vmul.vv v2, v20, v21\n vadd.vv v10, v2, v21\n"
      "vmul.vv v3, v20, v21\n vadd.vv v11, v3, v21\n vmul.vv v4, v20, v21\n vadd.vv v12, v4, v21\n"
      "vmul.vv v5, v20, v21\n vadd.vv v13, v5, v21\n vmul.vv v6, v20, v21\n vadd.vv v14, v6, v21\n"
      "vmul.vv v7, v20, v21\n vadd.vv v15, v7, v21\n vmul.vv v8, v20, v21\n vadd.vv v16, v8, v21\n")

// 6. Same 16 instructions, producers first then consumers (distance 8).
BENCH(b_mac_to_alu_far, 4, "e32, m1",
      "vmul.vv v1, v20, v21\n vmul.vv v2, v20, v21\n vmul.vv v3, v20, v21\n vmul.vv v4, v20, v21\n"
      "vmul.vv v5, v20, v21\n vmul.vv v6, v20, v21\n vmul.vv v7, v20, v21\n vmul.vv v8, v20, v21\n"
      "vadd.vv v9, v1, v21\n vadd.vv v10, v2, v21\n vadd.vv v11, v3, v21\n vadd.vv v12, v4, v21\n"
      "vadd.vv v13, v5, v21\n vadd.vv v14, v6, v21\n vadd.vv v15, v7, v21\n vadd.vv v16, v8, v21\n")

// 7. vle8 m8 followed by 16 independent vadd m1 (do they run under the load?).
BENCH(b_load_then_indep, 4, "e32, m1",
      "vsetvli zero, %[v128], e8, m8, ta, ma\n vle8.v v24, (%[p])\n"
      "vsetvli zero, %[v4], e32, m1, ta, ma\n"
      "vadd.vv v1, v20, v21\n vadd.vv v2, v20, v21\n vadd.vv v3, v20, v21\n vadd.vv v4, v20, v21\n"
      "vadd.vv v5, v20, v21\n vadd.vv v6, v20, v21\n vadd.vv v7, v20, v21\n vadd.vv v8, v20, v21\n"
      "vadd.vv v9, v20, v21\n vadd.vv v10, v20, v21\n vadd.vv v11, v20, v21\n vadd.vv v12, v20, v21\n"
      "vadd.vv v13, v20, v21\n vadd.vv v14, v20, v21\n vadd.vv v15, v20, v21\n vadd.vv v16, v20, v21\n",
      [v128] "r"(128), [v4] "r"(4), [p] "r"(buf))

// 8. vle8 m8 alone (reference for 7).
BENCH(b_load_alone, 4, "e32, m1",
      "vsetvli zero, %[v128], e8, m8, ta, ma\n vle8.v v24, (%[p])\n"
      "vsetvli zero, %[v4], e32, m1, ta, ma\n",
      [v128] "r"(128), [v4] "r"(4), [p] "r"(buf))

// 9. load -> use latency: vle8 m1 v1; vadd v2, v1 (8 pairs).
BENCH(b_load_to_use, 16, "e8, m1",
      X8("vle8.v v1, (%[p])\n vadd.vv v2, v1, v21\n"), [p] "r"(buf))

typedef uint32_t (*bm_fn)(int);
static const bm_fn kBench[] = {b_vadd_m1_indep, b_vadd_m1_chain,  b_vmul_m1_indep,
                               b_vmacc_m1_chain, b_mix_m1_indep,  b_mac_to_alu,
                               b_mac_to_alu_far, b_load_then_indep, b_load_alone,
                               b_load_to_use};

int main() {
  const int n = sizeof(kBench) / sizeof(kBench[0]);
  for (int b = 0; b < n; ++b) {
    kBench[b](8);
    results[2 * b] = kBench[b](64);
    results[2 * b + 1] = kBench[b](128);
  }
  return 0;
}
