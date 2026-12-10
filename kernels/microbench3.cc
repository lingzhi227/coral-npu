// Microbenchmarks, round 3: where do the cycles of a 2x32 k-group go?
// Same method as before: two iteration counts, take the difference.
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
      "t1", "t2", "t3", "t4", "vl", "vtype"

#define BENCH(NAME, BODY, ...)                            \
  static uint32_t NAME(int iters) {                       \
    uint64_t t0 = mcycle_read();                          \
    for (int i = 0; i < iters; ++i)                       \
      asm volatile(BODY ::__VA_ARGS__ : VCLOB, "memory"); \
    DRAIN();                                              \
    return (uint32_t)(mcycle_read() - t0);                \
  }

// 2x32 k-pair compute, 2 rows, B operands already in registers (v24, v26).
#define PAIR(VA, VB)                         \
  "vsetvli zero, %[v32], e8, m2, ta, ma\n"   \
  "vwmul.vx v0, " VA ", %[s]\n"              \
  "vwmul.vx v4, " VA ", %[s]\n"              \
  "vwmacc.vx v0, %[s], " VB "\n"             \
  "vwmacc.vx v4, %[s], " VB "\n"             \
  "vsetvli zero, %[v32], e16, m4, ta, ma\n"  \
  "vwadd.wv v8, v8, v0\n"                    \
  "vwadd.wv v16, v16, v4\n"

// 0. One 2x32 k-pair, compute only: 32 uops, 2 vsetvli, 128 MACs.
BENCH(b_pair_compute, PAIR("v24", "v26"), [s] "r"(3), [v32] "r"(32))

// 1. Current v2 group: m8 load of 4 k-rows, then two pairs using it. 256 MACs.
BENCH(b_group_m8_inorder,
      "vsetvli zero, %[v128], e8, m8, ta, ma\n"
      "vle8.v v24, (%[p])\n" PAIR("v24", "v26") PAIR("v28", "v30"),
      [s] "r"(3), [v32] "r"(32), [v128] "r"(128), [p] "r"(buf))

// 2. Software pipelined: two B buffers of one k-pair each (m4, 64 bytes):
//    BA = v24-v27, BB = v28-v31. The load for the next pair is issued before
//    the compute of the current one. Body = 2 pairs, 256 MACs.
BENCH(b_group_m4_pipelined,
      "vsetvli zero, %[v64], e8, m4, ta, ma\n"
      "vle8.v v28, (%[p])\n" PAIR("v24", "v26")
      "vsetvli zero, %[v64], e8, m4, ta, ma\n"
      "vle8.v v24, (%[p])\n" PAIR("v28", "v30"),
      [s] "r"(3), [v32] "r"(32), [v64] "r"(64), [p] "r"(buf))

// 3. Same as 2 but the load is placed after the first vwmul pair (later).
BENCH(b_group_m4_pipelined_late,
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[s]\n"
      "vwmul.vx v4, v24, %[s]\n"
      "vsetvli zero, %[v64], e8, m4, ta, ma\n"
      "vle8.v v28, (%[p])\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmacc.vx v0, %[s], v26\n"
      "vwmacc.vx v4, %[s], v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n"
      "vwadd.wv v16, v16, v4\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v28, %[s]\n"
      "vwmul.vx v4, v28, %[s]\n"
      "vsetvli zero, %[v64], e8, m4, ta, ma\n"
      "vle8.v v24, (%[p])\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmacc.vx v0, %[s], v30\n"
      "vwmacc.vx v4, %[s], v30\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n"
      "vwadd.wv v16, v16, v4\n",
      [s] "r"(3), [v32] "r"(32), [v64] "r"(64), [p] "r"(buf))

// 4. 1x64 (official shape) compute only, m4 sources: 32 uops, 128 MACs.
BENCH(b_row64_compute,
      "vsetvli zero, %[v64], e8, m4, ta, ma\n"
      "vwmul.vx v8, v4, %[s]\n vwmacc.vx v8, %[s], v4\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v16, v16, v8\n vwadd.wv v24, v24, v12\n",
      [s] "r"(3), [v32] "r"(32), [v64] "r"(64))

// 5. Two independent 2x32 pairs with separate temps (latency check), compute
//    only: temps v0/v4 and v24/v28; B operands v30 (garbage). 256 MACs.
BENCH(b_two_chains,
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v30, %[s]\n vwmul.vx v4, v30, %[s]\n"
      "vwmul.vx v24, v30, %[s]\n vwmul.vx v28, v30, %[s]\n"
      "vwmacc.vx v0, %[s], v30\n vwmacc.vx v4, %[s], v30\n"
      "vwmacc.vx v24, %[s], v30\n vwmacc.vx v28, %[s], v30\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v16, v16, v4\n"
      "vwadd.wv v8, v8, v24\n vwadd.wv v16, v16, v28\n",
      [s] "r"(3), [v32] "r"(32))

// 6. v2 group + the two scalar lw of the next A bundles at the top.
BENCH(b_group_lw_top,
      "lw t1, 0(%[a])\n lw t2, 4(%[a])\n"
      "vsetvli zero, %[v128], e8, m8, ta, ma\n"
      "vle8.v v24, (%[p])\n" PAIR("v24", "v26") PAIR("v28", "v30"),
      [s] "r"(3), [v32] "r"(32), [v128] "r"(128), [p] "r"(buf), [a] "r"(buf + 4096))

// 7. v2 group + lw right after the vector load (lw waits for the LSU?).
BENCH(b_group_lw_after_vle,
      "vsetvli zero, %[v128], e8, m8, ta, ma\n"
      "vle8.v v24, (%[p])\n"
      "lw t1, 0(%[a])\n lw t2, 4(%[a])\n" PAIR("v24", "v26") PAIR("v28", "v30"),
      [s] "r"(3), [v32] "r"(32), [v128] "r"(128), [p] "r"(buf), [a] "r"(buf + 4096))

// 8. v2 group + lw at top + 6 srli feeding the vx operands (real kernel body).
BENCH(b_group_real,
      "lw t1, 0(%[a])\n lw t2, 4(%[a])\n"
      "vsetvli zero, %[v128], e8, m8, ta, ma\n"
      "vle8.v v24, (%[p])\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[x0]\n vwmul.vx v4, v24, %[x1]\n"
      "srli t3, %[x0], 8\n srli t4, %[x1], 8\n"
      "vwmacc.vx v0, t3, v26\n vwmacc.vx v4, t4, v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v16, v16, v4\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "srli t3, %[x0], 16\n srli t4, %[x1], 16\n"
      "vwmul.vx v0, v28, t3\n vwmul.vx v4, v28, t4\n"
      "srli t3, %[x0], 24\n srli t4, %[x1], 24\n"
      "vwmacc.vx v0, t3, v30\n vwmacc.vx v4, t4, v30\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v16, v16, v4\n",
      [x0] "r"(0x01020304), [x1] "r"(0x05060708), [v32] "r"(32), [v128] "r"(128),
      [p] "r"(buf), [a] "r"(buf + 4096))

// 9. real body with advancing B and A pointers (wrap every 32 groups = 4 KB).
static uint32_t b_group_real_adv(int iters) {
  uint64_t t0 = mcycle_read();
  const int8_t *p = buf, *a = buf + 4096;
  for (int i = 0; i < iters; ++i) {
    asm volatile(
      "lw t1, 0(%[a])\n lw t2, 4(%[a])\n"
      "vsetvli zero, %[v128], e8, m8, ta, ma\n"
      "vle8.v v24, (%[p])\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[x0]\n vwmul.vx v4, v24, %[x1]\n"
      "srli t3, %[x0], 8\n srli t4, %[x1], 8\n"
      "vwmacc.vx v0, t3, v26\n vwmacc.vx v4, t4, v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v16, v16, v4\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "srli t3, %[x0], 16\n srli t4, %[x1], 16\n"
      "vwmul.vx v0, v28, t3\n vwmul.vx v4, v28, t4\n"
      "srli t3, %[x0], 24\n srli t4, %[x1], 24\n"
      "vwmacc.vx v0, t3, v30\n vwmacc.vx v4, t4, v30\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v16, v16, v4\n"
      :: [x0] "r"(0x01020304), [x1] "r"(0x05060708), [v32] "r"(32), [v128] "r"(128),
      [p] "r"(p), [a] "r"(a) : VCLOB, "memory");
    p += 128; a += 4;
    if (((i + 1) & 31) == 0) { p = buf; a = buf + 4096; }
  }
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

// 10. same as 9 but the vector load reads a fixed address (A still advances).
static uint32_t b_group_real_fixedb(int iters) {
  uint64_t t0 = mcycle_read();
  const int8_t *a = buf + 4096;
  for (int i = 0; i < iters; ++i) {
    asm volatile(
      "lw t1, 0(%[a])\n lw t2, 4(%[a])\n"
      "vsetvli zero, %[v128], e8, m8, ta, ma\n"
      "vle8.v v24, (%[p])\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "vwmul.vx v0, v24, %[x0]\n vwmul.vx v4, v24, %[x1]\n"
      "srli t3, %[x0], 8\n srli t4, %[x1], 8\n"
      "vwmacc.vx v0, t3, v26\n vwmacc.vx v4, t4, v26\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v16, v16, v4\n"
      "vsetvli zero, %[v32], e8, m2, ta, ma\n"
      "srli t3, %[x0], 16\n srli t4, %[x1], 16\n"
      "vwmul.vx v0, v28, t3\n vwmul.vx v4, v28, t4\n"
      "srli t3, %[x0], 24\n srli t4, %[x1], 24\n"
      "vwmacc.vx v0, t3, v30\n vwmacc.vx v4, t4, v30\n"
      "vsetvli zero, %[v32], e16, m4, ta, ma\n"
      "vwadd.wv v8, v8, v0\n vwadd.wv v16, v16, v4\n"
      :: [x0] "r"(0x01020304), [x1] "r"(0x05060708), [v32] "r"(32), [v128] "r"(128),
      [p] "r"(buf), [a] "r"(a) : VCLOB, "memory");
    a += 4;
    if (((i + 1) & 31) == 0) { a = buf + 4096; }
  }
  DRAIN();
  return (uint32_t)(mcycle_read() - t0);
}

typedef uint32_t (*bm_fn)(int);
static const bm_fn kBench[] = {b_pair_compute, b_group_m8_inorder,
                               b_group_m4_pipelined, b_group_m4_pipelined_late,
                               b_row64_compute, b_group_lw_top,
                               b_group_lw_after_vle, b_group_real,
                               b_group_real_adv, b_group_real_fixedb};

int main() {
  const int n = sizeof(kBench) / sizeof(kBench[0]);
  for (int b = 0; b < n; ++b) {
    kBench[b](8);
    results[2 * b] = kBench[b](64);
    results[2 * b + 1] = kBench[b](128);
  }
  return 0;
}
