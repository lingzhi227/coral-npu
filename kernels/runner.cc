// Runs the official int8 matmul and ours on the same inputs and records the
// cycles of each (mcycle around the call; TCM only, so no cache effects).
// Ours needs B packed once (constant weights); the packing is timed
// separately and reported, but not counted in the kernel time.
#include <stddef.h>
#include <stdint.h>

#include "sw/utils/utils.h"

#define MAX_M 64
#define MAX_K 512
#define MAX_N 512

extern "C" {
void rvv_gemv_int8(const int8_t *__restrict__ A, const int8_t *__restrict__ B,
                   int32_t *__restrict__ C, size_t K, size_t N);
void rvv_matmul_int8(const int8_t *__restrict__ A, const int8_t *__restrict__ B,
                     int32_t *__restrict__ C, size_t M, size_t K, size_t N);
void lz_pack_b(const int8_t *B, int8_t *Bp, size_t K, size_t N);
void lz_pack_b64(const int8_t *B, int8_t *Bp, size_t K, size_t N);
void lz_matmul_int8_p64(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
                        int32_t *__restrict__ C, size_t M, size_t K, size_t N);
void lz_matmul_int8_p64v(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
                         int32_t *__restrict__ C, size_t M, size_t K, size_t N);
extern uint32_t lz_variant;
void lz_gemm_pack(const int8_t *B, int8_t *Bp, size_t K, size_t N);
void lz_gemm(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
             int32_t *__restrict__ C, size_t M, size_t K, size_t N);
void lz_matmul_int8_v4(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
                       int32_t *__restrict__ C, size_t M, size_t K, size_t N);
void lz_matmul_int8_packed(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
                           int32_t *__restrict__ C, size_t M, size_t K, size_t N);

int8_t lhs_input[MAX_M * MAX_K + 16] __attribute__((aligned(16), section(".data")));
int8_t rhs_input[MAX_K * MAX_N] __attribute__((aligned(16), section(".data")));
int8_t rhs_packed[MAX_K * MAX_N + 64 * 512] __attribute__((aligned(16), section(".data")));
int32_t out_official[MAX_M * MAX_N] __attribute__((aligned(16), section(".data")));
int32_t out_ours[MAX_M * MAX_N] __attribute__((aligned(16), section(".data")));
uint32_t active_m __attribute__((section(".data")));
uint32_t active_k __attribute__((section(".data")));
uint32_t active_n __attribute__((section(".data")));
uint32_t which __attribute__((section(".data")));  // bit0 official, bit1 ours
uint32_t cyc_official __attribute__((section(".data")));
uint32_t cyc_ours __attribute__((section(".data")));
uint32_t cyc_pack __attribute__((section(".data")));
}

int main() {
  const size_t M = active_m, K = active_k, N = active_n;
  if (which & 1) {
    uint32_t t0 = mcycle_read();
    if (M == 1)  // what the official runner does for M == 1
      rvv_gemv_int8(lhs_input, rhs_input, out_official, K, N);
    else
      rvv_matmul_int8(lhs_input, rhs_input, out_official, M, K, N);
    cyc_official = mcycle_read() - t0;
  }
  if (which & 2) {
    const uint32_t var = which >> 2;  // bits 2+: kernel variant
    uint32_t t0 = mcycle_read();
    if (var == 9)
      lz_gemm_pack(rhs_input, rhs_packed, K, N);
    else if (var == 4)
      lz_pack_b(rhs_input, rhs_packed, K, N);
    else
      lz_pack_b64(rhs_input, rhs_packed, K, N);
    cyc_pack = mcycle_read() - t0;
    t0 = mcycle_read();
    if (var == 9) {
      lz_gemm(lhs_input, rhs_packed, out_ours, M, K, N);
    } else if (var == 4) {
      lz_matmul_int8_v4(lhs_input, rhs_packed, out_ours, M, K, N);
    } else {
      lz_variant = var;
      lz_matmul_int8_p64v(lhs_input, rhs_packed, out_ours, M, K, N);
    }
    cyc_ours = mcycle_read() - t0;
  }
  return 0;
}
