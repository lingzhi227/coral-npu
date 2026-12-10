// Same inputs through: the official RVV int8 matmul, our RVV GEMM (lz_gemm),
// and the VME GEMM. All run on the VmeCoreMiniHighmemAxi core (RVV + VME).
#include <stddef.h>
#include <stdint.h>

#include "sw/utils/utils.h"

#define MAX_M 128
#define MAX_K 512
#define MAX_N 256

extern "C" {
void rvv_gemv_int8(const int8_t *__restrict__ A, const int8_t *__restrict__ B,
                   int32_t *__restrict__ C, size_t K, size_t N);
void rvv_matmul_int8(const int8_t *__restrict__ A, const int8_t *__restrict__ B,
                     int32_t *__restrict__ C, size_t M, size_t K, size_t N);
void lz_gemm_pack(const int8_t *B, int8_t *Bp, size_t K, size_t N);
void lz_gemm(const int8_t *__restrict__ A, const int8_t *__restrict__ Bp,
             int32_t *__restrict__ C, size_t M, size_t K, size_t N);
void vme_pack_a(const int8_t *A, int8_t *At, size_t M, size_t K);
void vme_pack_a_tr(const int8_t *A, int8_t *At, size_t M, size_t K);
void vme_pack_b(const int8_t *B, int8_t *Bp, size_t K, size_t N);
void vme_gemm(const int8_t *At, const int8_t *Bp, int32_t *C, size_t M, size_t K, size_t N);
void vme_pack_a16(const int8_t *A, int8_t *A16, size_t M, size_t K);
void vme_gemm_small(const int8_t *A16, const int8_t *Bp, int32_t *C, size_t M, size_t K, size_t N);

int8_t lhs_input[MAX_M * MAX_K + 64] __attribute__((aligned(16), section(".data")));
int8_t rhs_input[MAX_K * MAX_N] __attribute__((aligned(16), section(".data")));
int8_t a_packed[MAX_M * MAX_K + 4096] __attribute__((aligned(16), section(".data")));
int8_t b_packed[MAX_K * MAX_N + 4096] __attribute__((aligned(16), section(".data")));
int32_t out_official[MAX_M * MAX_N] __attribute__((aligned(16), section(".data")));
int32_t out_rvv[MAX_M * MAX_N] __attribute__((aligned(16), section(".data")));
int32_t out_vme[MAX_M * MAX_N] __attribute__((aligned(16), section(".data")));
uint32_t active_m __attribute__((section(".data")));
uint32_t active_k __attribute__((section(".data")));
uint32_t active_n __attribute__((section(".data")));
uint32_t which __attribute__((section(".data")));  // bit0 official, bit1 rvv, bit2 vme
uint32_t cyc_official __attribute__((section(".data")));
uint32_t cyc_rvv __attribute__((section(".data")));
uint32_t cyc_vme __attribute__((section(".data")));
uint32_t cyc_pack_a __attribute__((section(".data")));
uint32_t cyc_pack_b __attribute__((section(".data")));
uint32_t cyc_pack_a_scalar __attribute__((section(".data")));
uint32_t cyc_small __attribute__((section(".data")));
uint32_t cyc_pack_a16 __attribute__((section(".data")));
int32_t out_small[16 * MAX_N] __attribute__((aligned(16), section(".data")));
uint32_t trap_cause __attribute__((section(".data")));
uint32_t trap_pc __attribute__((section(".data")));
}

__attribute__((interrupt)) void lz_trap(void) {
  asm volatile("csrr %0, mcause\n csrr %1, mepc" : "=r"(trap_cause), "=r"(trap_pc));
  asm volatile(".word 0x08000073");  // mpause: halt
}

int main() {
  asm volatile("csrw mtvec, %0" ::"r"((uint32_t)(&lz_trap)));
  const size_t M = active_m, K = active_k, N = active_n;
  if (which & 1) {
    uint32_t t0 = mcycle_read();
    if (M == 1)
      rvv_gemv_int8(lhs_input, rhs_input, out_official, K, N);
    else
      rvv_matmul_int8(lhs_input, rhs_input, out_official, M, K, N);
    cyc_official = mcycle_read() - t0;
  }
  if (which & 2) {
    lz_gemm_pack(rhs_input, b_packed, K, N);
    uint32_t t0 = mcycle_read();
    lz_gemm(lhs_input, b_packed, out_rvv, M, K, N);
    cyc_rvv = mcycle_read() - t0;
  }
  if (which & 4) {
    uint32_t t0 = mcycle_read();
    vme_pack_a(lhs_input, a_packed, M, K);
    cyc_pack_a_scalar = mcycle_read() - t0;
    for (size_t i = 0; i < sizeof(a_packed); ++i) a_packed[i] = 0x5A;  // sentinel
    t0 = mcycle_read();
    vme_pack_a_tr(lhs_input, a_packed, M, K);  // the GEMM uses this one
    cyc_pack_a = mcycle_read() - t0;
    t0 = mcycle_read();
    vme_pack_b(rhs_input, b_packed, K, N);
    cyc_pack_b = mcycle_read() - t0;
    t0 = mcycle_read();
    vme_gemm(a_packed, b_packed, out_vme, M, K, N);
    cyc_vme = mcycle_read() - t0;
    if (M <= 16) {  // small-M path on the same packed B
      for (size_t i = 0; i < sizeof(a_packed); ++i) a_packed[i] = 0x5A;  // sentinel
      t0 = mcycle_read();
      vme_pack_a16(lhs_input, a_packed, M, K);
      cyc_pack_a16 = mcycle_read() - t0;
      t0 = mcycle_read();
      vme_gemm_small(a_packed, b_packed, out_small, M, K, N);
      cyc_small = mcycle_read() - t0;
    }
  }
  return 0;
}
