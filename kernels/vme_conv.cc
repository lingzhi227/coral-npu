// int8 Conv2D (TFLite per-channel quantization, NHWC) on the Coral NPU
// matrix engine, bit-exact with the TFLM reference.
//
// conv = implicit-im2col GEMM:  acc[p][oc] = sum_k X[p][k] * W[k][oc]
//   p = output pixel (oy, ox), k = (ky, kx, ic), W[k][oc] = filter[oc][ky][kx][ic].
// TFLite computes sum (x + input_offset) * w; padded positions contribute 0.
// We compute sum x * w with padded positions filled with -input_offset (so
// x + input_offset = 0 there, as the official kernel does), and fold
// input_offset * sum_k w into the bias: same int32 value before requant.
// Requantization is the official vectorized PostprocessAcc (accumulator_util.h).
//
// Prepare (once per weight tensor, not timed, like the official weight
// repack): weights -> k-major B panels, bias + input_offset * weight sums,
// shift tables. Eval (timed): pack activations k-major with the tile
// transpose, straight from the NHWC input (no im2col buffer) when IC is a
// multiple of 16; VME GEMM; requant.
#include <stddef.h>
#include <stdint.h>

#include "lz/zvt.h"
#include "sw/opt/litert-micro/accumulator_util.h"

extern "C" {
void vme_pack_b(const int8_t *B, int8_t *Bp, size_t K, size_t N);
void vme_gemm(const int8_t *At, const int8_t *Bp, int32_t *C, size_t M, size_t K, size_t N);
void vme_gemm_small(const int8_t *A16, const int8_t *Bp, int32_t *C, size_t M, size_t K,
                    size_t N);
void vme_pack_a_tr(const int8_t *A, int8_t *At, size_t M, size_t K);
void vme_pack_a16(const int8_t *A, int8_t *A16, size_t M, size_t K);
}

static inline size_t rup(size_t x, size_t m) { return (x + m - 1) / m * m; }

struct VmeConvState {
  int H, W, IC, OC, KH, KW, OH, OW, sh, sw, ph, pw;
  int32_t in_off, out_off, act_min, act_max;
  size_t K, P;
  int8_t *wp;        // packed weights
  int32_t *bias2;    // bias + in_off * sum_k w
  uint8_t *lsh, *rsh;
  const int32_t *mult;
  int8_t *apack;     // packed activations
  int32_t *acc;      // P x OC int32
  int8_t *im2col;    // fallback buffer (IC % 16 != 0)
  int32_t *iy0, *ix0;
};

static VmeConvState g_conv;
static int8_t g_pad16[16] __attribute__((aligned(16), section(".data")));

static inline size_t a16_off(size_t k) {
  return (k / 8) * 128 + (k % 4) * 32 + ((k / 4) % 2) * 16;
}

extern "C" {

// Scratch sizes the caller must provide.
size_t vme_conv_wp_size(int OC, int KH, int KW, int IC) {
  return rup(OC, 32) * rup((size_t)KH * KW * IC, 8) + 256;
}
size_t vme_conv_apack_size(int P, int KH, int KW, int IC) {
  return rup(P, 32) * rup((size_t)KH * KW * IC, 8) + 256;
}

void vme_conv_prepare(int H, int W, int IC, int OC, int KH, int KW, int OH, int OW, int sh,
                      int sw, int ph, int pw, int32_t in_off, int32_t out_off, int32_t act_min,
                      int32_t act_max, const int8_t *filter, const int32_t *bias,
                      const int32_t *mult, const int32_t *shift, int8_t *wp, int8_t *wtmp,
                      int32_t *bias2, uint8_t *lsh, uint8_t *rsh, int8_t *apack, int32_t *acc,
                      int8_t *im2col, int32_t *iy0, int32_t *ix0) {
  VmeConvState &s = g_conv;
  s = VmeConvState{H, W, IC, OC, KH, KW, OH, OW, sh, sw, ph, pw, in_off, out_off, act_min,
                   act_max};
  s.K = (size_t)KH * KW * IC;
  s.P = (size_t)OH * OW;
  // W[k][oc] row-major in wtmp, then the k-major panels.
  for (size_t k = 0; k < s.K; ++k)
    for (int oc = 0; oc < OC; ++oc) wtmp[k * OC + oc] = filter[oc * s.K + k];
  vme_pack_b(wtmp, wp, s.K, OC);
  for (int oc = 0; oc < OC; ++oc) {
    int32_t sum = 0;
    for (size_t k = 0; k < s.K; ++k) sum += filter[oc * s.K + k];
    bias2[oc] = (bias ? bias[oc] : 0) + in_off * sum;
  }
  coralnpu_v2::opt::litert_micro::PrepareShiftParams(lsh, rsh, shift, OC);
  for (int i = 0; i < 16; ++i) g_pad16[i] = (int8_t)(-in_off);
  s.wp = wp;
  s.bias2 = bias2;
  s.lsh = lsh;
  s.rsh = rsh;
  s.mult = mult;
  s.apack = apack;
  s.acc = acc;
  s.im2col = im2col;
  s.iy0 = iy0;
  s.ix0 = ix0;
}

uint32_t vme_conv_cyc_pack, vme_conv_cyc_gemm, vme_conv_cyc_post;

static inline uint32_t rd_cycle() {
  uint32_t c;
  asm volatile("csrr %0, mcycle" : "=r"(c));
  return c;
}

// Pack activations k-major (At 32-row panels, or A16 when P <= 16) with the
// tile transpose, reading 16-byte runs straight from the NHWC input.
// v3 (run 31): with padding, the input is first copied into a buffer whose
// border holds -input_offset, so every window read is in bounds; per 16-pixel
// group the 16 input pointers live in registers and each 16x16 block is one
// unrolled asm sequence (16 tile-row loads, 16 tile-column stores), no
// per-row loads or branches. (v2 cost about 500 cycles per block, run 28.)
#define LD8(B0, B1, B2, B3, B4, B5, B6, B7)                                     \
  "add t0, %[" B0 "], %[kof]\n .insn r 0b0000111, 0b111, 0b0001001, zero, t0, %[r]\n addi %[r], %[r], 1\n" \
  "add t0, %[" B1 "], %[kof]\n .insn r 0b0000111, 0b111, 0b0001001, zero, t0, %[r]\n addi %[r], %[r], 1\n" \
  "add t0, %[" B2 "], %[kof]\n .insn r 0b0000111, 0b111, 0b0001001, zero, t0, %[r]\n addi %[r], %[r], 1\n" \
  "add t0, %[" B3 "], %[kof]\n .insn r 0b0000111, 0b111, 0b0001001, zero, t0, %[r]\n addi %[r], %[r], 1\n" \
  "add t0, %[" B4 "], %[kof]\n .insn r 0b0000111, 0b111, 0b0001001, zero, t0, %[r]\n addi %[r], %[r], 1\n" \
  "add t0, %[" B5 "], %[kof]\n .insn r 0b0000111, 0b111, 0b0001001, zero, t0, %[r]\n addi %[r], %[r], 1\n" \
  "add t0, %[" B6 "], %[kof]\n .insn r 0b0000111, 0b111, 0b0001001, zero, t0, %[r]\n addi %[r], %[r], 1\n" \
  "add t0, %[" B7 "], %[kof]\n .insn r 0b0000111, 0b111, 0b0001001, zero, t0, %[r]\n addi %[r], %[r], 1\n"

#define ST1(OFF) "addi t0, %[dst], " #OFF "\n .insn r 0b0100111, 0b111, 0b0001001, zero, t0, %[c]\n addi %[c], %[c], 1\n"
// big layout: column c -> dst + 32c
#define ST_BIG ST1(0) ST1(32) ST1(64) ST1(96) ST1(128) ST1(160) ST1(192) ST1(224) \
  ST1(256) ST1(288) ST1(320) ST1(352) ST1(384) ST1(416) ST1(448) ST1(480)
// A16 layout: column c -> dst + (c/8)*128 + (c%4)*32 + ((c/4)%2)*16
#define ST_SMALL ST1(0) ST1(32) ST1(64) ST1(96) ST1(16) ST1(48) ST1(80) ST1(112) \
  ST1(128) ST1(160) ST1(192) ST1(224) ST1(144) ST1(176) ST1(208) ST1(240)

static void pack_implicit(const int8_t *in) {
  const VmeConvState &s = g_conv;
  const int H = s.H, Wd = s.W, IC = s.IC, KW = s.KW, OH = s.OH, OW = s.OW;
  const size_t K = s.K, Kp = rup(K, 8), P = s.P;
  const bool small = P <= 16;
  int8_t *const apack = s.apack;
  // Padded copy of the input when needed.
  const int8_t *src = in;
  int Wp = Wd;
  if (s.ph || s.pw) {
    const int Hp = (OH - 1) * s.sh + s.KH, Wq = (OW - 1) * s.sw + s.KW;
    Wp = Wq > Wd + s.pw ? Wq : Wd + s.pw;
    const int Hq = Hp > H + s.ph ? Hp : H + s.ph;
    int8_t *buf = s.im2col;
    const size_t total = (size_t)Hq * Wp * IC;
    for (size_t i = 0; i < total;) {
      size_t vl;
      asm volatile("vsetvli %0, %1, e8, m8, ta, ma\n vmv.v.x v0, %2\n vse8.v v0, (%3)\n"
                   : "=&r"(vl)
                   : "r"(total - i), "r"(-s.in_off), "r"(buf + i)
                   : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "vl", "vtype", "memory");
      i += vl;
    }
    const size_t row = (size_t)Wd * IC;
    for (int y = 0; y < H; ++y) {
      const int8_t *a = in + y * row;
      int8_t *b = buf + ((size_t)(y + s.ph) * Wp + s.pw) * IC;
      for (size_t i = 0; i < row;) {
        size_t vl;
        asm volatile("vsetvli %0, %1, e8, m8, ta, ma\n vle8.v v0, (%2)\n vse8.v v0, (%3)\n"
                     : "=&r"(vl)
                     : "r"(row - i), "r"(a + i), "r"(b + i)
                     : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "vl", "vtype", "memory");
        i += vl;
      }
    }
    src = buf;
  }
  asm volatile(ZVT_CONFIG_STR("%0", "%1", "%2", "%2")::"r"((16u << 10) | 3u), "r"(0xC0),
               "r"(16)
               : "vl", "vtype", "memory");
  for (size_t p0 = 0; p0 < P; p0 += 16) {
    // Input pointer of each of the 16 pixels (rows past P repeat the last
    // pixel: their outputs are never stored).
    const int8_t *bp[16];
    for (int r = 0; r < 16; ++r) {
      const size_t p = (p0 + r < P) ? p0 + r : P - 1;
      const int oy = (int)(p / OW), ox = (int)(p % OW);
      bp[r] = src + ((size_t)(oy * s.sh) * Wp + (size_t)(ox * s.sw)) * IC;
    }
    int8_t *panel = apack + (p0 / 32) * Kp * 32 + (p0 % 32);
    int ky = 0, kx = 0, ic0 = 0;
    for (size_t k0 = 0; k0 < K; k0 += 16) {
      const intptr_t kof = ((intptr_t)ky * Wp + kx) * IC + ic0;
      uint32_t r = 0;
      asm volatile(LD8("b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7")
                   : [r] "+r"(r)
                   : [kof] "r"(kof), [b0] "r"(bp[0]), [b1] "r"(bp[1]), [b2] "r"(bp[2]),
                     [b3] "r"(bp[3]), [b4] "r"(bp[4]), [b5] "r"(bp[5]), [b6] "r"(bp[6]),
                     [b7] "r"(bp[7])
                   : "t0");
      asm volatile(LD8("b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7")
                   : [r] "+r"(r)
                   : [kof] "r"(kof), [b0] "r"(bp[8]), [b1] "r"(bp[9]), [b2] "r"(bp[10]),
                     [b3] "r"(bp[11]), [b4] "r"(bp[12]), [b5] "r"(bp[13]), [b6] "r"(bp[14]),
                     [b7] "r"(bp[15])
                   : "t0");
      uint32_t c = 1u << 24;
      if (small) {
        int8_t *dst = apack + (k0 / 16) * 256;
        asm volatile(ST_SMALL : [c] "+r"(c) : [dst] "r"(dst) : "t0");
      } else {
        int8_t *dst = panel + k0 * 32;
        asm volatile(ST_BIG : [c] "+r"(c) : [dst] "r"(dst) : "t0");
      }
      ic0 += 16;
      if (ic0 == IC) {
        ic0 = 0;
        if (++kx == KW) {
          kx = 0;
          ++ky;
        }
      }
    }
  }
  asm volatile("fence" ::: "memory");
}

// Fallback (IC % 16 != 0): explicit im2col (row-major P x K), then transpose.
static void pack_explicit(const int8_t *in) {
  VmeConvState &s = g_conv;
  int8_t *dst = s.im2col;
  for (int oy = 0; oy < s.OH; ++oy)
    for (int ox = 0; ox < s.OW; ++ox)
      for (int ky = 0; ky < s.KH; ++ky)
        for (int kx = 0; kx < s.KW; ++kx) {
          const int iy = oy * s.sh - s.ph + ky, ix = ox * s.sw - s.pw + kx;
          const bool ok = iy >= 0 && iy < s.H && ix >= 0 && ix < s.W;
          const int8_t *src = in + (size_t)(iy * s.W + ix) * s.IC;
          for (int c = 0; c < s.IC; ++c) *dst++ = ok ? src[c] : (int8_t)(-s.in_off);
        }
  if (s.P <= 16)
    vme_pack_a16(s.im2col, s.apack, s.P, s.K);
  else
    vme_pack_a_tr(s.im2col, s.apack, s.P, s.K);
}

void vme_conv_eval(const int8_t *in, int8_t *out) {
  VmeConvState &s = g_conv;
  uint32_t t0 = rd_cycle();
  if (s.IC % 16 == 0)
    pack_implicit(in);
  else
    pack_explicit(in);
  uint32_t t1 = rd_cycle();
  if (s.P <= 16)
    vme_gemm_small(s.apack, s.wp, s.acc, s.P, s.K, s.OC);
  else
    vme_gemm(s.apack, s.wp, s.acc, s.P, s.K, s.OC);
  uint32_t t2 = rd_cycle();
  coralnpu_v2::opt::litert_micro::PostprocessAcc(s.acc, s.bias2, s.lsh, s.mult, s.rsh, s.out_off,
                                                 (int8_t)s.act_min, (int8_t)s.act_max, out,
                                                 (int)s.P, s.OC);
  uint32_t t3 = rd_cycle();
  vme_conv_cyc_pack = t1 - t0;
  vme_conv_cyc_gemm = t2 - t1;
  vme_conv_cyc_post = t3 - t2;
}

}  // extern "C"
