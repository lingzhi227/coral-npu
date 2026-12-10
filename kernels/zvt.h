// Minimal helpers for the Coral NPU matrix extension (VME / Zvt).
// Encodings follow tests/cocotb/vme_test/vme_test_utils.h in the official repo
// (@1a274a0). The assembler has no mnemonics for these, so they are emitted
// with .insn / .word.
//
// Geometry (VLEN=128): TE=16, accumulator tiles mt0..mt15 of 16x16 int32.
// vtmms.tvv (int8): C[m][n] += A[k][m] * B[k][n], k < tk <= 4. A rows k are
// vector registers vs2, vs2+2, vs2+4, vs2+6; B rows vs1, vs1+2, ...
// Signed A: bit 0 of the tile field; signed B: vtype altfmt bit (0x100).
#ifndef LZ_ZVT_H_
#define LZ_ZVT_H_

#include <stdint.h>

#define ZVT_TE 16

static constexpr uint32_t ZvtWord(uint32_t funct6, uint32_t vs2, uint32_t rs1, uint32_t funct3,
                                  uint32_t rd, uint32_t opcode) {
  return (funct6 << 26) | (1u << 25) | (vs2 << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) |
         (opcode & 0x7Fu);
}
// int8 x int8 (signed A) -> int32 tile `tile`, A base vs2, B base vs1.
static constexpr uint32_t ZvtMms(uint32_t tile, uint32_t vs2, uint32_t vs1) {
  return ZvtWord(0x3C, vs2, vs1, 0, (tile << 1) | 1u, 0x77);
}
static constexpr uint32_t ZvtZero(uint32_t tile) { return ZvtWord(0x10, 30, 0, 6, tile << 1, 0x57); }
// vtmv.v.t: tile row (TSS in a0) -> v4..v7 (16 x int32).
static constexpr uint32_t kZvtMvVT = ZvtWord(0x10, 31, 10, 6, 4, 0x57);

static constexpr uint32_t ZvtMtype(uint32_t tm, uint32_t tk, uint32_t mtwiden) {
  return ((tm & 0x3FFF) << 10) | ((tk & 0x7) << 5) | (mtwiden & 0x3);
}
static constexpr uint32_t kVtypeSew8Lmul1Signed = 0x1C0;  // ta/ma, SEW8, LMUL1, altfmt=1
static constexpr uint32_t kVtypeSew32Lmul4      = 0xD2;   // ta/ma, SEW32, LMUL4

// Tile subset specifier for one row of a tile.
static inline uint32_t ZvtTss(uint32_t tile, uint32_t row) { return (tile << 27) | row; }

// msetmtype rs1=mtype, rs2=vtype; then msettm / msettn.
#define ZVT_CONFIG_STR(MT, VT, TM, TN)                     \
  ".insn r 0b1010111, 0b111, 0b1000010, x0, " MT ", " VT "\n" \
  ".insn r 0b1010111, 0b111, 0b1000100, x0, " TM ", x1\n"     \
  ".insn r 0b1010111, 0b111, 0b1000100, x0, " TN ", x0\n"

// Configure int8 matmul: tm=16, tk, tn=16, signed B; vl becomes 16.
static inline void zvt_config_int8(uint32_t tk) {
  asm volatile(ZVT_CONFIG_STR("%0", "%1", "%2", "%2")::"r"(ZvtMtype(16, tk, 3)),
               "r"(kVtypeSew8Lmul1Signed), "r"(16)
               : "vl", "vtype", "memory");
}
// Configure tile moves / zero: SEW32 LMUL4, tm=16, tn=16.
static inline void zvt_config_moves() {
  asm volatile(ZVT_CONFIG_STR("%0", "%1", "%2", "%2")::"r"(ZvtMtype(16, 1, 1)),
               "r"(kVtypeSew32Lmul4), "r"(16)
               : "vl", "vtype", "memory");
}

#endif  // LZ_ZVT_H_
