// Based on the official sw/opt/litert-micro/test/conv_test.cc (@1a274a0,
// Apache-2.0): same buffers, mock context and official/reference calls, plus
// run_vme(): our Conv2D on the matrix engine. Weight preparation (packing,
// weight sums, shift tables) is outside the timer, as the official weight
// repack is; activation packing, GEMM and requant are inside.
// Copyright 2026 Google LLC
#include "sw/opt/litert-micro/conv.h"

#include <cstdint>
#include <cstring>

#include "sw/utils/utils.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/conv.h"
#include "tensorflow/lite/micro/kernels/conv.h"

using namespace coralnpu_v2::opt::litert_micro;

extern "C" {
// Buffers
int8_t input_data[65536] __attribute__((section(".data"), aligned(16)))      = {0};
int8_t filter_data[65536] __attribute__((section(".data"), aligned(16)))     = {0};
int32_t bias_data[256] __attribute__((section(".data"), aligned(16)))        = {0};
int8_t output_data[65536] __attribute__((section(".data"), aligned(16)))     = {0};
int8_t output_data_ref[65536] __attribute__((section(".data"), aligned(16))) = {0};

// Dimensions
int32_t input_dims[4] __attribute__((section(".data")))  = {0};
int32_t filter_dims[4] __attribute__((section(".data"))) = {0};
int32_t bias_dims[4] __attribute__((section(".data")))   = {0};
int32_t output_dims[4] __attribute__((section(".data"))) = {0};

// Parameters
int32_t params_stride_width __attribute__((section(".data")))   = 0;
int32_t params_stride_height __attribute__((section(".data")))  = 0;
int32_t params_padding_width __attribute__((section(".data")))  = 0;
int32_t params_padding_height __attribute__((section(".data"))) = 0;
int32_t params_input_offset __attribute__((section(".data")))   = 0;
int32_t params_output_offset __attribute__((section(".data")))  = 0;
int32_t params_activation_min __attribute__((section(".data"))) = 0;
int32_t params_activation_max __attribute__((section(".data"))) = 0;

int32_t per_channel_multiplier[256] __attribute__((section(".data"))) = {0};
int32_t per_channel_shift[256] __attribute__((section(".data")))      = {0};

// Cycles and status
uint64_t ref_cycles __attribute__((section(".data"), used)) = 0;
uint64_t opt_cycles __attribute__((section(".data"), used)) = 0;
int32_t heartbeat __attribute__((section(".data"), used))   = 0xAA;
uint64_t vme_cycles __attribute__((section(".data"), used)) = 0;
uint32_t vme_pack_cycles __attribute__((section(".data"), used)) = 0;
uint32_t vme_gemm_cycles __attribute__((section(".data"), used)) = 0;
uint32_t vme_post_cycles __attribute__((section(".data"), used)) = 0;
int8_t output_data_vme[16384] __attribute__((section(".data"), aligned(16))) = {0};
int32_t vme_bias2[256] __attribute__((section(".data"), aligned(16))) = {0};
uint8_t vme_lsh[256] __attribute__((section(".data"), aligned(16))) = {0};
uint8_t vme_rsh[256] __attribute__((section(".data"), aligned(16))) = {0};
int32_t vme_iy0[1024] __attribute__((section(".data"), aligned(16))) = {0};
int32_t vme_ix0[1024] __attribute__((section(".data"), aligned(16))) = {0};
uint32_t trap_cause __attribute__((section(".data"), used)) = 0;
// bit0: TFLM reference, bit1: official optimized, bit2: ours (VME)
uint32_t run_mask __attribute__((section(".data"), used)) = 7;
uint32_t trap_pc __attribute__((section(".data"), used)) = 0;

extern "C" {
void vme_conv_prepare(int H, int W, int IC, int OC, int KH, int KW, int OH, int OW, int sh,
                      int sw, int ph, int pw, int32_t in_off, int32_t out_off, int32_t act_min,
                      int32_t act_max, const int8_t *filter, const int32_t *bias,
                      const int32_t *mult, const int32_t *shift, int8_t *wp, int8_t *wtmp,
                      int32_t *bias2, uint8_t *lsh, uint8_t *rsh, int8_t *apack, int32_t *acc,
                      int8_t *im2col, int32_t *iy0, int32_t *ix0);
void vme_conv_eval(const int8_t *in, int8_t *out);
extern uint32_t vme_conv_cyc_pack, vme_conv_cyc_gemm, vme_conv_cyc_post;
}

// Scratch and persistent buffers for mock context
int8_t scratch_buffer[262144] __attribute__((section(".data"), aligned(16)))    = {0};
int8_t persistent_buffer[262144] __attribute__((section(".data"), aligned(16))) = {0};
size_t persistent_offset                                                        = 0;

TfLiteStatus MockRequestScratchBuffer(TfLiteContext *context, size_t bytes, int *buffer_idx) {
  *buffer_idx = 0;  // Only one scratch buffer supported for now
  return kTfLiteOk;
}

void *MockGetScratchBuffer(TfLiteContext *context, int buffer_idx) { return scratch_buffer; }

void *MockAllocatePersistentBuffer(TfLiteContext *context, size_t bytes) {
  void *ptr = persistent_buffer + persistent_offset;
  persistent_offset += (bytes + 15) & ~15;
  return ptr;
}

__attribute__((used, retain)) void run_ref() {
  heartbeat = 0x11;
  tflite::ConvParams params;
  params.stride_width             = params_stride_width;
  params.stride_height            = params_stride_height;
  params.dilation_width_factor    = 1;
  params.dilation_height_factor   = 1;
  params.padding_values.width     = params_padding_width;
  params.padding_values.height    = params_padding_height;
  params.input_offset             = params_input_offset;
  params.output_offset            = params_output_offset;
  params.quantized_activation_min = params_activation_min;
  params.quantized_activation_max = params_activation_max;

  uint64_t start = mcycle_read();
  tflite::reference_integer_ops::ConvPerChannel(
      params, per_channel_multiplier, per_channel_shift, tflite::RuntimeShape(4, input_dims),
      input_data, tflite::RuntimeShape(4, filter_dims), filter_data,
      tflite::RuntimeShape(4, bias_dims), bias_data, tflite::RuntimeShape(4, output_dims),
      output_data_ref);
  ref_cycles = mcycle_read() - start;
  heartbeat  = 0x12;
}

__attribute__((used, retain)) void run_optimized() {
  heartbeat = 0x21;
  tflite::ConvParams params;
  params.stride_width             = params_stride_width;
  params.stride_height            = params_stride_height;
  params.dilation_width_factor    = 1;
  params.dilation_height_factor   = 1;
  params.padding_values.width     = params_padding_width;
  params.padding_values.height    = params_padding_height;
  params.input_offset             = params_input_offset;
  params.output_offset            = params_output_offset;
  params.quantized_activation_min = params_activation_min;
  params.quantized_activation_max = params_activation_max;

  TfLiteContext context;
  context.GetScratchBuffer            = MockGetScratchBuffer;
  context.RequestScratchBufferInArena = MockRequestScratchBuffer;
  context.AllocatePersistentBuffer    = MockAllocatePersistentBuffer;

  OpDataConvCustom data;
  memset(&data, 0, sizeof(data));
  data.per_channel_output_multiplier = per_channel_multiplier;
  data.per_channel_output_shift      = per_channel_shift;
  data.output_activation_min         = params_activation_min;
  data.output_activation_max         = params_activation_max;

  // Some kernels need these pre-populated or will try to allocate them
  data.accs_buffer_index          = 0;
  data.tiled_input_buffer_index   = 0;
  data.generic_tiled_buffer_index = 0;

  int input_depth   = input_dims[3];
  int output_depth  = output_dims[3];
  int filter_height = filter_dims[1];
  int filter_width  = filter_dims[2];

  persistent_offset = 0;

  if (filter_height == 4 && filter_width == 4 && input_depth == 48 && output_depth == 48) {
    size_t repacked_weights_size =
        output_depth * filter_height * filter_width * input_depth * sizeof(int16_t);
    data.repacked_weights =
        (int16_t *)MockAllocatePersistentBuffer(&context, repacked_weights_size);
    data.weight_sums =
        (int32_t *)MockAllocatePersistentBuffer(&context, output_depth * sizeof(int32_t));
    RepackWeightsD48(filter_data, data.repacked_weights, data.weight_sums, output_depth,
                     filter_height, filter_width, input_depth);
  } else if (filter_height == 4 && filter_width == 4) {
    size_t repacked_size          = output_depth * filter_height * filter_width * input_depth;
    data.repacked_weights_generic = (int8_t *)MockAllocatePersistentBuffer(&context, repacked_size);
    int8_t *dst                   = data.repacked_weights_generic;
    for (int ky = 0; ky < filter_height; ++ky) {
      for (int kx = 0; kx < filter_width; ++kx) {
        for (int ic = 0; ic < input_depth; ++ic) {
          for (int oc = 0; oc < output_depth; ++oc) {
            int src_idx = oc * (filter_height * filter_width * input_depth) +
                          ky * (filter_width * input_depth) + kx * input_depth + ic;
            *dst++ = filter_data[src_idx];
          }
        }
      }
    }
  }

  uint64_t start = mcycle_read();
  ConvPerChannel(params, data, per_channel_multiplier, per_channel_shift, &context,
                 tflite::RuntimeShape(4, input_dims), input_data,
                 tflite::RuntimeShape(4, filter_dims), filter_data,
                 tflite::RuntimeShape(4, bias_dims), bias_data,
                 tflite::RuntimeShape(4, output_dims), output_data);
  opt_cycles = mcycle_read() - start;
  heartbeat  = 0x22;
}

// Our Conv2D on the matrix engine. Runs after the official one, so it reuses
// the mock scratch/persistent buffers (the official outputs are already written).
__attribute__((used, retain)) void run_vme() {
  heartbeat = 0x31;
  const int H = input_dims[1], W = input_dims[2], IC = input_dims[3];
  const int OC = filter_dims[0], KH = filter_dims[1], KW = filter_dims[2];
  const int OH = output_dims[1], OW = output_dims[2];
  int8_t *wp     = persistent_buffer;              // packed weights
  int8_t *wtmp   = persistent_buffer + 131072;     // W[k][oc] temporary
  int8_t *apack  = scratch_buffer;                 // packed activations
  int32_t *acc   = (int32_t *)(scratch_buffer + 131072);
  int8_t *im2col = scratch_buffer + 196608;
  vme_conv_prepare(H, W, IC, OC, KH, KW, OH, OW, params_stride_height, params_stride_width,
                   params_padding_height, params_padding_width, params_input_offset,
                   params_output_offset, params_activation_min, params_activation_max,
                   filter_data, bias_data, per_channel_multiplier, per_channel_shift, wp, wtmp,
                   vme_bias2, vme_lsh, vme_rsh, apack, acc, im2col, vme_iy0, vme_ix0);
  uint64_t start = mcycle_read();
  vme_conv_eval(input_data, output_data_vme);
  vme_cycles      = mcycle_read() - start;
  vme_pack_cycles = vme_conv_cyc_pack;
  vme_gemm_cycles = vme_conv_cyc_gemm;
  vme_post_cycles = vme_conv_cyc_post;
  heartbeat       = 0x32;
}

__attribute__((interrupt)) void lz_trap(void) {
  asm volatile("csrr %0, mcause\n csrr %1, mepc" : "=r"(trap_cause), "=r"(trap_pc));
  asm volatile(".word 0x08000073");  // mpause: halt
}

__attribute__((used, retain)) void run_verify() {
  asm volatile("csrw mtvec, %0" ::"r"((uint32_t)(&lz_trap)));
  if (run_mask & 1) run_ref();
  if (run_mask & 2) run_optimized();
  if (run_mask & 4) run_vme();
}

void (*impl)() __attribute__((section(".data"), used)) = run_verify;

int main(void) {
  impl();
  return 0;
}
}
