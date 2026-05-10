#ifndef CONV2_ACCEL_H
#define CONV2_ACCEL_H

#include <ap_fixed.h>

// ============================================================
// Conv2 Accelerator Fixed Parameters
// CNN structure:
// pool1_out[8][13][13]
// conv2_w[16][8][3][3]
// conv2_b[16]
// conv2_out[16][11][11]
// ============================================================

#define CONV2_IN_CH      8
#define CONV2_OUT_CH     16

#define CONV2_IN_H       13
#define CONV2_IN_W       13

#define CONV2_K          3

#define CONV2_OUT_H      11
#define CONV2_OUT_W      11

// ============================================================
// Fixed-point data type
//
// ap_fixed<TOTAL_BITS, INTEGER_BITS>
//
// TOTAL_BITS   = 16
// INTEGER_BITS = 6
// Fraction bits = 16 - 6 = 10
//
// This is roughly Q6.10 signed fixed-point.
// Range is approximately:
// -32 to +31.999
// ============================================================

typedef ap_fixed<16, 6> data_t;

// Top-level HLS function
void conv2_accel(
    data_t input[CONV2_IN_CH][CONV2_IN_H][CONV2_IN_W],
    data_t weights[CONV2_OUT_CH][CONV2_IN_CH][CONV2_K][CONV2_K],
    data_t bias[CONV2_OUT_CH],
    data_t output[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
);

#endif
