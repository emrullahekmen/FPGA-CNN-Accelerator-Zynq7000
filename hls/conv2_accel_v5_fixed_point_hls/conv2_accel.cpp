#include "conv2_accel.h"

// ============================================================
// Conv2 + ReLU Accelerator
//
// Input : input[8][13][13]
// Weight: weights[16][8][3][3]
// Bias  : bias[16]
// Output: output[16][11][11]
//
// Operation:
// output[oc][oy][ox] = ReLU(
//     bias[oc] +
//     sum over ic, ky, kx:
//     input[ic][oy + ky][ox + kx] * weights[oc][ic][ky][kx]
// )
// ============================================================

void conv2_accel(
    data_t input[CONV2_IN_CH][CONV2_IN_H][CONV2_IN_W],
    data_t weights[CONV2_OUT_CH][CONV2_IN_CH][CONV2_K][CONV2_K],
    data_t bias[CONV2_OUT_CH],
    data_t output[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
)
{
#pragma HLS INTERFACE m_axi     port=input   offset=slave bundle=gmem0
#pragma HLS INTERFACE m_axi     port=weights offset=slave bundle=gmem1
#pragma HLS INTERFACE m_axi     port=bias    offset=slave bundle=gmem2
#pragma HLS INTERFACE m_axi     port=output  offset=slave bundle=gmem3

#pragma HLS INTERFACE s_axilite port=input   bundle=control
#pragma HLS INTERFACE s_axilite port=weights bundle=control
#pragma HLS INTERFACE s_axilite port=bias    bundle=control
#pragma HLS INTERFACE s_axilite port=output  bundle=control
#pragma HLS INTERFACE s_axilite port=return  bundle=control

    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV2_OUT_H; oy++) {
            for (int ox = 0; ox < CONV2_OUT_W; ox++) {

#pragma HLS PIPELINE II=1

                data_t sum = bias[oc];

                for (int ic = 0; ic < CONV2_IN_CH; ic++) {
                    for (int ky = 0; ky < CONV2_K; ky++) {
                        for (int kx = 0; kx < CONV2_K; kx++) {
                            sum += input[ic][oy + ky][ox + kx] *
                                   weights[oc][ic][ky][kx];
                        }
                    }
                }

                // ReLU
                if (sum < 0) {
                    output[oc][oy][ox] = 0;
                } else {
                    output[oc][oy][ox] = sum;
                }
            }
        }
    }
}
