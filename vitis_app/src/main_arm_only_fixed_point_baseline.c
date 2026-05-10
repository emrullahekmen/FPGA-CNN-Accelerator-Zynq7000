#include <stdint.h>
#include <stdlib.h>

#include "xil_io.h"
#include "xil_printf.h"

#include "cnn_weights.h"
#include "mnist_sample.h"

// CNN dimensions
#define IMG_H                  28
#define IMG_W                  28

#define CONV1_OUT_CH           8
#define CONV1_OUT_H            26
#define CONV1_OUT_W            26

#define POOL1_H                13
#define POOL1_W                13

#define CONV2_IN_CH            8
#define CONV2_OUT_CH           16
#define CONV2_IN_H             13
#define CONV2_IN_W             13
#define CONV2_K                3
#define CONV2_OUT_H            11
#define CONV2_OUT_W            11

#define POOL2_H                5
#define POOL2_W                5

#define FLATTEN_SIZE           400
#define NUM_CLASSES            10

// ap_fixed<16,6> compatible format
// 10 fractional bits
#define FIXED_SHIFT            10
#define FIXED_SCALE            1024

#define EXPECTED_LABEL         7

// Zynq-7000 Global Timer registers
#define GTIMER_COUNTER_LOWER   0xF8F00200U
#define GTIMER_COUNTER_UPPER   0xF8F00204U
#define GTIMER_CONTROL         0xF8F00208U

#define CPU_FREQ_HZ            650000000ULL
#define GTIMER_FREQ_HZ         (CPU_FREQ_HZ / 2ULL)

// ------------------------------------------------------------
// Global buffers
// ------------------------------------------------------------

static int16_t input_image_q[IMG_H][IMG_W]
    __attribute__((aligned(64)));

static int16_t conv1_out_q[CONV1_OUT_CH][CONV1_OUT_H][CONV1_OUT_W]
    __attribute__((aligned(64)));

static int16_t pool1_out_q[CONV2_IN_CH][CONV2_IN_H][CONV2_IN_W]
    __attribute__((aligned(64)));

static int16_t conv2_out_q[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
    __attribute__((aligned(64)));

static int16_t conv2_w_q[CONV2_OUT_CH][CONV2_IN_CH][CONV2_K][CONV2_K]
    __attribute__((aligned(64)));

static int16_t conv2_b_q[CONV2_OUT_CH]
    __attribute__((aligned(64)));

static int16_t pool2_out_q[CONV2_OUT_CH][POOL2_H][POOL2_W]
    __attribute__((aligned(64)));

static float flatten_f[FLATTEN_SIZE]
    __attribute__((aligned(64)));

static float fc_out[NUM_CLASSES]
    __attribute__((aligned(64)));

// ------------------------------------------------------------
// Global Timer helpers
// ------------------------------------------------------------

static void global_timer_enable(void)
{
    uint32_t control = Xil_In32(GTIMER_CONTROL);
    control |= 0x00000001U;
    Xil_Out32(GTIMER_CONTROL, control);
}

static uint64_t global_timer_read(void)
{
    uint32_t upper1, upper2, lower;

    do {
        upper1 = Xil_In32(GTIMER_COUNTER_UPPER);
        lower  = Xil_In32(GTIMER_COUNTER_LOWER);
        upper2 = Xil_In32(GTIMER_COUNTER_UPPER);
    } while (upper1 != upper2);

    return (((uint64_t)upper1) << 32) | lower;
}

static uint32_t cycles_to_us(uint64_t cycles)
{
    return (uint32_t)((cycles * 1000000ULL) / GTIMER_FREQ_HZ);
}

// ------------------------------------------------------------
// Fixed-point helpers
// ------------------------------------------------------------

static int16_t float_to_q10(float x)
{
    return (int16_t)(x * (float)FIXED_SCALE);
}

static float q10_to_float(int16_t x)
{
    return ((float)x) / (float)FIXED_SCALE;
}

static int16_t qmul(int16_t a, int16_t b)
{
    int32_t temp = (int32_t)a * (int32_t)b;
    return (int16_t)(temp >> FIXED_SHIFT);
}

static int16_t qadd(int16_t a, int16_t b)
{
    int32_t temp = (int32_t)a + (int32_t)b;
    return (int16_t)temp;
}

// ------------------------------------------------------------
// Prepare fixed-point input and Conv2 parameters
// ------------------------------------------------------------

static void prepare_fixed_point_data(void)
{
    for (int y = 0; y < IMG_H; y++) {
        for (int x = 0; x < IMG_W; x++) {
            input_image_q[y][x] = float_to_q10(mnist_sample[y][x]);
        }
    }

    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        conv2_b_q[oc] = float_to_q10(conv2_b[oc]);

        for (int ic = 0; ic < CONV2_IN_CH; ic++) {
            for (int ky = 0; ky < CONV2_K; ky++) {
                for (int kx = 0; kx < CONV2_K; kx++) {
                    conv2_w_q[oc][ic][ky][kx] =
                        float_to_q10(conv2_w[oc][ic][ky][kx]);
                }
            }
        }
    }
}

// ------------------------------------------------------------
// ARM Conv1 + ReLU fixed-point
// ------------------------------------------------------------

static void conv1_relu_sw(void)
{
    for (int oc = 0; oc < CONV1_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV1_OUT_H; oy++) {
            for (int ox = 0; ox < CONV1_OUT_W; ox++) {

                int16_t sum = float_to_q10(conv1_b[oc]);

                for (int ky = 0; ky < 3; ky++) {
                    for (int kx = 0; kx < 3; kx++) {
                        int16_t w = float_to_q10(conv1_w[oc][0][ky][kx]);

                        int16_t mul = qmul(
                            input_image_q[oy + ky][ox + kx],
                            w
                        );

                        sum = qadd(sum, mul);
                    }
                }

                conv1_out_q[oc][oy][ox] = (sum < 0) ? 0 : sum;
            }
        }
    }
}

// ------------------------------------------------------------
// ARM MaxPool1 fixed-point
// ------------------------------------------------------------

static void maxpool1_sw(void)
{
    for (int c = 0; c < CONV1_OUT_CH; c++) {
        for (int oy = 0; oy < POOL1_H; oy++) {
            for (int ox = 0; ox < POOL1_W; ox++) {

                int iy = oy * 2;
                int ix = ox * 2;

                int16_t max_val = conv1_out_q[c][iy][ix];

                for (int ky = 0; ky < 2; ky++) {
                    for (int kx = 0; kx < 2; kx++) {
                        int16_t val = conv1_out_q[c][iy + ky][ix + kx];

                        if (val > max_val) {
                            max_val = val;
                        }
                    }
                }

                pool1_out_q[c][oy][ox] = max_val;
            }
        }
    }
}

// ------------------------------------------------------------
// ARM Conv2 + ReLU fixed-point baseline
// ------------------------------------------------------------

static void conv2_relu_sw(void)
{
    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV2_OUT_H; oy++) {
            for (int ox = 0; ox < CONV2_OUT_W; ox++) {

                int16_t sum = conv2_b_q[oc];

                for (int ic = 0; ic < CONV2_IN_CH; ic++) {
                    for (int ky = 0; ky < CONV2_K; ky++) {
                        for (int kx = 0; kx < CONV2_K; kx++) {

                            int16_t mul = qmul(
                                pool1_out_q[ic][oy + ky][ox + kx],
                                conv2_w_q[oc][ic][ky][kx]
                            );

                            sum = qadd(sum, mul);
                        }
                    }
                }

                conv2_out_q[oc][oy][ox] = (sum < 0) ? 0 : sum;
            }
        }
    }
}

// ------------------------------------------------------------
// ARM MaxPool2 fixed-point
// ------------------------------------------------------------

static void maxpool2_sw(void)
{
    for (int c = 0; c < CONV2_OUT_CH; c++) {
        for (int oy = 0; oy < POOL2_H; oy++) {
            for (int ox = 0; ox < POOL2_W; ox++) {

                int iy = oy * 2;
                int ix = ox * 2;

                int16_t max_val = conv2_out_q[c][iy][ix];

                for (int ky = 0; ky < 2; ky++) {
                    for (int kx = 0; kx < 2; kx++) {
                        int16_t val = conv2_out_q[c][iy + ky][ix + kx];

                        if (val > max_val) {
                            max_val = val;
                        }
                    }
                }

                pool2_out_q[c][oy][ox] = max_val;
            }
        }
    }
}

// ------------------------------------------------------------
// ARM Flatten
// ------------------------------------------------------------

static void flatten_sw(void)
{
    int idx = 0;

    for (int c = 0; c < CONV2_OUT_CH; c++) {
        for (int y = 0; y < POOL2_H; y++) {
            for (int x = 0; x < POOL2_W; x++) {
                flatten_f[idx] = q10_to_float(pool2_out_q[c][y][x]);
                idx++;
            }
        }
    }
}

// ------------------------------------------------------------
// ARM Fully Connected float
// ------------------------------------------------------------

static void fully_connected_sw(void)
{
    for (int cls = 0; cls < NUM_CLASSES; cls++) {
        float sum = fc_b[cls];

        for (int i = 0; i < FLATTEN_SIZE; i++) {
            sum += flatten_f[i] * fc_w[cls][i];
        }

        fc_out[cls] = sum;
    }
}

// ------------------------------------------------------------
// Argmax
// ------------------------------------------------------------

static int argmax_sw(void)
{
    int best_idx = 0;
    float best_val = fc_out[0];

    for (int i = 1; i < NUM_CLASSES; i++) {
        if (fc_out[i] > best_val) {
            best_val = fc_out[i];
            best_idx = i;
        }
    }

    return best_idx;
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main()
{
    xil_printf("\r\n====================================\r\n");
    xil_printf("ARM-only Fixed-Point Full CNN Baseline\r\n");
    xil_printf("====================================\r\n");

    global_timer_enable();

    uint64_t prepare_start = global_timer_read();
    prepare_fixed_point_data();
    uint64_t prepare_end = global_timer_read();

    uint64_t conv1_start = global_timer_read();
    conv1_relu_sw();
    uint64_t conv1_end = global_timer_read();

    uint64_t pool1_start = global_timer_read();
    maxpool1_sw();
    uint64_t pool1_end = global_timer_read();

    uint64_t conv2_start = global_timer_read();
    conv2_relu_sw();
    uint64_t conv2_end = global_timer_read();

    uint64_t pool2_start = global_timer_read();
    maxpool2_sw();
    uint64_t pool2_end = global_timer_read();

    uint64_t flatten_start = global_timer_read();
    flatten_sw();
    uint64_t flatten_end = global_timer_read();

    uint64_t fc_start = global_timer_read();
    fully_connected_sw();
    uint64_t fc_end = global_timer_read();

    uint64_t argmax_start = global_timer_read();
    int prediction = argmax_sw();
    uint64_t argmax_end = global_timer_read();

    uint32_t prepare_us = cycles_to_us(prepare_end - prepare_start);
    uint32_t conv1_us   = cycles_to_us(conv1_end - conv1_start);
    uint32_t pool1_us   = cycles_to_us(pool1_end - pool1_start);
    uint32_t conv2_us   = cycles_to_us(conv2_end - conv2_start);
    uint32_t pool2_us   = cycles_to_us(pool2_end - pool2_start);
    uint32_t flatten_us = cycles_to_us(flatten_end - flatten_start);
    uint32_t fc_us      = cycles_to_us(fc_end - fc_start);
    uint32_t argmax_us  = cycles_to_us(argmax_end - argmax_start);

    uint32_t inference_us =
        conv1_us +
        pool1_us +
        conv2_us +
        pool2_us +
        flatten_us +
        fc_us +
        argmax_us;

    uint32_t total_with_prepare_us = inference_us + prepare_us;

    xil_printf("\r\nFC outputs x1000:\r\n");
    for (int i = 0; i < NUM_CLASSES; i++) {
        int scaled = (int)(fc_out[i] * 1000.0f);
        xil_printf("fc_out[%d] * 1000 = %d\r\n", i, scaled);
    }

    xil_printf("\r\nPrediction Results:\r\n");
    xil_printf("Expected label  = %d\r\n", EXPECTED_LABEL);
    xil_printf("Predicted label = %d\r\n", prediction);

    if (prediction == EXPECTED_LABEL) {
        xil_printf("Classification result = CORRECT\r\n");
    } else {
        xil_printf("Classification result = WRONG\r\n");
    }

    xil_printf("\r\nTiming Results:\r\n");
    xil_printf("Prepare fixed-point data time = %d us\r\n", (int)prepare_us);
    xil_printf("ARM Conv1 + ReLU time         = %d us\r\n", (int)conv1_us);
    xil_printf("ARM MaxPool1 time             = %d us\r\n", (int)pool1_us);
    xil_printf("ARM Conv2 + ReLU time         = %d us\r\n", (int)conv2_us);
    xil_printf("ARM MaxPool2 time             = %d us\r\n", (int)pool2_us);
    xil_printf("ARM Flatten time              = %d us\r\n", (int)flatten_us);
    xil_printf("ARM Fully Connected time      = %d us\r\n", (int)fc_us);
    xil_printf("ARM Argmax time               = %d us\r\n", (int)argmax_us);
    xil_printf("ARM-only inference time       = %d us\r\n", (int)inference_us);
    xil_printf("ARM-only total with prepare   = %d us\r\n", (int)total_with_prepare_us);

    while (1);

    return 0;
}