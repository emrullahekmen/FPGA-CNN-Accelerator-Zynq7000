#include <stdint.h>
#include <stdlib.h>

#include "xparameters.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xil_cache.h"

#include "cnn_weights.h"
#include "mnist_10_samples.h"

#define CONV2_ACCEL_BASEADDR   XPAR_CONV2_ACCEL_0_BASEADDR

// HLS register offsets
#define REG_AP_CTRL            0x00
#define REG_INPUT              0x10
#define REG_WEIGHTS            0x1C
#define REG_BIAS               0x28
#define REG_OUTPUT             0x34

// ap_ctrl_hs bits
#define AP_START               0x01
#define AP_DONE                0x02
#define AP_IDLE                0x04
#define AP_READY               0x08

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

// ap_fixed<16,6> compatible fixed-point format
// 10 fractional bits
#define FIXED_SHIFT            10
#define FIXED_SCALE            1024

#define COMPARE_TOLERANCE      2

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

static int16_t conv1_w_q[CONV1_OUT_CH][1][3][3]
    __attribute__((aligned(64)));

static int16_t conv1_b_q[CONV1_OUT_CH]
    __attribute__((aligned(64)));

static int16_t conv1_out_q[CONV1_OUT_CH][CONV1_OUT_H][CONV1_OUT_W]
    __attribute__((aligned(64)));

static int16_t pool1_out_q[CONV2_IN_CH][CONV2_IN_H][CONV2_IN_W]
    __attribute__((aligned(64)));

static int16_t conv2_w_q[CONV2_OUT_CH][CONV2_IN_CH][CONV2_K][CONV2_K]
    __attribute__((aligned(64)));

static int16_t conv2_b_q[CONV2_OUT_CH]
    __attribute__((aligned(64)));

static int16_t conv2_sw_q[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
    __attribute__((aligned(64)));

static int16_t conv2_hw_q[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
    __attribute__((aligned(64)));

static int16_t pool2_out_q[CONV2_OUT_CH][POOL2_H][POOL2_W]
    __attribute__((aligned(64)));

static float flatten_f[FLATTEN_SIZE]
    __attribute__((aligned(64)));

static float fc_out[NUM_CLASSES]
    __attribute__((aligned(64)));

static uint64_t hw_core_cycles = 0;

// ------------------------------------------------------------
// Timer helpers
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

static int abs_int(int x)
{
    return (x < 0) ? -x : x;
}

static void write_addr_reg(uint32_t offset, uintptr_t addr)
{
    Xil_Out32(CONV2_ACCEL_BASEADDR + offset, (uint32_t)addr);

    // Upper 32-bit address = 0 for Zynq-7000
    Xil_Out32(CONV2_ACCEL_BASEADDR + offset + 4, 0x00000000U);
}

// ------------------------------------------------------------
// Prepare fixed-point weights once
// ------------------------------------------------------------

static void prepare_fixed_point_weights(void)
{
    for (int oc = 0; oc < CONV1_OUT_CH; oc++) {
        conv1_b_q[oc] = float_to_q10(conv1_b[oc]);

        for (int ky = 0; ky < 3; ky++) {
            for (int kx = 0; kx < 3; kx++) {
                conv1_w_q[oc][0][ky][kx] =
                    float_to_q10(conv1_w[oc][0][ky][kx]);
            }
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
// Load one MNIST sample to fixed-point input buffer
// ------------------------------------------------------------

static void load_sample_to_input(int sample_idx)
{
    for (int y = 0; y < IMG_H; y++) {
        for (int x = 0; x < IMG_W; x++) {
            input_image_q[y][x] =
                float_to_q10(mnist_10_samples[sample_idx][y][x]);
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

                int16_t sum = conv1_b_q[oc];

                for (int ky = 0; ky < 3; ky++) {
                    for (int kx = 0; kx < 3; kx++) {
                        int16_t mul = qmul(
                            input_image_q[oy + ky][ox + kx],
                            conv1_w_q[oc][0][ky][kx]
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

                conv2_sw_q[oc][oy][ox] = (sum < 0) ? 0 : sum;
            }
        }
    }
}

// ------------------------------------------------------------
// FPGA Conv2 accelerator
// ------------------------------------------------------------

static int run_conv2_accelerator(void)
{
    Xil_DCacheFlushRange((UINTPTR)pool1_out_q, sizeof(pool1_out_q));
    Xil_DCacheFlushRange((UINTPTR)conv2_w_q, sizeof(conv2_w_q));
    Xil_DCacheFlushRange((UINTPTR)conv2_b_q, sizeof(conv2_b_q));
    Xil_DCacheFlushRange((UINTPTR)conv2_hw_q, sizeof(conv2_hw_q));

    write_addr_reg(REG_INPUT,   (uintptr_t)pool1_out_q);
    write_addr_reg(REG_WEIGHTS, (uintptr_t)conv2_w_q);
    write_addr_reg(REG_BIAS,    (uintptr_t)conv2_b_q);
    write_addr_reg(REG_OUTPUT,  (uintptr_t)conv2_hw_q);

    uint64_t hw_start = global_timer_read();

    Xil_Out32(CONV2_ACCEL_BASEADDR + REG_AP_CTRL, AP_START);

    uint32_t timeout = 0;
    uint32_t ctrl = 0;

    while (timeout < 100000000U) {
        ctrl = Xil_In32(CONV2_ACCEL_BASEADDR + REG_AP_CTRL);

        if (ctrl & AP_DONE) {
            break;
        }

        timeout++;
    }

    uint64_t hw_end = global_timer_read();
    hw_core_cycles = hw_end - hw_start;

    if (timeout >= 100000000U) {
        xil_printf("ERROR: Accelerator timeout!\r\n");
        xil_printf("CTRL last value: 0x%08X\r\n", ctrl);
        return -1;
    }

    Xil_DCacheInvalidateRange((UINTPTR)conv2_hw_q, sizeof(conv2_hw_q));

    return 0;
}

// ------------------------------------------------------------
// Compare SW Conv2 and HW Conv2 outputs
// ------------------------------------------------------------

static int compare_conv2_sw_hw(void)
{
    int errors = 0;

    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV2_OUT_H; oy++) {
            for (int ox = 0; ox < CONV2_OUT_W; ox++) {

                int ref = conv2_sw_q[oc][oy][ox];
                int hw  = conv2_hw_q[oc][oy][ox];
                int diff = abs_int(ref - hw);

                if (diff > COMPARE_TOLERANCE) {
                    errors++;
                }
            }
        }
    }

    return errors;
}

// ------------------------------------------------------------
// ARM MaxPool2 fixed-point
// Select source: 0 = SW Conv2 output, 1 = HW Conv2 output
// ------------------------------------------------------------

static void maxpool2_sw(int use_hw_conv2)
{
    for (int c = 0; c < CONV2_OUT_CH; c++) {
        for (int oy = 0; oy < POOL2_H; oy++) {
            for (int ox = 0; ox < POOL2_W; ox++) {

                int iy = oy * 2;
                int ix = ox * 2;

                int16_t max_val;

                if (use_hw_conv2) {
                    max_val = conv2_hw_q[c][iy][ix];
                } else {
                    max_val = conv2_sw_q[c][iy][ix];
                }

                for (int ky = 0; ky < 2; ky++) {
                    for (int kx = 0; kx < 2; kx++) {

                        int16_t val;

                        if (use_hw_conv2) {
                            val = conv2_hw_q[c][iy + ky][ix + kx];
                        } else {
                            val = conv2_sw_q[c][iy + ky][ix + kx];
                        }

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
// Run ARM-only fixed-point CNN inference for current input
// ------------------------------------------------------------

static int run_arm_only_inference(uint32_t *total_us, uint32_t *conv2_us)
{
    uint64_t total_start = global_timer_read();

    conv1_relu_sw();
    maxpool1_sw();

    uint64_t conv2_start = global_timer_read();
    conv2_relu_sw();
    uint64_t conv2_end = global_timer_read();

    maxpool2_sw(0);
    flatten_sw();
    fully_connected_sw();

    int pred = argmax_sw();

    uint64_t total_end = global_timer_read();

    *total_us = cycles_to_us(total_end - total_start);
    *conv2_us = cycles_to_us(conv2_end - conv2_start);

    return pred;
}

// ------------------------------------------------------------
// Run ARM + FPGA CNN inference for current input
// ------------------------------------------------------------

static int run_arm_fpga_inference(uint32_t *total_us,
                                  uint32_t *hw_core_us,
                                  uint32_t *hw_total_us)
{
    uint64_t total_start = global_timer_read();

    conv1_relu_sw();
    maxpool1_sw();

    uint64_t hw_total_start = global_timer_read();
    int status = run_conv2_accelerator();
    uint64_t hw_total_end = global_timer_read();

    if (status != 0) {
        *total_us = 0;
        *hw_core_us = 0;
        *hw_total_us = 0;
        return -1;
    }

    maxpool2_sw(1);
    flatten_sw();
    fully_connected_sw();

    int pred = argmax_sw();

    uint64_t total_end = global_timer_read();

    *total_us = cycles_to_us(total_end - total_start);
    *hw_core_us = cycles_to_us(hw_core_cycles);
    *hw_total_us = cycles_to_us(hw_total_end - hw_total_start);

    return pred;
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main()
{
    xil_printf("\r\n====================================\r\n");
    xil_printf("10-Sample ARM-only vs ARM+FPGA Test\r\n");
    xil_printf("====================================\r\n");

    xil_printf("Conv2 base address: 0x%08X\r\n", CONV2_ACCEL_BASEADDR);

    global_timer_enable();

    xil_printf("Preparing fixed-point weights...\r\n");
    prepare_fixed_point_weights();

    uint32_t sum_arm_only_total_us = 0;
    uint32_t sum_arm_only_conv2_us = 0;

    uint32_t sum_arm_fpga_total_us = 0;
    uint32_t sum_hw_core_us = 0;
    uint32_t sum_hw_total_us = 0;

    int arm_only_correct = 0;
    int arm_fpga_correct = 0;
    int same_prediction_count = 0;
    int conv2_match_count = 0;

    xil_printf("\r\nSample-by-sample results:\r\n");

    for (int s = 0; s < NUM_TEST_SAMPLES; s++) {

        int label = mnist_10_labels[s];

        uint32_t arm_only_total_us = 0;
        uint32_t arm_only_conv2_us = 0;

        uint32_t arm_fpga_total_us = 0;
        uint32_t hw_core_us = 0;
        uint32_t hw_total_us = 0;

        // ARM-only run
        load_sample_to_input(s);
        int pred_arm = run_arm_only_inference(
            &arm_only_total_us,
            &arm_only_conv2_us
        );

        // ARM + FPGA run
        load_sample_to_input(s);
        int pred_hw = run_arm_fpga_inference(
            &arm_fpga_total_us,
            &hw_core_us,
            &hw_total_us
        );

        int conv2_errors = compare_conv2_sw_hw();

        if (pred_arm == label) {
            arm_only_correct++;
        }

        if (pred_hw == label) {
            arm_fpga_correct++;
        }

        if (pred_arm == pred_hw) {
            same_prediction_count++;
        }

        if (conv2_errors == 0) {
            conv2_match_count++;
        }

        sum_arm_only_total_us += arm_only_total_us;
        sum_arm_only_conv2_us += arm_only_conv2_us;

        sum_arm_fpga_total_us += arm_fpga_total_us;
        sum_hw_core_us += hw_core_us;
        sum_hw_total_us += hw_total_us;

        xil_printf("Sample %d | Label=%d | ARM=%d | HW=%d | Conv2Err=%d | ARM_total=%d us | HW_total=%d us\r\n",
                   s,
                   label,
                   pred_arm,
                   pred_hw,
                   conv2_errors,
                   (int)arm_only_total_us,
                   (int)arm_fpga_total_us);
    }

    uint32_t avg_arm_only_total_us = sum_arm_only_total_us / NUM_TEST_SAMPLES;
    uint32_t avg_arm_only_conv2_us = sum_arm_only_conv2_us / NUM_TEST_SAMPLES;

    uint32_t avg_arm_fpga_total_us = sum_arm_fpga_total_us / NUM_TEST_SAMPLES;
    uint32_t avg_hw_core_us = sum_hw_core_us / NUM_TEST_SAMPLES;
    uint32_t avg_hw_total_us = sum_hw_total_us / NUM_TEST_SAMPLES;

    uint32_t conv2_speedup_x100 =
        (avg_arm_only_conv2_us * 100U) / avg_hw_total_us;

    uint32_t full_speedup_x100 =
        (avg_arm_only_total_us * 100U) / avg_arm_fpga_total_us;

    xil_printf("\r\n====================================\r\n");
    xil_printf("10-Sample Summary\r\n");
    xil_printf("====================================\r\n");

    xil_printf("ARM-only correct        = %d / %d\r\n",
               arm_only_correct, NUM_TEST_SAMPLES);

    xil_printf("ARM+FPGA correct        = %d / %d\r\n",
               arm_fpga_correct, NUM_TEST_SAMPLES);

    xil_printf("Same predictions        = %d / %d\r\n",
               same_prediction_count, NUM_TEST_SAMPLES);

    xil_printf("Conv2 HW/SW exact match = %d / %d\r\n",
               conv2_match_count, NUM_TEST_SAMPLES);

    xil_printf("\r\nAverage Timing Results:\r\n");
    xil_printf("Avg ARM-only Conv2 time      = %d us\r\n",
               (int)avg_arm_only_conv2_us);

    xil_printf("Avg FPGA Conv2 core time     = %d us\r\n",
               (int)avg_hw_core_us);

    xil_printf("Avg FPGA Conv2 total time    = %d us\r\n",
               (int)avg_hw_total_us);

    xil_printf("Avg ARM-only inference time  = %d us\r\n",
               (int)avg_arm_only_total_us);

    xil_printf("Avg ARM+FPGA inference time  = %d us\r\n",
               (int)avg_arm_fpga_total_us);

    xil_printf("\nSpeedup Results:\r\n");
    xil_printf("Conv2 speedup x100           = %d\r\n",
               (int)conv2_speedup_x100);

    xil_printf("Conv2 speedup approx         = %d.%02d x\r\n",
               (int)(conv2_speedup_x100 / 100U),
               (int)(conv2_speedup_x100 % 100U));

    xil_printf("Full inference speedup x100  = %d\r\n",
               (int)full_speedup_x100);

    xil_printf("Full inference speedup approx= %d.%02d x\r\n",
               (int)(full_speedup_x100 / 100U),
               (int)(full_speedup_x100 % 100U));

    while (1);

    return 0;
}