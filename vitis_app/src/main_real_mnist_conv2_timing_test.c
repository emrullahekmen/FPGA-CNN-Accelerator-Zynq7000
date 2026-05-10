#include <stdint.h>
#include <stdlib.h>

#include "xparameters.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xil_cache.h"

#include "cnn_weights.h"
#include "mnist_sample.h"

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

// ap_fixed<16,6> => 10 fractional bits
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

static int16_t conv1_out_q[CONV1_OUT_CH][CONV1_OUT_H][CONV1_OUT_W]
    __attribute__((aligned(64)));

static int16_t pool1_out_q[CONV2_IN_CH][CONV2_IN_H][CONV2_IN_W]
    __attribute__((aligned(64)));

static int16_t conv2_w_q[CONV2_OUT_CH][CONV2_IN_CH][CONV2_K][CONV2_K]
    __attribute__((aligned(64)));

static int16_t conv2_b_q[CONV2_OUT_CH]
    __attribute__((aligned(64)));

static int16_t conv2_hw_q[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
    __attribute__((aligned(64)));

static int16_t conv2_ref_q[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
    __attribute__((aligned(64)));

static uint64_t hw_core_cycles = 0;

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

    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV2_OUT_H; oy++) {
            for (int ox = 0; ox < CONV2_OUT_W; ox++) {
                conv2_hw_q[oc][oy][ox] = 0;
                conv2_ref_q[oc][oy][ox] = 0;
            }
        }
    }
}

// ------------------------------------------------------------
// Software Conv1 + ReLU fixed-point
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
// Software MaxPool1 fixed-point
// 2x2, stride 2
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
// Software Conv2 + ReLU fixed-point reference
// ------------------------------------------------------------

static void conv2_relu_sw_ref(void)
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

                conv2_ref_q[oc][oy][ox] = (sum < 0) ? 0 : sum;
            }
        }
    }
}

// ------------------------------------------------------------
// Run hardware Conv2 accelerator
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

    xil_printf("pool1_out_q address: 0x%08X\r\n",
                (uint32_t)(uintptr_t)pool1_out_q);
    xil_printf("conv2_w_q   address: 0x%08X\r\n",
                (uint32_t)(uintptr_t)conv2_w_q);
    xil_printf("conv2_b_q   address: 0x%08X\r\n",
                (uint32_t)(uintptr_t)conv2_b_q);
    xil_printf("conv2_hw_q  address: 0x%08X\r\n",
                (uint32_t)(uintptr_t)conv2_hw_q);

    uint32_t ctrl_before = Xil_In32(CONV2_ACCEL_BASEADDR + REG_AP_CTRL);
    xil_printf("CTRL before start: 0x%08X\r\n", ctrl_before);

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

    xil_printf("Accelerator done.\r\n");
    xil_printf("CTRL after done: 0x%08X\r\n", ctrl);

    Xil_DCacheInvalidateRange((UINTPTR)conv2_hw_q, sizeof(conv2_hw_q));

    return 0;
}

// ------------------------------------------------------------
// Compare hardware output with software reference
// ------------------------------------------------------------

static int compare_outputs(void)
{
    int errors = 0;
    int max_diff = 0;

    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV2_OUT_H; oy++) {
            for (int ox = 0; ox < CONV2_OUT_W; ox++) {

                int ref = conv2_ref_q[oc][oy][ox];
                int hw  = conv2_hw_q[oc][oy][ox];
                int diff = abs_int(ref - hw);

                if (diff > max_diff) {
                    max_diff = diff;
                }

                if (diff > COMPARE_TOLERANCE) {
                    if (errors < 10) {
                        xil_printf(
                            "Mismatch oc=%d oy=%d ox=%d ref=%d hw=%d diff=%d\r\n",
                            oc, oy, ox, ref, hw, diff
                        );
                    }

                    errors++;
                }
            }
        }
    }

    xil_printf("Max raw difference = %d\r\n", max_diff);
    xil_printf("Total mismatches   = %d\r\n", errors);

    return errors;
}

// ------------------------------------------------------------
// Main
// ------------------------------------------------------------

int main()
{
    xil_printf("\r\n====================================\r\n");
    xil_printf("Real MNIST Conv2 HW Timing Test\r\n");
    xil_printf("====================================\r\n");

    xil_printf("Conv2 base address: 0x%08X\r\n", CONV2_ACCEL_BASEADDR);

    global_timer_enable();

    prepare_fixed_point_data();

    xil_printf("Running SW Conv1 + ReLU...\r\n");
    conv1_relu_sw();

    xil_printf("Running SW MaxPool1...\r\n");
    maxpool1_sw();

    xil_printf("Running SW Conv2 reference...\r\n");

    uint64_t sw_conv2_start = global_timer_read();
    conv2_relu_sw_ref();
    uint64_t sw_conv2_end = global_timer_read();

    uint64_t sw_conv2_cycles = sw_conv2_end - sw_conv2_start;
    uint32_t sw_conv2_us = cycles_to_us(sw_conv2_cycles);

    xil_printf("Running HW Conv2 accelerator...\r\n");

    uint64_t hw_total_start = global_timer_read();
    int status = run_conv2_accelerator();
    uint64_t hw_total_end = global_timer_read();

    uint64_t hw_total_cycles = hw_total_end - hw_total_start;
    uint32_t hw_total_us = cycles_to_us(hw_total_cycles);
    uint32_t hw_core_us = cycles_to_us(hw_core_cycles);

    if (status != 0) {
        xil_printf("HW accelerator failed.\r\n");
        while (1);
    }

    xil_printf("\r\nSample outputs:\r\n");
    xil_printf("ref[0][0][0] = %d\r\n", conv2_ref_q[0][0][0]);
    xil_printf("hw [0][0][0] = %d\r\n", conv2_hw_q[0][0][0]);

    xil_printf("ref[1][0][0] = %d\r\n", conv2_ref_q[1][0][0]);
    xil_printf("hw [1][0][0] = %d\r\n", conv2_hw_q[1][0][0]);

    xil_printf("ref[2][0][0] = %d\r\n", conv2_ref_q[2][0][0]);
    xil_printf("hw [2][0][0] = %d\r\n", conv2_hw_q[2][0][0]);

    xil_printf("\r\nComparing HW output with SW reference...\r\n");
    int errors = compare_outputs();

    xil_printf("\r\nTiming Results:\r\n");
    xil_printf("SW Conv2 reference time      = %d us\r\n", (int)sw_conv2_us);
    xil_printf("HW Conv2 core time           = %d us\r\n", (int)hw_core_us);
    xil_printf("HW Conv2 total call time     = %d us\r\n", (int)hw_total_us);

    if (hw_core_us > 0) {
        uint32_t speedup_x100 = (sw_conv2_us * 100U) / hw_core_us;

        xil_printf("Conv2 speedup core x100      = %d\r\n",
                    (int)speedup_x100);

        xil_printf("Conv2 speedup approx         = %d.%02d x\r\n",
                    (int)(speedup_x100 / 100U),
                    (int)(speedup_x100 % 100U));
    }

    if (errors == 0) {
        xil_printf("\r\nTEST PASSED: Real MNIST HW Conv2 matches SW reference.\r\n");
    } else {
        xil_printf("\r\nTEST FAILED: Real MNIST HW Conv2 mismatch.\r\n");
    }

    while (1);

    return 0;
}