#include <stdint.h>
#include "xparameters.h"
#include "xil_io.h"
#include "xil_printf.h"
#include "xil_cache.h"

#define CONV2_ACCEL_BASEADDR   XPAR_CONV2_ACCEL_0_BASEADDR

// HLS control register offsets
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

// Conv2 dimensions
#define CONV2_IN_CH            8
#define CONV2_OUT_CH           16
#define CONV2_IN_H             13
#define CONV2_IN_W             13
#define CONV2_K                3
#define CONV2_OUT_H            11
#define CONV2_OUT_W            11

// ap_fixed<16,6> => 10 fractional bits
#define FIXED_SCALE            1024

// 64-byte alignment is useful for cache operations
static int16_t input_buf[CONV2_IN_CH][CONV2_IN_H][CONV2_IN_W]
    __attribute__((aligned(64)));

static int16_t weights_buf[CONV2_OUT_CH][CONV2_IN_CH][CONV2_K][CONV2_K]
    __attribute__((aligned(64)));

static int16_t bias_buf[CONV2_OUT_CH]
    __attribute__((aligned(64)));

static int16_t output_buf[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
    __attribute__((aligned(64)));

static int16_t output_ref[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
    __attribute__((aligned(64)));

static int16_t qmul(int16_t a, int16_t b)
{
    int32_t temp = (int32_t)a * (int32_t)b;
    return (int16_t)(temp >> 10);
}

static void write_addr_reg(uint32_t offset, uintptr_t addr)
{
    // Lower 32-bit address
    Xil_Out32(CONV2_ACCEL_BASEADDR + offset, (uint32_t)addr);

    // Upper 32-bit address = 0 on Zynq-7000 32-bit address space
    Xil_Out32(CONV2_ACCEL_BASEADDR + offset + 4, 0x00000000U);
}

static void init_test_data(void)
{
    // input = 1.0 => raw 1024
    for (int ic = 0; ic < CONV2_IN_CH; ic++) {
        for (int y = 0; y < CONV2_IN_H; y++) {
            for (int x = 0; x < CONV2_IN_W; x++) {
                input_buf[ic][y][x] = 1024;
            }
        }
    }

    // weight = 1/64 => raw 16
    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int ic = 0; ic < CONV2_IN_CH; ic++) {
            for (int ky = 0; ky < CONV2_K; ky++) {
                for (int kx = 0; kx < CONV2_K; kx++) {
                    weights_buf[oc][ic][ky][kx] = 16;
                }
            }
        }
    }

    // bias = 0
    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        bias_buf[oc] = 0;
    }

    // clear outputs
    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int y = 0; y < CONV2_OUT_H; y++) {
            for (int x = 0; x < CONV2_OUT_W; x++) {
                output_buf[oc][y][x] = 0;
                output_ref[oc][y][x] = 0;
            }
        }
    }
}

static void compute_reference(void)
{
    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV2_OUT_H; oy++) {
            for (int ox = 0; ox < CONV2_OUT_W; ox++) {

                int32_t sum = bias_buf[oc];

                for (int ic = 0; ic < CONV2_IN_CH; ic++) {
                    for (int ky = 0; ky < CONV2_K; ky++) {
                        for (int kx = 0; kx < CONV2_K; kx++) {
                            int16_t mul = qmul(
                                input_buf[ic][oy + ky][ox + kx],
                                weights_buf[oc][ic][ky][kx]
                            );
                            sum += mul;
                        }
                    }
                }

                if (sum < 0) {
                    output_ref[oc][oy][ox] = 0;
                } else {
                    output_ref[oc][oy][ox] = (int16_t)sum;
                }
            }
        }
    }
}

int main()
{
    xil_printf("\r\n====================================\r\n");
    xil_printf("Conv2 Accelerator HW Smoke Test\r\n");
    xil_printf("====================================\r\n");

    xil_printf("Base address: 0x%08X\r\n", CONV2_ACCEL_BASEADDR);

    init_test_data();
    compute_reference();

    xil_printf("Expected raw output[0][0][0] = %d\r\n", output_ref[0][0][0]);
    xil_printf("Expected milli value          = %d\r\n",
               (output_ref[0][0][0] * 1000) / FIXED_SCALE);

    // Flush input buffers from cache to DDR before accelerator reads them
    Xil_DCacheFlushRange((UINTPTR)input_buf, sizeof(input_buf));
    Xil_DCacheFlushRange((UINTPTR)weights_buf, sizeof(weights_buf));
    Xil_DCacheFlushRange((UINTPTR)bias_buf, sizeof(bias_buf));
    Xil_DCacheFlushRange((UINTPTR)output_buf, sizeof(output_buf));

    // Write buffer addresses to accelerator registers
    write_addr_reg(REG_INPUT,   (uintptr_t)input_buf);
    write_addr_reg(REG_WEIGHTS, (uintptr_t)weights_buf);
    write_addr_reg(REG_BIAS,    (uintptr_t)bias_buf);
    write_addr_reg(REG_OUTPUT,  (uintptr_t)output_buf);

    xil_printf("input_buf   address: 0x%08X\r\n", (uint32_t)(uintptr_t)input_buf);
    xil_printf("weights_buf address: 0x%08X\r\n", (uint32_t)(uintptr_t)weights_buf);
    xil_printf("bias_buf    address: 0x%08X\r\n", (uint32_t)(uintptr_t)bias_buf);
    xil_printf("output_buf  address: 0x%08X\r\n", (uint32_t)(uintptr_t)output_buf);

    uint32_t ctrl_before = Xil_In32(CONV2_ACCEL_BASEADDR + REG_AP_CTRL);
    xil_printf("CTRL before start: 0x%08X\r\n", ctrl_before);

    // Start accelerator
    Xil_Out32(CONV2_ACCEL_BASEADDR + REG_AP_CTRL, AP_START);

    // Wait for ap_done with timeout
    uint32_t timeout = 0;
    uint32_t ctrl = 0;

    while (timeout < 100000000U) {
        ctrl = Xil_In32(CONV2_ACCEL_BASEADDR + REG_AP_CTRL);
        if (ctrl & AP_DONE) {
            break;
        }
        timeout++;
    }

    if (timeout >= 100000000U) {
        xil_printf("ERROR: Accelerator timeout!\r\n");
        xil_printf("CTRL last value: 0x%08X\r\n", ctrl);
        while (1);
    }

    xil_printf("Accelerator done.\r\n");
    xil_printf("CTRL after done: 0x%08X\r\n", ctrl);

    // Invalidate output cache so ARM reads fresh data from DDR
    Xil_DCacheInvalidateRange((UINTPTR)output_buf, sizeof(output_buf));

    int errors = 0;

    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV2_OUT_H; oy++) {
            for (int ox = 0; ox < CONV2_OUT_W; ox++) {
                if (output_buf[oc][oy][ox] != output_ref[oc][oy][ox]) {
                    if (errors < 10) {
                        xil_printf("Mismatch oc=%d oy=%d ox=%d ref=%d hw=%d\r\n",
                                   oc, oy, ox,
                                   output_ref[oc][oy][ox],
                                   output_buf[oc][oy][ox]);
                    }
                    errors++;
                }
            }
        }
    }

    xil_printf("\r\nSample HW outputs:\r\n");
    xil_printf("output[0][0][0] = %d\r\n", output_buf[0][0][0]);
    xil_printf("output[1][0][0] = %d\r\n", output_buf[1][0][0]);
    xil_printf("output[2][0][0] = %d\r\n", output_buf[2][0][0]);
    xil_printf("output[3][0][0] = %d\r\n", output_buf[3][0][0]);

    xil_printf("\r\nTotal mismatches = %d\r\n", errors);

    if (errors == 0) {
        xil_printf("TEST PASSED: Hardware Conv2 output matches reference.\r\n");
    } else {
        xil_printf("TEST FAILED: Hardware Conv2 output mismatch.\r\n");
    }

    while (1);

    return 0;
}