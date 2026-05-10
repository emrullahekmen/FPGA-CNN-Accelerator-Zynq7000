#include <cstdio>
#include <cmath>

#include "conv2_accel.h"
#include "cnn_weights.h"
#include "mnist_sample.h"

// Convert data_t to double for printing/checking
static double to_double(data_t v)
{
    return (double)v;
}

// ============================================================
// Reference Conv1 + ReLU
// Input : input_image[28][28]
// Output: conv1_out[8][26][26]
// ============================================================
static void conv1_relu_ref(
    const data_t input[28][28],
    data_t output[8][26][26]
)
{
    for (int oc = 0; oc < 8; oc++) {
        for (int oy = 0; oy < 26; oy++) {
            for (int ox = 0; ox < 26; ox++) {

                data_t sum = (data_t)conv1_b[oc];

                for (int ky = 0; ky < 3; ky++) {
                    for (int kx = 0; kx < 3; kx++) {
                        sum += input[oy + ky][ox + kx] *
                               (data_t)conv1_w[oc][0][ky][kx];
                    }
                }

                output[oc][oy][ox] = (sum < 0) ? (data_t)0 : sum;
            }
        }
    }
}

// ============================================================
// Reference MaxPool1
// Input : conv1_out[8][26][26]
// Output: pool1_out[8][13][13]
// ============================================================
static void maxpool1_ref(
    const data_t input[8][26][26],
    data_t output[8][13][13]
)
{
    for (int c = 0; c < 8; c++) {
        for (int oy = 0; oy < 13; oy++) {
            for (int ox = 0; ox < 13; ox++) {

                int iy = oy * 2;
                int ix = ox * 2;

                data_t max_val = input[c][iy][ix];

                for (int ky = 0; ky < 2; ky++) {
                    for (int kx = 0; kx < 2; kx++) {
                        data_t val = input[c][iy + ky][ix + kx];
                        if (val > max_val) {
                            max_val = val;
                        }
                    }
                }

                output[c][oy][ox] = max_val;
            }
        }
    }
}

// ============================================================
// Reference Conv2 + ReLU
// Fixed-point golden model for conv2_accel.
// ============================================================
static void conv2_relu_ref(
    const data_t input[CONV2_IN_CH][CONV2_IN_H][CONV2_IN_W],
    data_t output[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W]
)
{
    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV2_OUT_H; oy++) {
            for (int ox = 0; ox < CONV2_OUT_W; ox++) {

                data_t sum = (data_t)conv2_b[oc];

                for (int ic = 0; ic < CONV2_IN_CH; ic++) {
                    for (int ky = 0; ky < CONV2_K; ky++) {
                        for (int kx = 0; kx < CONV2_K; kx++) {
                            sum += input[ic][oy + ky][ox + kx] *
                                   (data_t)conv2_w[oc][ic][ky][kx];
                        }
                    }
                }

                output[oc][oy][ox] = (sum < 0) ? (data_t)0 : sum;
            }
        }
    }
}

int main()
{
    static data_t input_image[28][28];

    static data_t conv1_out[8][26][26];
    static data_t pool1_out[CONV2_IN_CH][CONV2_IN_H][CONV2_IN_W];

    static data_t conv2_golden[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W];
    static data_t conv2_hw[CONV2_OUT_CH][CONV2_OUT_H][CONV2_OUT_W];

    static data_t conv2_w_local[CONV2_OUT_CH][CONV2_IN_CH][CONV2_K][CONV2_K];
    static data_t conv2_b_local[CONV2_OUT_CH];

    printf("=============================================\n");
    printf("Conv2 Fixed-Point Accelerator C Testbench\n");
    printf("=============================================\n");

    // Copy MNIST sample from float header to fixed-point local array
    for (int y = 0; y < 28; y++) {
        for (int x = 0; x < 28; x++) {
            input_image[y][x] = (data_t)mnist_sample[y][x];
        }
    }

    // Copy Conv2 weights/bias from float header to fixed-point local arrays
    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        conv2_b_local[oc] = (data_t)conv2_b[oc];

        for (int ic = 0; ic < CONV2_IN_CH; ic++) {
            for (int ky = 0; ky < CONV2_K; ky++) {
                for (int kx = 0; kx < CONV2_K; kx++) {
                    conv2_w_local[oc][ic][ky][kx] =
                        (data_t)conv2_w[oc][ic][ky][kx];
                }
            }
        }
    }

    // Software layers before Conv2, using fixed-point arithmetic
    conv1_relu_ref(input_image, conv1_out);
    maxpool1_ref(conv1_out, pool1_out);

    // Fixed-point golden Conv2
    conv2_relu_ref(pool1_out, conv2_golden);

    // HLS accelerator Conv2
    conv2_accel(
        pool1_out,
        conv2_w_local,
        conv2_b_local,
        conv2_hw
    );

    int error_count = 0;
    double checksum_golden = 0.0;
    double checksum_hw = 0.0;
    double max_abs_error = 0.0;

    const double EPSILON = 0.001;

    for (int oc = 0; oc < CONV2_OUT_CH; oc++) {
        for (int oy = 0; oy < CONV2_OUT_H; oy++) {
            for (int ox = 0; ox < CONV2_OUT_W; ox++) {

                double golden = to_double(conv2_golden[oc][oy][ox]);
                double hw = to_double(conv2_hw[oc][oy][ox]);

                checksum_golden += golden;
                checksum_hw += hw;

                double diff = std::fabs(golden - hw);

                if (diff > max_abs_error) {
                    max_abs_error = diff;
                }

                if (diff > EPSILON) {
                    if (error_count < 10) {
                        printf("Mismatch at oc=%d oy=%d ox=%d | golden=%f hw=%f diff=%f\n",
                               oc, oy, ox, golden, hw, diff);
                    }
                    error_count++;
                }
            }
        }
    }

    printf("\nSample outputs:\n");
    printf("golden[0][0][0] = %f\n", to_double(conv2_golden[0][0][0]));
    printf("hw    [0][0][0] = %f\n", to_double(conv2_hw[0][0][0]));

    printf("golden[1][0][0] = %f\n", to_double(conv2_golden[1][0][0]));
    printf("hw    [1][0][0] = %f\n", to_double(conv2_hw[1][0][0]));

    printf("\nChecksums:\n");
    printf("Golden checksum = %f\n", checksum_golden);
    printf("HW checksum     = %f\n", checksum_hw);

    printf("\nMax absolute error = %f\n", max_abs_error);
    printf("Total mismatches   = %d\n", error_count);

    if (error_count == 0) {
        printf("\nTEST PASSED: Fixed-point Conv2 accelerator output matches fixed-point golden output.\n");
        return 0;
    } else {
        printf("\nTEST FAILED: Fixed-point Conv2 accelerator output does not match golden output.\n");
        return 1;
    }
}
