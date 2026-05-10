# FPGA-Based CNN Accelerator on Zynq-7000

This project implements and evaluates an FPGA-based CNN accelerator for image classification on a Zynq-7000 platform.

The main goal is to accelerate the most time-consuming CNN layer using the FPGA fabric while keeping the remaining control and lightweight layers on the ARM Cortex-A9 processor.

---

## Platform

- Board: PYNQ-Z2 / Zynq-7000
- Processor: ARM Cortex-A9
- FPGA: Programmable Logic
- Tools:
  - Vivado 2024.2
  - Vitis 2024.2
  - Vitis HLS 2024.2
- Language:
  - C
  - HLS C/C++
- Dataset:
  - MNIST

---

## Project Flow

The project follows a typical software/hardware co-design flow:

1. Port the CNN inference code to ARM Cortex-A9.
2. Run the full CNN as a pure software baseline.
3. Profile the application on ARM.
4. Identify the execution hotspot.
5. Move the selected layer to FPGA as a hardware accelerator.
6. Integrate the accelerator with Zynq PS using AXI.
7. Compare ARM-only and ARM+FPGA performance.

---

## CNN Architecture

The CNN used in this project is a small MNIST classifier.

```text
Input Image: 28x28 grayscale

Conv1 + ReLU      -> ARM
MaxPool1          -> ARM
Conv2 + ReLU      -> FPGA accelerator
MaxPool2          -> ARM
Flatten           -> ARM
Fully Connected   -> ARM
Argmax            -> ARM
```

The hardware accelerator only implements:

```text
Conv2 + ReLU
```

---

## Software/Hardware Partitioning

Profiling showed that the convolution layers dominate the execution time.

The Conv2 + ReLU layer was selected for FPGA acceleration because it has the highest execution cost.

### ARM Side

The following parts remain on ARM Cortex-A9:

```text
Input preparation
Conv1 + ReLU
MaxPool1
MaxPool2
Flatten
Fully Connected
Argmax
System control
```

### FPGA Side

The following part is implemented in Programmable Logic:

```text
Conv2 + ReLU
```

---

## Conv2 Accelerator Specification

The accelerator implements the second convolution layer of the CNN.

```text
Input feature map : pool1_out[8][13][13]
Weights           : conv2_w[16][8][3][3]
Bias              : conv2_b[16]
Output feature map: conv2_out[16][11][11]
Operation         : Conv2D + Bias + ReLU
```

Convolution parameters:

```text
Kernel size = 3x3
Stride      = 1
Padding     = 0
Input size  = 13x13
Output size = 11x11
```

Total MAC operations for Conv2:

```text
16 x 11 x 11 x 8 x 3 x 3 = 139392 MAC operations
```

---

## Data Type

The final accelerator uses fixed-point arithmetic:

```text
ap_fixed<16,6>
```

This corresponds to:

```text
Total bits      = 16
Integer bits    = 6
Fractional bits = 10
Scale factor    = 1024
```

On the ARM side, this format is represented using `int16_t`.

---

## HLS Accelerator Versions

Several HLS versions were tested.

| Version | Description | Result |
|---|---|---|
| v1 | Float baseline HLS accelerator | Feasible, but floating-point |
| v2 | Local buffer version | Slower due to memory access limitations |
| v3 | Aggressive partition/unroll | Very fast but does not fit PYNQ-Z2 |
| v4 | Controlled unroll | Faster but DSP/LUT usage too high |
| v5 | Fixed-point baseline | Selected final version |
| v6 | Fixed-point small unroll | Feasible but slower than v5 |

Final selected accelerator:

```text
conv2_accel_v5_fixed_point_hls
```

---

## Final HLS Resource Usage

Final accelerator version:

```text
conv2_accel_v5_fixed_point_hls
```

HLS synthesis result:

```text
Clock target     = 10 ns
Estimated clock  = 7.300 ns
Latency          = 139423 cycles
Latency time     = 1.394 ms
```

Resource usage:

| Resource | Used | Available | Utilization |
|---|---:|---:|---:|
| BRAM_18K | 7 | 280 | 2% |
| DSP | 72 | 220 | 32% |
| FF | 7362 | 106400 | 6% |
| LUT | 8181 | 53200 | 15% |

The final accelerator fits comfortably on the PYNQ-Z2 device.

---

## Vivado Block Design

The accelerator was exported from Vitis HLS as an IP and integrated into Vivado.

Main connections:

```text
ARM PS M_AXI_GP0
    -> AXI-Lite
    -> conv2_accel/s_axi_control

conv2_accel/m_axi_gmem0
conv2_accel/m_axi_gmem1
conv2_accel/m_axi_gmem2
conv2_accel/m_axi_gmem3
    -> AXI Interconnect / SmartConnect
    -> Zynq PS S_AXI_HP0
    -> DDR
```

AXI interfaces:

```text
s_axi_control : control/status registers
m_axi_gmem0   : input feature map
m_axi_gmem1   : weights
m_axi_gmem2   : bias
m_axi_gmem3   : output feature map
```

The accelerator is controlled by the ARM processor using AXI-Lite registers.

---

## Vitis Hardware Test

The accelerator was tested on the real PYNQ-Z2 hardware.

The following tests were performed:

```text
AXI-Lite register read test
Hardware smoke test
Real MNIST Conv2 hardware test
Clean timing measurement
10-sample ARM-only vs ARM+FPGA comparison
```

All tests passed successfully.

---

## 10-Sample Correctness Results

The final system was tested using 10 MNIST test samples.

Labels:

```text
[7, 2, 1, 0, 4, 1, 4, 9, 5, 9]
```

Correctness results:

```text
ARM-only correct        = 10 / 10
ARM+FPGA correct        = 10 / 10
Same predictions        = 10 / 10
Conv2 HW/SW exact match = 10 / 10
```

This confirms that the FPGA Conv2 accelerator produces the same output as the ARM software Conv2 implementation for all tested samples.

---

## Average Timing Results

Average timing over 10 MNIST samples:

| Measurement | Time |
|---|---:|
| Avg ARM-only Conv2 time | 25481 us |
| Avg FPGA Conv2 core time | 5999 us |
| Avg FPGA Conv2 total time | 6027 us |
| Avg ARM-only inference time | 34065 us |
| Avg ARM+FPGA inference time | 14612 us |

---

## Speedup Results

### Conv2 Layer Speedup

```text
ARM-only Conv2 time   = 25481 us
FPGA Conv2 total time = 6027 us
```

```text
Conv2 speedup = 4.22x
```

### Full CNN Inference Speedup

```text
ARM-only inference time = 34065 us
ARM+FPGA inference time = 14612 us
```

```text
Full CNN speedup = 2.33x
```

---

## Final Result Summary

The final ARM+FPGA system achieved:

```text
Conv2 speedup       = 4.22x
Full CNN speedup    = 2.33x
Correctness         = 10 / 10 samples
Conv2 HW/SW match   = 10 / 10 samples
```

The project demonstrates that moving the Conv2 layer from ARM software to FPGA hardware provides a clear performance improvement while maintaining functional correctness.

---

## Repository Structure

Recommended repository structure:

```text
FPGA-CNN-Accelerator-Zynq7000/
│
├── hls/
│   └── conv2_accel_v5_fixed_point_hls/
│
├── vitis_app/
│   └── src/
│       ├── main_10_sample_arm_vs_fpga_final_test.c
│       ├── main_arm_only_fixed_point_baseline.c
│       ├── main_arm_fpga_full_cnn_inference_test.c
│       ├── main_hw_smoke_test.c
│       ├── cnn_weights.h
│       └── mnist_10_samples.h
│
├── vivado_export/
│   └── pynq_z2_conv2_accel.xsa
│
├── results/
│   └── timing_results.txt
│
├── docs/
│
├── .gitignore
└── README.md
```

---

## How to Reproduce

### 1. HLS Accelerator

Open the HLS project:

```text
hls/conv2_accel_v5_fixed_point_hls/
```

Run:

```text
C Simulation
C Synthesis
Export RTL as IP
```

### 2. Vivado Integration

Add the exported HLS IP to Vivado IP Catalog.

Connect:

```text
s_axi_control -> Zynq M_AXI_GP0
m_axi_gmem0-3 -> Zynq S_AXI_HP0
ap_clk        -> FCLK_CLK0
ap_rst_n      -> Processor System Reset
```

Generate bitstream and export hardware with bitstream.

### 3. Vitis Application

Create a standalone application using the exported XSA.

Use the final test file:

```text
main_10_sample_arm_vs_fpga_final_test.c
```

Build and run on the PYNQ-Z2 board.

---

## Notes

This project focuses on accelerating only the Conv2 layer rather than implementing the full CNN completely in FPGA.

This design choice keeps the project feasible for the Zynq-7000 platform and clearly demonstrates software/hardware partitioning.

The measured speedup is based on real hardware execution on the PYNQ-Z2 board.

---

## Conclusion

This project successfully demonstrates a CNN convolution accelerator on a Zynq-7000 platform.

The Conv2 + ReLU layer was accelerated using a fixed-point HLS-based FPGA IP. The final ARM+FPGA system produced correct classification results on 10 MNIST samples and achieved a full CNN inference speedup of approximately 2.33x compared to the ARM-only fixed-point baseline.
