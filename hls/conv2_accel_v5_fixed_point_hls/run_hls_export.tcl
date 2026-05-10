open_project conv2_accel_project

set_top conv2_accel

add_files conv2_accel.cpp
add_files conv2_accel.h
add_files cnn_weights.h
add_files mnist_sample.h

add_files -tb conv2_accel_tb.cpp
add_files -tb cnn_weights.h
add_files -tb mnist_sample.h

open_solution "solution1"

set_part {xc7z020clg400-1}

create_clock -period 10 -name default

csim_design
csynth_design

export_design -format ip_catalog -rtl verilog -output ./conv2_accel_v5_ip

exit
