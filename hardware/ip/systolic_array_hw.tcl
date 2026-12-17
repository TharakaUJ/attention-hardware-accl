# Platform Designer component description. Save as <root>/ip/systolic_array_hw.tcl
# EDIT: parameters and ports below are assumed, match them to your module.
package require -exact qsys 16.0

set_module_property NAME         systolic_array
set_module_property DISPLAY_NAME "Systolic Array"
set_module_property VERSION      1.0
set_module_property GROUP        "Custom"
set_module_property EDITABLE     false
set_module_property ELABORATION_CALLBACK elaborate

# Source list, written by 'make ip' in manifest order
source files.tcl
# add_fileset_file applies to the most recently added fileset
proc add_sources {} {
    global ip_files
    foreach f $ip_files {
        switch [file extension $f] {
            .sv     { set type SYSTEM_VERILOG }
            .v      { set type VERILOG }
            .vhd - .vhdl { set type VHDL }
            .svh    { set type SYSTEM_VERILOG_INCLUDE }
            .vh     { set type VERILOG_INCLUDE }
            .hex    { set type HEX }
            .mif    { set type MIF }
            default { set type OTHER }
        }
        add_fileset_file $f $type PATH src/$f
    }
}

foreach {fs kind} {synth QUARTUS_SYNTH sim SIM_VERILOG} {
    add_fileset $fs $kind "" ""
    set_fileset_property $fs TOP_LEVEL systolic_array
    add_sources
}

# HDL parameters
foreach {name default} {N 4 DATA_WIDTH 8} {
    add_parameter $name INTEGER $default
    set_parameter_property $name HDL_PARAMETER true
    set_parameter_property $name AFFECTS_ELABORATION true
}

# Ports depend on parameter values, so declare them here
proc elaborate {} {
    set n [get_parameter_value N]
    set w [get_parameter_value DATA_WIDTH]

    add_interface clock clock end
    add_interface_port clock clk clk Input 1

    add_interface reset reset end
    set_interface_property reset associatedClock clock
    add_interface_port reset rst_n reset_n Input 1

    # Conduit: signals that are exported or wired to custom logic
    add_interface io conduit end
    set_interface_property io associatedClock clock
    set_interface_property io associatedReset reset
    add_interface_port io start start Input  1
    add_interface_port io a_in  a_in  Input  [expr {$n * $w}]
    add_interface_port io b_in  b_in  Input  [expr {$n * $w}]
    add_interface_port io done  done  Output 1
    add_interface_port io c_out c_out Output [expr {$n * 2 * $w}]
}
