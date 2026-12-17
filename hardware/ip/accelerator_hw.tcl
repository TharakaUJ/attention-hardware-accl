# Platform Designer component. Save as <root>/ip/accelerator_hw.tcl
package require -exact qsys 16.0

set_module_property NAME         accelerator
set_module_property DISPLAY_NAME "GEMM Accelerator"
set_module_property VERSION      1.0
set_module_property GROUP        "Custom"
set_module_property EDITABLE     false
set_module_property VALIDATION_CALLBACK  validate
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
    set_fileset_property $fs TOP_LEVEL accelerator_ip
    add_sources
}

# HDL parameters
foreach {name default} {DATA_WIDTH 8 ARRAY_SIZE 4 INST_BUFFER_SIZE 32 MAX_BURST 16 S_ADDR_WIDTH 12 M_ADDR_WIDTH 32} {
    add_parameter $name INTEGER $default
    set_parameter_property $name HDL_PARAMETER true
    set_parameter_property $name AFFECTS_ELABORATION true
}

proc validate {} {
    set n [get_parameter_value ARRAY_SIZE]
    set w [get_parameter_value DATA_WIDTH]
    if {($n * $n * $w) % 32 != 0} {
        send_message error "ARRAY_SIZE^2 * DATA_WIDTH must be a multiple of 32"
    }
    if {[get_parameter_value INST_BUFFER_SIZE] % 2 != 0} {
        send_message error "INST_BUFFER_SIZE must be even"
    }
}

proc elaborate {} {
    set S_ADDR_WIDTH [get_parameter_value S_ADDR_WIDTH]
    set M_ADDR_WIDTH [get_parameter_value M_ADDR_WIDTH]

    add_interface clock clock end
    add_interface_port clock ACLK clk Input 1

    add_interface reset reset end
    set_interface_property reset associatedClock clock
    add_interface_port reset ARESETN reset_n Input 1

    add_interface s_axi axi4lite end
    set_interface_property s_axi associatedClock clock
    set_interface_property s_axi associatedReset reset
    set_interface_property s_axi readAcceptanceCapability 1
    set_interface_property s_axi writeAcceptanceCapability 1
    set_interface_property s_axi combinedAcceptanceCapability 1
    add_interface_port s_axi S_AWADDR awaddr Input $S_ADDR_WIDTH
    add_interface_port s_axi S_AWPROT awprot Input 3
    add_interface_port s_axi S_AWVALID awvalid Input 1
    add_interface_port s_axi S_AWREADY awready Output 1
    add_interface_port s_axi S_WDATA wdata Input 32
    add_interface_port s_axi S_WSTRB wstrb Input 4
    add_interface_port s_axi S_WVALID wvalid Input 1
    add_interface_port s_axi S_WREADY wready Output 1
    add_interface_port s_axi S_BRESP bresp Output 2
    add_interface_port s_axi S_BVALID bvalid Output 1
    add_interface_port s_axi S_BREADY bready Input 1
    add_interface_port s_axi S_ARADDR araddr Input $S_ADDR_WIDTH
    add_interface_port s_axi S_ARPROT arprot Input 3
    add_interface_port s_axi S_ARVALID arvalid Input 1
    add_interface_port s_axi S_ARREADY arready Output 1
    add_interface_port s_axi S_RDATA rdata Output 32
    add_interface_port s_axi S_RRESP rresp Output 2
    add_interface_port s_axi S_RVALID rvalid Output 1
    add_interface_port s_axi S_RREADY rready Input 1

    add_interface m_axi axi4 start
    set_interface_property m_axi associatedClock clock
    set_interface_property m_axi associatedReset reset
    set_interface_property m_axi readIssuingCapability 1
    set_interface_property m_axi writeIssuingCapability 1
    set_interface_property m_axi combinedIssuingCapability 1
    add_interface_port m_axi M_AWID awid Output 1
    add_interface_port m_axi M_AWADDR awaddr Output $M_ADDR_WIDTH
    add_interface_port m_axi M_AWLEN awlen Output 8
    add_interface_port m_axi M_AWSIZE awsize Output 3
    add_interface_port m_axi M_AWBURST awburst Output 2
    add_interface_port m_axi M_AWCACHE awcache Output 4
    add_interface_port m_axi M_AWPROT awprot Output 3
    add_interface_port m_axi M_AWVALID awvalid Output 1
    add_interface_port m_axi M_AWREADY awready Input 1
    add_interface_port m_axi M_WDATA wdata Output 32
    add_interface_port m_axi M_WSTRB wstrb Output 4
    add_interface_port m_axi M_WLAST wlast Output 1
    add_interface_port m_axi M_WVALID wvalid Output 1
    add_interface_port m_axi M_WREADY wready Input 1
    add_interface_port m_axi M_BID bid Input 1
    add_interface_port m_axi M_BRESP bresp Input 2
    add_interface_port m_axi M_BVALID bvalid Input 1
    add_interface_port m_axi M_BREADY bready Output 1
    add_interface_port m_axi M_ARID arid Output 1
    add_interface_port m_axi M_ARADDR araddr Output $M_ADDR_WIDTH
    add_interface_port m_axi M_ARLEN arlen Output 8
    add_interface_port m_axi M_ARSIZE arsize Output 3
    add_interface_port m_axi M_ARBURST arburst Output 2
    add_interface_port m_axi M_ARCACHE arcache Output 4
    add_interface_port m_axi M_ARPROT arprot Output 3
    add_interface_port m_axi M_ARVALID arvalid Output 1
    add_interface_port m_axi M_ARREADY arready Input 1
    add_interface_port m_axi M_RID rid Input 1
    add_interface_port m_axi M_RDATA rdata Input 32
    add_interface_port m_axi M_RRESP rresp Input 2
    add_interface_port m_axi M_RLAST rlast Input 1
    add_interface_port m_axi M_RVALID rvalid Input 1
    add_interface_port m_axi M_RREADY rready Output 1
}
