# Platform Designer system: Nios V/m + on-chip RAM + JTAG UART + GEMM accelerator.
#
#   qsys-script --script=soc_system.tcl --search-path="<accelerator ip dir>,$"
# writes soc_system.qsys in the current directory (see hardware/soc/Makefile).
#
# Address map (CPU data manager):
#   0x0000_0000  ram            256 KB on-chip memory (code, data, accelerator buffers)
#   0x0004_0000  cpu.dm_agent   debug module (JTAG download / debugger)
#   0x0005_0000  cpu.timer_sw_agent  machine timer + software interrupt
#   0x0005_0100  jtag           JTAG UART (stdout), IRQ 0
#   0x0005_0200  sysid          system ID (the download tool checks it)
#   0x0006_0000  acc.s_axi      accelerator registers (4 KB)
# The accelerator's AXI master sees only the RAM, at the same addresses as the CPU.

package require -exact qsys 18.0

set RAM_BYTES 262144   ;# 256 KB = 0x0..0x3FFFF, ends where cpu.dm_agent starts
set CLOCK_HZ  50000000

create_system soc_system
set_project_property DEVICE_FAMILY {Cyclone IV E}
set_project_property DEVICE EP4CE115F29C7

# ---------------- instances ----------------
add_instance clk clock_source
set_instance_parameter_value clk clockFrequency $CLOCK_HZ
set_instance_parameter_value clk clockFrequencyKnown true
set_instance_parameter_value clk resetSynchronousEdges DEASSERT

add_instance cpu intel_niosv_m
set_instance_parameter_value cpu enableDebug true
set_instance_parameter_value cpu resetSlave ram.s1
set_instance_parameter_value cpu resetOffset 0

add_instance ram altera_avalon_onchip_memory2
set_instance_parameter_value ram memorySize $RAM_BYTES
set_instance_parameter_value ram dataWidth 32
set_instance_parameter_value ram initMemContent false   ;# code is downloaded over JTAG

add_instance jtag altera_avalon_jtag_uart

add_instance sysid altera_avalon_sysid_qsys
set_instance_parameter_value sysid id 0x41545431          ;# "ATT1"

add_instance acc accelerator
set_instance_parameter_value acc ARRAY_SIZE 16             ;# 16 x 16 systolic array

# ---------------- clocks and resets ----------------
foreach sink {cpu.clk ram.clk1 jtag.clk sysid.clk acc.clock} {
    add_connection clk.clk $sink
}
foreach sink {cpu.reset ram.reset1 jtag.reset sysid.reset acc.reset} {
    add_connection clk.clk_reset $sink
}

# ---------------- memory map ----------------
proc connect {master slave base} {
    add_connection $master $slave
    set_connection_parameter_value $master/$slave baseAddress $base
}

foreach m {cpu.instruction_manager cpu.data_manager} {
    connect $m ram.s1        0x00000000
    connect $m cpu.dm_agent  0x00040000
}
connect cpu.data_manager cpu.timer_sw_agent 0x00050000
connect cpu.data_manager jtag.avalon_jtag_slave 0x00050100
connect cpu.data_manager sysid.control_slave 0x00050200
connect cpu.data_manager acc.s_axi           0x00060000

connect acc.m_axi ram.s1 0x00000000

add_connection cpu.platform_irq_rx jtag.irq
set_connection_parameter_value cpu.platform_irq_rx/jtag.irq irqNumber 0

# ---------------- board-level ports ----------------
set_interface_property clk_in   EXPORT_OF clk.clk_in
set_interface_property reset_in EXPORT_OF clk.clk_in_reset

save_system soc_system.qsys
