# Create the DE2-115 Quartus project for the Nios V SoC.
#   quartus_sh -t soc_project.tcl <soc dir> <generated soc_system.qip>
# Run in the build directory; the project files are written there.

set soc_dir [lindex $argv 0]
set qip     [lindex $argv 1]

package require ::quartus::project
project_new soc -overwrite

set_global_assignment -name FAMILY "Cyclone IV E"
set_global_assignment -name DEVICE EP4CE115F29C7
set_global_assignment -name TOP_LEVEL_ENTITY de2_115_top
set_global_assignment -name SYSTEMVERILOG_FILE $soc_dir/de2_115_top.sv
set_global_assignment -name QIP_FILE $qip
set_global_assignment -name SDC_FILE $soc_dir/de2_115_top.sdc
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files

# DE2-115 pins
set_location_assignment PIN_Y2  -to CLOCK_50
set_location_assignment PIN_M23 -to KEY[0]
set_location_assignment PIN_E21 -to LEDG[0]
set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to CLOCK_50
set_instance_assignment -name IO_STANDARD "2.5 V"       -to KEY[0]
set_instance_assignment -name IO_STANDARD "2.5 V"       -to LEDG[0]

# unused pins as inputs, so nothing on the board is driven by accident
set_global_assignment -name RESERVE_ALL_UNUSED_PINS_WEAK_PULLUP "AS INPUT TRI-STATED"

project_close
