# 50 MHz board oscillator
create_clock -name CLOCK_50 -period 20.000 [get_ports CLOCK_50]

# JTAG clock (USB-Blaster), used by the debug module and the JTAG UART
create_clock -name altera_reserved_tck -period 40.000 [get_ports altera_reserved_tck]
set_clock_groups -asynchronous -group [get_clocks altera_reserved_tck]

derive_clock_uncertainty

# The reset button and the LED are asynchronous to everything
set_false_path -from [get_ports {KEY[*]}]
set_false_path -to   [get_ports {LEDG[*]}]
