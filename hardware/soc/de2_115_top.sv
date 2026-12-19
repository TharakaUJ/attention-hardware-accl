// DE2-115 top level: the Nios V system on the 50 MHz oscillator.
//   KEY[0]   reset (push = reset, the keys are active low)
//   LEDG[0]  on while the system is out of reset (shows the image is loaded)
module de2_115_top (
    input  logic       CLOCK_50,
    input  logic [0:0] KEY,
    output logic [0:0] LEDG
);
    assign LEDG[0] = KEY[0];

    soc_system u_soc (
        .clk_in_clk       (CLOCK_50),
        .reset_in_reset_n (KEY[0])
    );
endmodule
