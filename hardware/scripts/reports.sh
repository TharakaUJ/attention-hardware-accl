#!/usr/bin/env bash
# Collect the project reports into reports/ (repository root).
#
#   hardware/scripts/reports.sh [board]     (or: make -C hardware/soc reports)
#
#   accuracy.txt        int8 model vs the float golden (model/attn_int8.py)
#   simulation.txt      every testbench in hardware/tests, iverilog and verilator
#   fpga_resources.txt  Quartus fit summary + the accelerator's modules
#   fpga_timing.txt     Fmax and setup / hold slack (slow 85 C corner)
#   board_demo.txt      only with "board": make demo on the DE2-115 (needs the USB-Blaster)
#   mnist_demo.txt      only with "board": make demo APP=mnist, 20 handwritten digits (~3 min)
#   mnist_accuracy.txt  the whole model on the 10,000 MNIST test images (model/vit_mnist.py)
#
# The FPGA reports read hardware/build/soc/output_files, so run "make sof" first.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
HW=$ROOT/hardware
OUT=$ROOT/reports
FIT=$HW/build/soc/output_files/soc.fit.rpt
STA=$HW/build/soc/output_files/soc.sta.rpt
mkdir -p "$OUT"
stamp() { echo "# generated $(date '+%Y-%m-%d %H:%M') by hardware/scripts/reports.sh"; echo; }

# ---------------- accuracy ----------------
echo "accuracy ..."
{ stamp; echo "int8 attention (model/attn_int8.py) against the float64 golden, 5 trained cases"; echo
  (cd "$ROOT/model" && python3 attn_int8.py); } > "$OUT/accuracy.txt"

{ stamp; echo "tiny ViT on MNIST, attention in float and as the accelerator computes it"; echo
  (cd "$ROOT/model" && python3 vit_mnist.py); } > "$OUT/mnist_accuracy.txt"

# ---------------- simulation ----------------
echo "simulation (all testbenches, two simulators) ..."
{ stamp; printf "%-26s %-10s %s\n" "testbench" "simulator" "result"
  for sim in iverilog verilator; do
      for f in "$HW"/tests/*.f; do
          t=$(basename "$f" .f)
          r=$(make -C "$HW" run TEST="$t" SIM="$sim" 2>&1 | grep -E "PASS|FAIL|rror" | grep -v '^\[' |
              tail -1 | sed 's/^ *//')
          printf "%-26s %-10s %s\n" "$t" "$sim" "${r:-no result}"
      done
  done; } > "$OUT/simulation.txt"

# ---------------- FPGA ----------------
if [ -f "$FIT" ]; then
    echo "FPGA resources and timing ..."
    { stamp; echo "DE2-115 (Cyclone IV E EP4CE115F29C7): Nios V/m + 256 KB RAM + 16 x 16 accelerator"; echo
      cat "$HW/build/soc/output_files/soc.fit.summary"; echo
      echo "Accelerator modules (logic cells, registers, memory bits, 9-bit multipliers):"
      awk -F';' '/Fitter Resource Utilization by Entity/ {on=1}
                 on && /\|accelerator:u_acc\|$|\|accelerator:u_acc\| / {show=1}
                 on && show && $2 ~ /\|(accelerator|axi4_master|axi4_lite_slave|controller|gemm|systolic_array|tile_buffer|results_buffer|quantizer|softmax|instruction_buffer|unified_memory_interface):/ {
                     name=$2; gsub(/^ +| +$/, "", name)
                     lc=$3; gsub(/ /, "", lc); rg=$4; gsub(/ /, "", rg)
                     mb=$6; gsub(/ /, "", mb); dsp=$8; gsub(/ /, "", dsp)
                     printf "  %-40s LC %-15s regs %-13s mem %-6s mult %s\n", name, lc, rg, mb, dsp }
                 on && /^$/ && show {exit}' "$FIT"; } > "$OUT/fpga_resources.txt"
    { stamp
      for sec in "Slow 1200mV 85C Model Fmax Summary" "Slow 1200mV 85C Model Setup Summary" \
                 "Slow 1200mV 85C Model Hold Summary"; do
          awk -v s="; $sec" 'index($0, s) == 1 {on=1} on {print} on && /^$/ {exit}' "$STA"
      done; } > "$OUT/fpga_timing.txt"
else
    echo "no Quartus reports ($FIT): run make -C hardware/soc sof first"
fi

# ---------------- board ----------------
if [ "${1:-}" = board ]; then
    echo "board demo (programs the FPGA) ..."
    { stamp; make -C "$HW/soc" demo 2>&1 | sed -n '/attention accelerator demo/,$p' | grep -v '^make'; } \
        > "$OUT/board_demo.txt"
    echo "board MNIST demo (about 3 minutes) ..."
    { stamp; make -C "$HW/soc" demo APP=mnist DEMO_SECS=200 2>&1 |
          sed -n '/handwritten digits/,$p' | grep -v '^make'; } > "$OUT/mnist_demo.txt"
fi

echo "reports written to $OUT"
ls -l "$OUT"
