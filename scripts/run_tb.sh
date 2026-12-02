#!/bin/bash
# run_tb.sh NAME TOP SRC...   -- compile one testbench with Icarus Verilog and run it.
#
#   NAME  short name used for the .vvp / .log files in build/
#   TOP   top-level module of the testbench
#   SRC   Verilog source files (testbench first, then RTL), paths relative to the repo root
#
# The simulation runs with build/ as the working directory, so every testbench refers to
# vectors as "vec/..." and to repo files as "../data/...", "../rtl/...".
# Exit status is 0 only if the log contains a "TB_RESULT <top> PASS" line and no FAIL line.
# Extra simulator arguments (e.g. plusargs) can be passed in the VVP_ARGS environment variable.
set -u
name=$1; top=$2; shift 2

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root" || exit 2
mkdir -p build/out

IVERILOG=${IVERILOG:-iverilog}
VVP=${VVP:-vvp}

$IVERILOG -g2005-sv -Wall -Wno-timescale -Irtl/attn -Irtl/soc -s "$top" -o "build/$name.vvp" "$@" || exit 2

(cd build && $VVP -n "$name.vvp" ${VVP_ARGS:-}) 2>&1 | tee "build/$name.log"

if grep -q "TB_RESULT $top PASS" "build/$name.log" && ! grep -q "FAIL" "build/$name.log"; then
    exit 0
fi
echo "*** $name FAILED" >&2
exit 1
