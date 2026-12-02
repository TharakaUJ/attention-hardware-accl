# Attention accelerator -- build, test and FPGA flow
#
#   make test        all accelerator unit + system testbenches (Icarus Verilog)
#   make lint        Verilator -Wall lint of the RTL
#   make vectors     regenerate the randomized test vectors in build/vec (numpy)
#   make help        list the other targets (SoC, firmware, FPGA)
#
# Tools (override on the command line if they are not in PATH):
#   PYTHON=python3  IVERILOG=iverilog  VVP=vvp  VERILATOR=verilator
#   RISCV_PREFIX=riscv32-unknown-elf-   QUARTUS_BIN=<quartus>/bin

PYTHON    ?= python3
VERILATOR ?= verilator
RUN_TB    := scripts/run_tb.sh

ATTN_SRC := rtl/attn/ram_sdp.v rtl/attn/attn_mem.v rtl/attn/mm_dot16.v rtl/attn/mm_engine.v \
            rtl/attn/smx_exp.v rtl/attn/smx_div.v rtl/attn/smx_unit.v rtl/attn/attn_ctrl.v \
            rtl/attn/attn_bus.v rtl/attn/attn_accel.v

.PHONY: all help test test-unit test-sys lint vectors clean

all: test

help:
	@sed -n '1,12p' Makefile

# ---- test vectors ------------------------------------------------------------------------
vectors: build/vec/.stamp

build/vec/.stamp: model/gen_unit_vectors.py model/attn_ref.py
	mkdir -p build/vec
	cd model && $(PYTHON) gen_unit_vectors.py --out ../build/vec
	touch $@

# ---- accelerator tests -------------------------------------------------------------------
test: test-unit test-sys

test-unit: vectors
	$(RUN_TB) tb_exp tb_exp tb/tb_exp.v rtl/attn/smx_exp.v
	$(RUN_TB) tb_div tb_div tb/tb_div.v rtl/attn/smx_div.v
	$(RUN_TB) tb_mm  tb_mm  tb/tb_mm.v  rtl/attn/ram_sdp.v rtl/attn/attn_mem.v \
	                        rtl/attn/mm_dot16.v rtl/attn/mm_engine.v
	$(RUN_TB) tb_smx tb_smx tb/tb_smx.v rtl/attn/ram_sdp.v rtl/attn/attn_mem.v \
	                        rtl/attn/smx_exp.v rtl/attn/smx_div.v rtl/attn/smx_unit.v

test-sys: vectors
	$(RUN_TB) tb_attn tb_attn tb/tb_attn.v $(ATTN_SRC)

# ---- lint --------------------------------------------------------------------------------
lint:
	$(VERILATOR) --lint-only -Wall -Irtl/attn --top-module attn_accel $(ATTN_SRC)

clean:
	rm -rf build
