MANIFEST      ?= systolic_array
ROOT          := $(abspath $(CURDIR)/../..)
MANIFEST_PATH := $(ROOT)/tests/$(MANIFEST).f
PROJECT_NAME  ?= $(MANIFEST)
BUILD_DIR     := $(ROOT)/build/$(PROJECT_NAME)
OUT           := output_files
SETUP_TCL     := $(CURDIR)/setup.tcl

# Terasic DE2-115 (no quotes inside the values)
FAMILY        ?= Cyclone IV E
DEVICE        ?= EP4CE115F29C7
TOP_LEVEL     ?= $(PROJECT_NAME)
SDC           ?= $(ROOT)/constraints/$(PROJECT_NAME).sdc
PINS          ?= $(ROOT)/constraints/$(PROJECT_NAME)_pins.tcl
CABLE         ?= USB-Blaster

IN_BUILD      := cd "$(BUILD_DIR)" &&
SOF           := $(OUT)/$(PROJECT_NAME).sof

.PHONY: all setup lint drc synth fit asm sta power netlist rbf jic reports program clean help
.NOTPARALLEL:

all: asm sta reports

help:
	@echo "setup lint synth drc fit asm sta power netlist rbf jic reports program clean"

# Create or refresh the project from the manifest
setup:
	@test -f "$(MANIFEST_PATH)" || { echo "Missing manifest: $(MANIFEST_PATH)"; exit 1; }
	@mkdir -p "$(BUILD_DIR)"
	$(IN_BUILD) quartus_sh -t "$(SETUP_TCL)" "$(PROJECT_NAME)" "$(ROOT)" \
		"$(MANIFEST_PATH)" "$(FAMILY)" "$(DEVICE)" "$(TOP_LEVEL)" "$(SDC)" "$(PINS)"

open: setup
	$(IN_BUILD) quartus $(PROJECT_NAME)

# Analysis and elaboration: syntax, hierarchy, widths
lint: setup
	$(IN_BUILD) quartus_map $(PROJECT_NAME) --analysis_and_elaboration

synth: setup
	$(IN_BUILD) quartus_map $(PROJECT_NAME)

# Design Assistant (design rule checks)
drc: synth
	$(IN_BUILD) quartus_drc $(PROJECT_NAME)

fit: synth
	$(IN_BUILD) quartus_fit $(PROJECT_NAME)

# Bitstream (.sof)
asm: fit
	$(IN_BUILD) quartus_asm $(PROJECT_NAME)

sta: fit
	$(IN_BUILD) quartus_sta $(PROJECT_NAME)

power: fit sta
	$(IN_BUILD) quartus_pow $(PROJECT_NAME)

# Gate-level netlist for simulation
netlist: fit
	$(IN_BUILD) quartus_eda $(PROJECT_NAME) --simulation --tool=modelsim --format=verilog

rbf: asm
	$(IN_BUILD) quartus_cpf -c $(SOF) $(OUT)/$(PROJECT_NAME).rbf

# Flash image for the DE2-115 EPCS64
jic: asm
	$(IN_BUILD) quartus_cpf -c -d EPCS64 -s EP4CE115 $(SOF) $(OUT)/$(PROJECT_NAME).jic

# Print whatever summaries exist so far
reports:
	@for f in "$(BUILD_DIR)/$(OUT)"/*.summary; do \
		if [ -f "$$f" ]; then echo "=== $$(basename "$$f") ==="; cat "$$f"; fi; \
	done
	@echo "Full reports: $(BUILD_DIR)/$(OUT)/*.rpt"

# Programs the existing .sof without rebuilding
program:
	$(IN_BUILD) quartus_pgm -c "$(CABLE)" -m jtag -o "p;$(SOF)"

clean:
	@test -n "$(strip $(PROJECT_NAME))" || { echo "PROJECT_NAME is empty"; exit 1; }
	rm -rf "$(BUILD_DIR)"
