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
EDA_TOOL      ?= modelsim
# Extra rebuild triggers, such as $readmemh files
MEM           ?=

IN_BUILD      := cd "$(BUILD_DIR)" &&
SOF           := $(OUT)/$(PROJECT_NAME).sof
QFLAGS        := --read_settings_files=on --write_settings_files=off

# Manifest contents, used only to decide what is out of date
HASH          := \#
TOKENS        := $(shell sed -E 's@(//|$(HASH)).*@@' "$(MANIFEST_PATH)" 2>/dev/null)
SRCS          := $(addprefix $(ROOT)/,$(filter %.sv %.v %.vhd %.vhdl %.svh %.vh,$(filter-out -% +%,$(TOKENS))))
INCDIRS       := $(subst +, ,$(patsubst +incdir+%,%,$(filter +incdir+%,$(TOKENS))))
HDRS          := $(foreach d,$(INCDIRS),$(wildcard $(ROOT)/$(d)/*.svh $(ROOT)/$(d)/*.vh))

STAMP         := $(BUILD_DIR)/.stamp
CONFIG        := $(FAMILY)|$(DEVICE)|$(TOP_LEVEL)|$(SDC)|$(PINS)|$(MANIFEST_PATH)


IP_HW  ?= $(ROOT)/ip/$(PROJECT_NAME)_hw.tcl
IP_DIR := $(BUILD_DIR)/ip
IP_HDL := $(SRCS) $(filter-out $(SRCS),$(HDRS)) $(MEM)

# Passed to setup.tcl through the environment, so spaces survive
export Q_PROJECT := $(PROJECT_NAME)
export Q_ROOT    := $(ROOT)
export Q_MANIFEST := $(MANIFEST_PATH)
export Q_FAMILY  := $(FAMILY)
export Q_DEVICE  := $(DEVICE)
export Q_TOP     := $(TOP_LEVEL)
export Q_SDC     := $(SDC)
export Q_PINS    := $(PINS)
export Q_CONFIG  := $(CONFIG)

.PHONY: FORCE open all setup lint drc synth fit asm sta power netlist rbf jic reports program clean help ip
.NOTPARALLEL:

all: asm sta reports

help:
	@echo "open setup lint synth drc fit asm sta power netlist rbf jic reports program clean"

# Rewritten only when a setting changes (e.g. DEVICE=...)
$(STAMP)/config: FORCE
	@mkdir -p "$(STAMP)"
	@printf '%s\n' "$$Q_CONFIG" | cmp -s - "$@" || printf '%s\n' "$$Q_CONFIG" > "$@"
FORCE:

$(STAMP)/setup: $(STAMP)/config $(MANIFEST_PATH) $(SETUP_TCL) $(wildcard $(SDC) $(PINS))
	$(IN_BUILD) quartus_sh -t "$(SETUP_TCL)"
	@touch "$@"

$(STAMP)/synth: $(STAMP)/setup $(SRCS) $(HDRS) $(MEM)
	$(IN_BUILD) quartus_map $(PROJECT_NAME) $(QFLAGS)
	@touch "$@"

$(STAMP)/fit: $(STAMP)/synth
	$(IN_BUILD) quartus_fit $(PROJECT_NAME) $(QFLAGS)
	@touch "$@"

$(STAMP)/asm: $(STAMP)/fit
	$(IN_BUILD) quartus_asm $(PROJECT_NAME) $(QFLAGS)
	@touch "$@"

$(STAMP)/sta: $(STAMP)/fit
	$(IN_BUILD) quartus_sta $(PROJECT_NAME)
	@touch "$@"

setup: $(STAMP)/setup
synth: $(STAMP)/synth
fit: $(STAMP)/fit
asm: $(STAMP)/asm
sta: $(STAMP)/sta

open: setup
	$(IN_BUILD) quartus $(PROJECT_NAME)

# Analysis and elaboration: syntax, hierarchy, widths
# It replaces the synthesis database, so the next build re-synthesizes
lint: setup
	@rm -f "$(STAMP)/synth"
	$(IN_BUILD) quartus_map $(PROJECT_NAME) $(QFLAGS) --analysis_and_elaboration

# Design Assistant (design rule checks)
drc: fit
	$(IN_BUILD) quartus_drc $(PROJECT_NAME)

power: fit sta
	$(IN_BUILD) quartus_pow $(PROJECT_NAME)

# Gate-level netlist for simulation
netlist: fit
	$(IN_BUILD) quartus_eda $(PROJECT_NAME) --simulation --tool=$(EDA_TOOL) --format=verilog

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


ip: lint
	@test -f "$(IP_HW)" || { echo "Missing $(IP_HW)"; exit 1; }
	rm -rf "$(IP_DIR)"
	mkdir -p "$(IP_DIR)/src"
	cp $(IP_HDL) "$(IP_DIR)/src/"
	cp "$(IP_HW)" "$(IP_DIR)/$(PROJECT_NAME)_hw.tcl"
	printf 'set ip_files {%s}\n' "$(notdir $(IP_HDL))" > "$(IP_DIR)/files.tcl"
	@echo "IP written to $(IP_DIR)"