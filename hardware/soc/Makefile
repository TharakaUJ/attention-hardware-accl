# Nios V SoC with the GEMM accelerator (Terasic DE2-115).
#
#   make ip         package the accelerator as a Platform Designer component
#   make qsys       build soc_system.qsys from soc_system.tcl
#   make generate   generate the system HDL and soc_system.sopcinfo
#   make clean      remove build/soc
#
# Everything is written to hardware/build/soc (and build/accelerator_ip for the IP).
# The Quartus tools are found from quartus_sh on PATH.

HW      := $(abspath $(CURDIR)/..)
BUILD   := $(HW)/build/soc
IP_DIR  := $(HW)/build/accelerator_ip/ip

QUARTUS_BIN := $(dir $(shell which quartus_sh))
SOPC_BIN    := $(QUARTUS_BIN)../sopc_builder/bin/

FAMILY := Cyclone IV E
DEVICE := EP4CE115F29C7

# Platform Designer finds the accelerator here; "$" = the default IP library
SEARCH := $(IP_DIR)/,$$

QSYS     := $(BUILD)/soc_system.qsys
SOPCINFO := $(BUILD)/soc_system.sopcinfo
QIP      := $(BUILD)/soc_system/synthesis/soc_system.qip

IP_SRCS := $(addprefix $(HW)/,$(shell grep -v '^\s*$$' $(HW)/ip/accelerator.f)) $(HW)/ip/accelerator_hw.tcl

.PHONY: all ip qsys generate clean help
all: generate

help:
	@sed -n '3,8p' Makefile

# ---------------- accelerator component ----------------
$(IP_DIR)/accelerator_ip_hw.tcl: $(IP_SRCS) $(HW)/ip/accelerator.f
	$(MAKE) -C $(HW)/scripts/quartus ip PROJECT_NAME=accelerator_ip \
		MANIFEST_PATH=$(HW)/ip/accelerator.f TOP_LEVEL=accelerator_ip \
		IP_HW=$(HW)/ip/accelerator_hw.tcl
ip: $(IP_DIR)/accelerator_ip_hw.tcl

# ---------------- Platform Designer system ----------------
$(QSYS): soc_system.tcl $(IP_DIR)/accelerator_ip_hw.tcl
	mkdir -p $(BUILD)
	cd $(BUILD) && $(SOPC_BIN)qsys-script --script=$(CURDIR)/soc_system.tcl --search-path="$(SEARCH)"
qsys: $(QSYS)

$(QIP): $(QSYS)
	cd $(BUILD) && $(SOPC_BIN)qsys-generate soc_system.qsys --synthesis=VERILOG \
		--output-directory=$(BUILD)/soc_system --family="$(FAMILY)" --part=$(DEVICE) \
		--search-path="$(SEARCH)"
generate: $(QIP)

clean:
	rm -rf $(BUILD)
