# Nios V SoC with the GEMM accelerator (Terasic DE2-115).
#
#   make ip         package the accelerator as a Platform Designer component
#   make qsys       build soc_system.qsys from soc_system.tcl
#   make generate   generate the system HDL and soc_system.sopcinfo
#   make sof        compile the DE2-115 FPGA image (build/soc/output_files/soc.sof)
#   make program    load the .sof into the FPGA over the USB-Blaster
#   make bsp        Nios V HAL board support package from the .sopcinfo
#   make app        compile the C program APP (default attention, sources in sw/APP;
#                   APP=mnist classifies handwritten digits)
#   make download   download the app into the running FPGA (starts it)
#   make run        program the FPGA, download the app and open the JTAG UART terminal
#   make demo       program the FPGA, run APP, show the board output and quit
#                   (make demo APP=mnist: handwritten digits)
#   make gui        program the FPGA, run sw/mnist_live and open the digit GUI in the browser
#   make reports    accuracy, simulation, FPGA resources / timing and the board demo -> reports/
#   make shell      open niosv-shell (interactive shell with the Nios V tools on PATH)
#   make clean      remove build/soc
#
# Everything is written to hardware/build/soc (and build/accelerator_ip for the IP).
# The Quartus tools are found from quartus_sh on PATH.

HW      := $(abspath $(CURDIR)/..)
BUILD   := $(HW)/build/soc
IP_DIR  := $(HW)/build/accelerator_ip/ip

QUARTUS_BIN := $(dir $(shell which quartus_sh))
ACDS        := $(abspath $(QUARTUS_BIN)../..)
SOPC_BIN    := $(ACDS)/quartus/sopc_builder/bin/
NIOSV_BIN   := $(ACDS)/niosv/bin/

# The same environment niosv-shell sets up (niosv/bin/niosv-shell-files/main.py).
# niosv-shell starts a new shell, so it cannot be sourced into make; `make shell` opens it.
RISCFREE    := $(ACDS)/riscfree
NIOSV_PATH  := $(ACDS)/niosv/bin:$(ACDS)/syscon/bin:$(ACDS)/qsys/bin:$(ACDS)/quartus/bin
NIOSV_PATH  := $(NIOSV_PATH):$(RISCFREE)/build_tools/bin:$(RISCFREE)/build_tools/cmake/bin
NIOSV_PATH  := $(NIOSV_PATH):$(RISCFREE)/toolchain/riscv32-unknown-elf/bin
NIOSV_PATH  := $(NIOSV_PATH):$(RISCFREE)/RiscFree:$(RISCFREE)/debugger/gdbserver-riscv
export PATH := $(NIOSV_PATH):$(PATH)
export SOPC_KIT_NIOS2 := $(ACDS)/nios2eds

FAMILY := Cyclone IV E
DEVICE := EP4CE115F29C7

# Platform Designer finds the accelerator here; "$" = the default IP library
SEARCH := $(IP_DIR)/,$$

QSYS     := $(BUILD)/soc_system.qsys
SOPCINFO := $(BUILD)/soc_system.sopcinfo
QIP      := $(BUILD)/soc_system/synthesis/soc_system.qip

IP_SRCS := $(addprefix $(HW)/,$(shell grep -v '^\s*$$' $(HW)/ip/accelerator.f)) $(HW)/ip/accelerator_hw.tcl

SOF      := $(BUILD)/output_files/soc.sof
CABLE    ?= USB-Blaster

APP      ?= attention
# how long the demo terminal stays open (seconds)
DEMO_SECS ?= 20
BSP_DIR  := $(BUILD)/bsp
APP_DIR  := $(BUILD)/app/$(APP)
# Sources an app shares with another app, and their include directory
SHARED_mnist := sw/attention/acc.c sw/attention/attn.c
INCS_mnist   := sw/attention
SHARED_mnist_live := $(SHARED_mnist) sw/mnist/vit.c
INCS_mnist_live   := sw/attention sw/mnist
comma := ,
empty :=
space := $(empty) $(empty)
APP_SRCS := $(wildcard sw/$(APP)/*.c sw/$(APP)/*.h) $(SHARED_$(APP)) \
            $(foreach d,$(INCS_$(APP)),$(wildcard $(d)/*.h))
NIOSV_SRCS := $(subst $(space),$(comma),$(abspath sw/$(APP) $(SHARED_$(APP))))
ELF      := $(APP_DIR)/build/$(APP).elf

.PHONY: all ip qsys generate sof program bsp app download run demo gui reports shell clean help
all: sof app

help:
	@sed -n '3,20p' Makefile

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

# ---------------- FPGA image ----------------
$(BUILD)/soc.qpf: soc_project.tcl
	mkdir -p $(BUILD)
	cd $(BUILD) && quartus_sh -t $(CURDIR)/soc_project.tcl $(CURDIR) $(QIP)

$(SOF): $(BUILD)/soc.qpf $(QIP) de2_115_top.sv de2_115_top.sdc
	cd $(BUILD) && quartus_sh --flow compile soc
	@grep -E "Logic elements|Total memory bits|Embedded Multiplier|Total registers" $(BUILD)/output_files/soc.fit.summary
	@grep -A1 "Slow 1200mV 85C Model Fmax Summary" $(BUILD)/output_files/soc.sta.rpt >/dev/null && \
		grep -m1 -E "^; [0-9.]+ MHz.*CLOCK_50" $(BUILD)/output_files/soc.sta.rpt || true
sof: $(SOF)

program: $(SOF)
	quartus_pgm -c "$(CABLE)" -m jtag -o "p;$(SOF)"

# ---------------- software ----------------
# HAL BSP: drivers, C library, linker script, system.h with the address map (defaults:
# stdout on the JTAG UART, code and data in ram)
$(BSP_DIR)/settings.bsp: $(SOPCINFO)
	rm -rf $(BSP_DIR)
	$(NIOSV_BIN)niosv-bsp --create --sopcinfo=$(SOPCINFO) --type=hal $(BSP_DIR)/settings.bsp
bsp: $(BSP_DIR)/settings.bsp

# The app is built out of tree: niosv-app writes a CMakeLists.txt that points at sw/$(APP)
$(ELF): $(BSP_DIR)/settings.bsp $(APP_SRCS)
	rm -rf $(APP_DIR)
	$(NIOSV_BIN)niosv-app --bsp-dir=$(BSP_DIR) --app-dir=$(APP_DIR) \
		--srcs=$(NIOSV_SRCS) --elf-name=$(APP).elf \
		$(if $(INCS_$(APP)),--incs=$(subst $(space),$(comma),$(abspath $(INCS_$(APP)))))
	cmake -S $(APP_DIR) -B $(APP_DIR)/build -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=Release
	$(MAKE) -C $(APP_DIR)/build
app: $(ELF)

# Download the program over JTAG into the running FPGA (it starts right away)
download: $(ELF)
	niosv-download -g $(ELF)

# Load the FPGA, download the program, show its output
run: program download
	juart-terminal

# The demo: software baseline and the accelerator on every test case, each checked
# against the Python model, with cycle counts (sw/attention/main.c)
demo: program
	$(MAKE) download APP=$(APP)
	juart-terminal --quiet --quit-after=$(DEMO_SECS)

# Draw a digit (or pick an MNIST test image) in the browser; the board classifies it
# (sw/mnist_live, gui/mnist_gui.py; the PC talks to the board through juart-terminal)
gui: program
	$(MAKE) download APP=mnist_live
	python3 gui/mnist_gui.py

reports: $(SOF)
	$(HW)/scripts/reports.sh board

shell:
	$(NIOSV_BIN)niosv-shell

clean:
	rm -rf $(BUILD)
