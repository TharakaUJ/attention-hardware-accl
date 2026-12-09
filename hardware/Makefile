TEST ?= matcher
SIM  ?= iverilog

BUILD_DIR  := build
TEST_FILE  := tests/$(TEST).f
TOP_MODULE := tb_$(TEST)

# Simulator-specific configurations
ifeq ($(SIM), verilator)
	OBJ_DIR := $(BUILD_DIR)/$(TEST)_obj
	OUTPUT  := $(OBJ_DIR)/V$(TOP_MODULE)
	COMPILE := verilator --binary --timing --trace -Wall -Wno-fatal \
		--top-module $(TOP_MODULE) \
		-Mdir $(OBJ_DIR) \
		-f $(TEST_FILE)
	EXEC    := ./$(OUTPUT)
else ifeq ($(SIM), iverilog)
	OUTPUT  := $(BUILD_DIR)/$(TEST).vvp
	COMPILE := iverilog -g2012 -o $(OUTPUT) -c $(TEST_FILE)
	EXEC    := vvp $(OUTPUT)
else
	$(error Unsupported SIM '$(SIM)'. Use SIM=iverilog or SIM=verilator)
endif

.PHONY: sim run clean firmware sim_all

sim:
	mkdir -p $(BUILD_DIR)
	$(COMPILE)

run: sim
	$(EXEC)

clean:
	rm -rf $(BUILD_DIR)

firmware:
	$(MAKE) -C firmware firmware

sim_all:
	@for test in $(shell ls tests/*.f); do \
		test_name=$$(basename $$test .f); \
		echo "==============================="; \
		echo "Running test: $$test_name ($(SIM))"; \
		echo "==============================="; \
		$(MAKE) TEST=$$test_name SIM=$(SIM) run; \
	done
