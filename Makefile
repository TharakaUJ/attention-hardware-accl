TEST ?= matcher
SIM  ?= iverilog

HW_DIR      := hardware
QUARTUS_DIR := hardware/scripts/quartus

.PHONY: sim run sim_all clean_sim quartus_build quartus_prog clean_quartus clean_all

help: ## Show this help message
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

sim: ## Run simulation for the specified test and simulator
	$(MAKE) -C $(HW_DIR) sim TEST=$(TEST) SIM=$(SIM)

run: ## Run simulation and execute the test for the specified test and simulator
	$(MAKE) -C $(HW_DIR) run TEST=$(TEST) SIM=$(SIM)

sim_all: ## Run all tests for the specified simulator
	$(MAKE) -C $(HW_DIR) sim_all SIM=$(SIM)

clean_sim: ## Clean simulation build artifacts
	$(MAKE) -C $(HW_DIR) clean



quartus_all: ## Create a Quartus project based on the specified manifest
	$(MAKE) -C $(QUARTUS_DIR) all
quartus_build:
	$(MAKE) -C $(QUARTUS_DIR) build

quartus_prog:
	$(MAKE) -C $(QUARTUS_DIR) program

clean_quartus:
	$(MAKE) -C $(QUARTUS_DIR) clean

# --- Combined Clean ---
clean_all: clean_sim clean_quartus
