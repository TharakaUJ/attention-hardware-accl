MANIFEST      ?= systolic_array
MANIFEST_DIR  := ../../tests
PROJECT_NAME  ?= $(MANIFEST)
MANIFEST_PATH := $(MANIFEST_DIR)/$(MANIFEST).f
BUILD_DIR     := ../../build/$(PROJECT_NAME)

# Target Board Settings (Default: Terasic DE2-115 / Cyclone IV)
FAMILY        ?= "Cyclone IV E"
DEVICE        ?= EP4CE115F29C7
TOP_LEVEL     ?= $(PROJECT_NAME)

# Extract .sv/.v files and +incdir+ paths from manifest
FILES   := $(shell grep -Ev '^\s*(#|$$|\+)' $(MANIFEST_PATH) | awk '{print $$1}')
INCDIRS := $(shell grep -E '^\s*\+incdir\+' $(MANIFEST_PATH) | sed -E 's/^\s*\+incdir\+//')

.PHONY: all init add_files set_board compile clean

# Default full build flow
all: init add_files set_board compile

# 1. Create folder and initialize empty Quartus project
init:
	@mkdir -p $(BUILD_DIR)
	@echo "Initializing project $(PROJECT_NAME) in $(BUILD_DIR)..."
	@cd $(BUILD_DIR) && quartus_sh --tcl_eval \
		project_new -overwrite $(PROJECT_NAME); \
		project_close

# 2. Register source files and include directories (re-runnable when manifest changes)
add_files:
	@echo "Updating source files in $(PROJECT_NAME)..."
	@cd $(BUILD_DIR) && quartus_sh --tcl_eval \
		project_open $(PROJECT_NAME); \
		remove_all_global_assignments -name SYSTEMVERILOG_FILE; \
		remove_all_global_assignments -name VERILOG_FILE; \
		remove_all_global_assignments -name SEARCH_PATH; \
		foreach inc {$(INCDIRS)} { \
			set_global_assignment -name SEARCH_PATH ../../$$inc; \
		}; \
		foreach f {$(FILES)} { \
			puts "Adding $$f"; \
			if {[string match "*.sv" $$f]} { \
				set_global_assignment -name SYSTEMVERILOG_FILE ../../$$f; \
			} else { \
				set_global_assignment -name VERILOG_FILE ../../$$f; \
			} \
		}; \
		project_close

# 3. Configure FPGA family, device, and top-level entity (re-runnable when switching boards)
set_board:
	@echo "Configuring device $(DEVICE) ($(FAMILY))..."
	@cd $(BUILD_DIR) && quartus_sh --tcl_eval \
		project_open $(PROJECT_NAME); \
		set_global_assignment -name FAMILY $(FAMILY); \
		set_global_assignment -name DEVICE $(DEVICE); \
		set_global_assignment -name TOP_LEVEL_ENTITY $(TOP_LEVEL); \
		project_close

# 4. Run full compilation
compile:
	@echo "Compiling $(PROJECT_NAME)..."
	@cd $(BUILD_DIR) && quartus_sh --flow compile $(PROJECT_NAME)

clean:
	@rm -rf $(BUILD_DIR)
