# Usage: quartus_sh -t setup.tcl project root manifest family device top sdc pins
lassign $quartus(args) proj root manifest family device top sdc pins
package require ::quartus::project

if {[project_exists $proj]} {
    project_open -current_revision $proj
} else {
    project_new $proj
}

foreach a {SYSTEMVERILOG_FILE VERILOG_FILE VHDL_FILE SEARCH_PATH SDC_FILE} {
    remove_all_global_assignments -name $a
}

set fh [open $manifest r]
while {[gets $fh line] >= 0} {
    regsub {(//|#).*$} $line "" line
    set line [string trim $line]
    if {$line eq ""} continue

    if {[string match "+incdir+*" $line]} {
        foreach d [split [string range $line 8 end] +] {
            if {$d ne ""} {
                set_global_assignment -name SEARCH_PATH [file join $root $d]
            }
        }
        continue
    }
    if {[string match {[-+]*} $line]} {
        puts "Warning: ignoring unsupported manifest option: $line"
        continue
    }

    set path [file join $root $line]
    if {![file exists $path]} {
        error "File listed in manifest not found: $path"
    }
    switch -- [string tolower [file extension $path]] {
        .sv     { set_global_assignment -name SYSTEMVERILOG_FILE $path }
        .v      { set_global_assignment -name VERILOG_FILE $path }
        .vhd    -
        .vhdl   { set_global_assignment -name VHDL_FILE $path }
        .svh    -
        .vh     { puts "Header (found through +incdir+): $path" }
        default { puts "Warning: unknown file type: $path" }
    }
}
close $fh

set_global_assignment -name FAMILY $family
set_global_assignment -name DEVICE $device
set_global_assignment -name TOP_LEVEL_ENTITY $top
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files

if {[file exists $sdc]} {
    set_global_assignment -name SDC_FILE $sdc
} else {
    puts "Warning: no SDC file at $sdc, timing results will not be meaningful"
}
if {[file exists $pins]} {
    source $pins
} else {
    puts "Warning: no pin file at $pins, the fitter will choose pins"
}

export_assignments
project_close
