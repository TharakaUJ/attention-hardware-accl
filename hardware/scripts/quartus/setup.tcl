# Settings arrive as environment variables set by the Makefile
foreach {var name} {proj PROJECT root ROOT manifest MANIFEST family FAMILY
                    device DEVICE top TOP sdc SDC pins PINS} {
    set $var $::env(Q_$name)
}
package require ::quartus::project

if {[project_exists $proj]} {
    project_open -current_revision $proj
} else {
    project_new $proj
}

foreach a {SYSTEMVERILOG_FILE VERILOG_FILE VHDL_FILE SEARCH_PATH SDC_FILE VERILOG_MACRO} {
    remove_all_global_assignments -name $a
}

proc add_source {path} {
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

set fh [open $manifest r]
while {[gets $fh line] >= 0} {
    regsub {(//|#).*$} $line "" line
    set line [string trim $line]
    set tokens [regexp -all -inline {\S+} $line]
    for {set i 0} {$i < [llength $tokens]} {incr i} {
        set tok [lindex $tokens $i]
        if {[regexp {^\+incdir\+(.*)$} $tok -> dirs]} {
            foreach d [split $dirs +] {
                if {$d ne ""} { set_global_assignment -name SEARCH_PATH [file join $root $d] }
            }
        } elseif {[regexp {^\+define\+(.*)$} $tok -> defs]} {
            foreach d [split $defs +] {
                if {$d ne ""} { set_global_assignment -name VERILOG_MACRO $d }
            }
        } elseif {[regexp {^-([DIy])(.*)$} $tok -> flag val]} {
            if {$val eq ""} { set val [lindex $tokens [incr i]] }
            if {$flag eq "D"} {
                set_global_assignment -name VERILOG_MACRO $val
            } else {
                set_global_assignment -name SEARCH_PATH [file join $root $val]
            }
        } elseif {[string match {[-+]*} $tok]} {
            puts "Warning: ignoring unsupported manifest option: $tok"
        } elseif {[regexp {(^tb_|_tb\.)} [file tail $tok]]} {
            puts "Skipping testbench: $tok"
        } else {
            add_source [file join $root $tok]
        }
    }
}
close $fh

set_global_assignment -name FAMILY $family
set_global_assignment -name DEVICE $device
set_global_assignment -name TOP_LEVEL_ENTITY $top
set_global_assignment -name PROJECT_OUTPUT_DIRECTORY output_files
set_global_assignment -name SMART_RECOMPILE ON
set_global_assignment -name NUM_PARALLEL_PROCESSORS ALL

if {[file exists $sdc]} {
    set_global_assignment -name SDC_FILE $sdc
} else {
    puts "Warning: no SDC file at $sdc, timing results will not be meaningful"
}
if {[file exists $pins]} {
    # Clear old pin settings only when a pin file replaces them
    remove_all_instance_assignments -name *
    remove_all_instance_assignments -name LOCATION
    source $pins
} else {
    puts "Warning: no pin file at $pins, the fitter will choose pins"
}

export_assignments
project_close
