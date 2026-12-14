set(host_options)
if(KERNELDEC_WINDOWS_HOST)
    list(APPEND host_options -Xcompiler=/Zc:preprocessor)
endif()

# Each job needs a separate log: execute_process pipes stdout to the next job.
if(DEFINED KERNELDEC_COMPILE_JOB)
    set(log_path "${KERNELDEC_COMPILE_JOB}.nvcc.log")
    function(job_failed reason)
        file(REMOVE "${KERNELDEC_COMPILE_JOB}.decompiled.ptx")
        file(APPEND "${log_path}" "\n${reason}\n")
        message(FATAL_ERROR "${KERNELDEC_COMPILE_JOB}: ${reason}")
    endfunction()

    # External symbols need a library at link time; unified globals need a symbol index.
    set(relocatable_options)
    set(assembler_options)
    if(KERNELDEC_RELOCATABLE)
        list(APPEND relocatable_options --relocatable-device-code=true)
        list(APPEND assembler_options --compile-only)
    endif()
    execute_process(
        COMMAND "${KERNELDEC_NVCC}" --ptx --std=c++17
            --gpu-architecture=${KERNELDEC_ARCHITECTURE} ${relocatable_options} ${host_options}
            "${KERNELDEC_COMPILE_JOB}.decompiled.cu" -o "${KERNELDEC_COMPILE_JOB}.decompiled.ptx"
        OUTPUT_VARIABLE compiler_output
        ERROR_VARIABLE compiler_error
        RESULT_VARIABLE compiler_result
        TIMEOUT 600
    )
    file(WRITE "${log_path}"
        "NVCC result: ${compiler_result}\n${compiler_output}\n${compiler_error}")
    if(NOT "${compiler_result}" STREQUAL "0")
        job_failed("NVCC failed (${compiler_result})")
    endif()
    if(NOT EXISTS "${KERNELDEC_COMPILE_JOB}.decompiled.ptx")
        job_failed("NVCC succeeded without producing PTX")
    endif()
    file(SIZE "${KERNELDEC_COMPILE_JOB}.decompiled.ptx" recompiled_size)
    if(recompiled_size EQUAL 0)
        job_failed("NVCC produced empty PTX")
    endif()
    if(KERNELDEC_PTXAS_ARCHITECTURE)
        foreach(ptx IN ITEMS "${KERNELDEC_COMPILE_JOB}.ptx" "${KERNELDEC_COMPILE_JOB}.decompiled.ptx")
            # Unsynchronized shfl/vote cannot be assembled from compute_75 PTX.
            if(KERNELDEC_PTXAS_ORIGINAL_ONLY AND ptx STREQUAL "${KERNELDEC_COMPILE_JOB}.decompiled.ptx")
                continue()
            endif()
            file(REMOVE "${ptx}.cubin")
            file(APPEND "${log_path}" "\nptxas ${KERNELDEC_PTXAS_ARCHITECTURE} ${ptx}\n")
            execute_process(
                COMMAND "${KERNELDEC_PTXAS}" --gpu-name=${KERNELDEC_PTXAS_ARCHITECTURE}
                    ${assembler_options} "${ptx}"
                    -o "${ptx}.cubin"
                OUTPUT_VARIABLE assembler_output
                ERROR_VARIABLE assembler_error
                RESULT_VARIABLE assembler_result
                TIMEOUT 300
            )
            file(APPEND "${log_path}" "ptxas result: ${assembler_result}\n${assembler_output}\n${assembler_error}")
            if(NOT "${assembler_result}" STREQUAL "0")
                file(REMOVE "${ptx}.cubin")
                job_failed("ptxas failed (${assembler_result}) for ${ptx}")
            endif()
            if(NOT EXISTS "${ptx}.cubin")
                job_failed("ptxas succeeded without producing ${ptx}.cubin")
            endif()
            file(SIZE "${ptx}.cubin" cubin_size)
            if(cubin_size EQUAL 0)
                file(REMOVE "${ptx}.cubin")
                job_failed("ptxas produced empty ${ptx}.cubin")
            endif()
            if(KERNELDEC_NVDISASM)
                execute_process(
                    COMMAND "${KERNELDEC_NVDISASM}" -c "${ptx}.cubin"
                    OUTPUT_FILE "${ptx}.sass"
                    ERROR_VARIABLE disassembly_error
                    RESULT_VARIABLE disassembly_result
                    TIMEOUT 120
                )
                if(NOT "${disassembly_result}" STREQUAL "0")
                    file(REMOVE "${ptx}.cubin" "${ptx}.sass")
                    job_failed("nvdisasm failed (${disassembly_result}) for ${ptx}: ${disassembly_error}")
                endif()
            endif()
            file(REMOVE "${ptx}.cubin")
        endforeach()
    endif()
    return()
endif()

foreach(required IN ITEMS KERNELDEC_EXECUTABLE KERNELDEC_PROBE_GENERATOR KERNELDEC_NVCC KERNELDEC_FIXTURES KERNELDEC_FIXTURE_DIR KERNELDEC_OUTPUT_DIR)
    if(NOT DEFINED ${required} OR "${${required}}" STREQUAL "")
        message(FATAL_ERROR "Missing ${required} for CUDA compiler validation")
    endif()
endforeach()

cmake_host_system_information(RESULT jobs QUERY NUMBER_OF_LOGICAL_CORES)
if(DEFINED ENV{KERNELDEC_CUDA_JOBS})
    set(requested_jobs "$ENV{KERNELDEC_CUDA_JOBS}")
    if(NOT requested_jobs MATCHES "^0*[1-9][0-9]*$")
        message(FATAL_ERROR "KERNELDEC_CUDA_JOBS must be a positive decimal integer")
    endif()
    if(requested_jobs LESS jobs)
        set(jobs "${requested_jobs}")
    endif()
endif()

file(MAKE_DIRECTORY "${KERNELDEC_OUTPUT_DIR}")
file(GLOB stale_modules "${KERNELDEC_OUTPUT_DIR}/generated_probes*")
if(stale_modules)
    file(REMOVE ${stale_modules})
endif()
string(TIMESTAMP started "%s")
execute_process(
    COMMAND "${KERNELDEC_PROBE_GENERATOR}" "${KERNELDEC_OUTPUT_DIR}"
    OUTPUT_VARIABLE generator_output
    ERROR_VARIABLE generator_error
    RESULT_VARIABLE generator_result
    TIMEOUT 30
)
if(NOT "${generator_result}" STREQUAL "0")
    message(FATAL_ERROR "Probe generation failed (${generator_result}):\n${generator_error}")
endif()
message(STATUS "Generated semantic probe forms:\n${generator_output}")
# The _doc_ modules are compile-only.
string(REGEX MATCHALL "module generated_probes_sm[0-9]+[af]?_(doc_)?[0-9]+" probe_modules "${generator_output}")
if(NOT probe_modules)
    message(FATAL_ERROR "Probe generation listed no modules")
endif()
foreach(probe_module IN LISTS probe_modules)
    string(REPLACE "module " "" probe_module "${probe_module}")
    list(APPEND KERNELDEC_FIXTURES "${probe_module}")
    if(generator_output MATCHES "module ${probe_module}: [^\n]*\\[rdc\\]")
        list(APPEND KERNELDEC_RDC_FIXTURES "${probe_module}")
    endif()
    if(generator_output MATCHES "module ${probe_module}: [^\n]*\\[legacy\\]")
        set(legacy_${probe_module} ON)
    endif()
    if(KERNELDEC_NVDISASM AND generator_output MATCHES "module ${probe_module}: [^\n]*\\[machine\\]")
        set(disassembler_${probe_module} "${KERNELDEC_NVDISASM}")
    endif()
endforeach()

foreach(fixture IN LISTS KERNELDEC_FIXTURES)
    set(input "${KERNELDEC_FIXTURE_DIR}/${fixture}.ptx")
    set(architecture compute_80)
    set(nvcc_${fixture} "${KERNELDEC_NVCC}")
    set(assembler_${fixture})
    set(relocatable_${fixture} OFF)
    list(FIND KERNELDEC_RDC_FIXTURES "${fixture}" rdc_index)
    if(rdc_index GREATER -1)
        set(relocatable_${fixture} ON)
    endif()
    if(fixture MATCHES "^generated_probes_sm([0-9]+[af]?)_(doc_)?[0-9]+$")
        set(input "${KERNELDEC_OUTPUT_DIR}/${fixture}.ptx")
        set(architecture "compute_${CMAKE_MATCH_1}")
        if(CMAKE_MATCH_2)
            set(assembler_${fixture} "sm_${CMAKE_MATCH_1}")
        endif()
        # The primary toolkit starts at sm_75. Legacy warp instructions need a
        # pre-Volta virtual target for the recompiled PTX to remain assemblable.
        string(REGEX MATCH "^[0-9]+" target_number "${CMAKE_MATCH_1}")
        if(legacy_${fixture})
            set(assembler_${fixture} sm_75)
            if("${KERNELDEC_LEGACY_NVCC}" STREQUAL "")
                set(architecture compute_75)
                set(ptxas_original_only_${fixture} ON)
            else()
                set(nvcc_${fixture} "${KERNELDEC_LEGACY_NVCC}")
                set(architecture compute_60)
            endif()
        elseif(target_number LESS 75)
            set(architecture compute_75)
            if(assembler_${fixture})
                set(assembler_${fixture} sm_75)
                set(ptxas_original_only_${fixture} ON)
            endif()
        endif()
    endif()
    set(base "${KERNELDEC_OUTPUT_DIR}/${fixture}")
    file(REMOVE "${base}.decompiled.cu" "${base}.decompiled.ptx" "${base}.nvcc.log")
    execute_process(
        COMMAND "${KERNELDEC_EXECUTABLE}" decompile "${input}"
        OUTPUT_FILE "${base}.decompiled.cu"
        ERROR_VARIABLE decompile_error
        RESULT_VARIABLE decompile_result
        TIMEOUT 10
    )
    if(NOT "${decompile_result}" STREQUAL "0")
        file(REMOVE "${base}.decompiled.cu")
        message(FATAL_ERROR "${fixture}: kerneldec decompile failed (${decompile_result}):\n${decompile_error}")
    endif()
    file(SIZE "${base}.decompiled.cu" emitted_size)
    if(emitted_size EQUAL 0)
        message(FATAL_ERROR "${fixture}: kerneldec decompile produced empty CUDA output")
    endif()
    set(architecture_${fixture} ${architecture})
endforeach()
string(TIMESTAMP decompiled "%s")

get_filename_component(nvcc_directory "${KERNELDEC_NVCC}" DIRECTORY)
set(ptxas "${nvcc_directory}/ptxas")
if(EXISTS "${ptxas}.exe")
    set(ptxas "${ptxas}.exe")
endif()

function(pool_failure member reason)
    set(log_path "${KERNELDEC_OUTPUT_DIR}/${member}.nvcc.log")
    set(tail "No compiler log available")
    if(EXISTS "${log_path}")
        file(SIZE "${log_path}" size)
        set(offset 0)
        if(size GREATER 8192)
            math(EXPR offset "${size} - 8192")
        endif()
        file(READ "${log_path}" tail OFFSET ${offset} LIMIT 8192)
    endif()
    file(REMOVE "${KERNELDEC_OUTPUT_DIR}/${member}.decompiled.ptx")
    message(FATAL_ERROR "${member}: ${reason}\nLog tail (${log_path}):\n${tail}")
endfunction()

list(LENGTH KERNELDEC_FIXTURES fixture_count)
set(batch_size 0)
set(batch_fixtures)
set(compiled 0)
foreach(fixture IN LISTS KERNELDEC_FIXTURES)
    list(APPEND batch_fixtures "${fixture}")
    math(EXPR batch_size "${batch_size} + 1")
    math(EXPR compiled "${compiled} + 1")
    if(batch_size LESS jobs AND compiled LESS fixture_count)
        continue()
    endif()
    set(batch)
    foreach(member IN LISTS batch_fixtures)
        list(APPEND batch COMMAND "${CMAKE_COMMAND}"
            "-DKERNELDEC_COMPILE_JOB=${KERNELDEC_OUTPUT_DIR}/${member}"
            "-DKERNELDEC_NVCC=${nvcc_${member}}"
            "-DKERNELDEC_ARCHITECTURE=${architecture_${member}}"
            "-DKERNELDEC_PTXAS=${ptxas}"
            "-DKERNELDEC_NVDISASM=${disassembler_${member}}"
            "-DKERNELDEC_PTXAS_ARCHITECTURE=${assembler_${member}}"
            "-DKERNELDEC_PTXAS_ORIGINAL_ONLY=${ptxas_original_only_${member}}"
            "-DKERNELDEC_RELOCATABLE=${relocatable_${member}}"
            "-DKERNELDEC_WINDOWS_HOST=${KERNELDEC_WINDOWS_HOST}" -P "${CMAKE_CURRENT_LIST_FILE}")
    endforeach()
    execute_process(${batch}
        OUTPUT_QUIET
        ERROR_VARIABLE pool_error
        RESULTS_VARIABLE pool_results
        TIMEOUT 1200
    )
    # A pool timeout can return one diagnostic instead of per-command results.
    list(LENGTH pool_results result_count)
    if(NOT result_count EQUAL batch_size)
        message(FATAL_ERROR "CUDA compile pool failed for ${batch_fixtures} (${pool_results}):\n${pool_error}")
    endif()
    set(index 0)
    foreach(member IN LISTS batch_fixtures)
        list(GET pool_results ${index} member_result)
        math(EXPR index "${index} + 1")
        set(base "${KERNELDEC_OUTPUT_DIR}/${member}")
        if(NOT "${member_result}" STREQUAL "0")
            pool_failure("${member}" "CUDA compile worker failed (${member_result})")
        endif()
        if(NOT EXISTS "${base}.nvcc.log")
            pool_failure("${member}" "Missing NVCC log")
        endif()
        file(READ "${base}.nvcc.log" header LIMIT 32)
        if(NOT header MATCHES "^NVCC result: 0\n")
            pool_failure("${member}" "Missing successful NVCC result")
        endif()
        if(NOT EXISTS "${base}.decompiled.ptx")
            pool_failure("${member}" "Missing PTX after successful compilation")
        endif()
        file(SIZE "${base}.decompiled.ptx" recompiled_size)
        if(recompiled_size EQUAL 0)
            pool_failure("${member}" "Empty PTX after successful compilation")
        endif()
        message(STATUS "${member}: compiled freshly emitted CUDA to ${base}.decompiled.ptx")
        if(assembler_${member})
            execute_process(
                COMMAND "${KERNELDEC_PROBE_GENERATOR}" --check-opcodes "${base}.opcodes"
                    "${base}.ptx" "${base}.decompiled.ptx"
                OUTPUT_VARIABLE opcode_output
                ERROR_VARIABLE opcode_error
                RESULT_VARIABLE opcode_result
                TIMEOUT 60
            )
            if(NOT "${opcode_result}" STREQUAL "0")
                message(FATAL_ERROR "${member}: PTX opcode check failed:\n${opcode_error}${opcode_output}")
            endif()
            if(legacy_${member})
                set(validation "legacy warp (${architecture_${member}})")
                if(ptxas_original_only_${member})
                    string(APPEND validation " compile only (no KERNELDEC_LEGACY_NVCC; no GPU differential)")
                endif()
            else()
                set(validation "compile only (doc-derived)")
            endif()
            if(ptxas_original_only_${member})
                set(assembled "original PTX only")
            else()
                set(assembled "original and recompiled PTX")
            endif()
            message(STATUS "${member}: ${validation}: ptxas ${assembler_${member}} assembled ${assembled}; ${opcode_output}")
            if(disassembler_${member})
                execute_process(
                    COMMAND "${KERNELDEC_PROBE_GENERATOR}" --check-machine "${base}.entries"
                        "${base}.ptx.sass" "${base}.decompiled.ptx.sass"
                    OUTPUT_VARIABLE machine_output
                    ERROR_VARIABLE machine_error
                    RESULT_VARIABLE machine_result
                    TIMEOUT 60
                )
                if(NOT "${machine_result}" STREQUAL "0")
                    message(FATAL_ERROR "${member}: machine-code comparison failed (${machine_result}):\n${machine_error}${machine_output}")
                endif()
                file(REMOVE "${base}.ptx.sass" "${base}.decompiled.ptx.sass")
                message(STATUS "${member}: ${machine_output}")
            endif()
        elseif(member MATCHES "^generated_probes_sm[0-9]+[af]?_[0-9]+$")
            execute_process(
                COMMAND "${KERNELDEC_PROBE_GENERATOR}" --check-memory "${base}.entries"
                    "${base}.ptx" "${base}.decompiled.ptx"
                OUTPUT_VARIABLE memory_output
                ERROR_VARIABLE memory_error
                RESULT_VARIABLE memory_result
                TIMEOUT 60
            )
            if(NOT "${memory_result}" STREQUAL "0")
                message(FATAL_ERROR "${member}: PTX memory check failed (${memory_result}):\n${memory_error}${memory_output}")
            endif()
            message(STATUS "${member}: ${memory_output}")
        endif()
    endforeach()
    set(batch_size 0)
    set(batch_fixtures)
endforeach()
string(TIMESTAMP finished "%s")
math(EXPR decompile_seconds "${decompiled} - ${started}")
math(EXPR compile_seconds "${finished} - ${decompiled}")
message(STATUS "Generated and decompiled in ${decompile_seconds} s; compiled ${fixture_count} modules with up to ${jobs} concurrent NVCC jobs in ${compile_seconds} s")
