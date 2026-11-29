cmake_minimum_required(VERSION 3.14)

project(ChessEngine LANGUAGES C CXX)

# Configure sysroot BEFORE enabling languages to ensure compilers work? 
# Actually, project() enables languages. 
# For MacOS native we needed sysroot before.
# But for Emscripten we need toolchain first.
# Standard practice: define project, then check variables. Note: CMAKE_OSX_SYSROOT might need to be set before project on some cmake versions/generators if relying on it for compiler check?
# However, if we simply move project() up, Emscripten works.
# If MacOS breaks, we can revisit. Current priority is WASM.


set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Build type - Default to Release
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Source Files
set(FATHOM_SOURCES
    external/fathom/src/tbprobe.c
)
set_source_files_properties(${FATHOM_SOURCES} PROPERTIES LANGUAGE C)

set(ENGINE_SOURCES
    src/main.cpp
    src/eval/Evaluator.cpp
    src/eval/EvalContextMoECache.cpp
    src/eval/SimpleEvalContext.cpp
    src/search/TT.cpp
    src/search/Negamax.cpp
    src/search/MovePicker.cpp
    src/search/TablebaseFallback.cpp
    src/search/TimeManager.cpp
    src/search/MCTS.cpp
    src/uci/UCI.cpp
    src/uci/UciOptions.cpp
    src/platform/WasmSupport.cpp
    src/book/polyglot_book.cpp
    src/book/polyglot_keys.cpp
    src/tablebases/Tablebase.cpp
    ${CMAKE_SOURCE_DIR}/../preprocessing/src/FeatureExtractor.cpp
    ${CMAKE_SOURCE_DIR}/../preprocessing/src/FactorizedFeatureExtractor.cpp
    ${FATHOM_SOURCES}
)

# --- EMSCRIPTEN BUILD ---
if(EMSCRIPTEN)
    message(STATUS "Configuring for Emscripten (WASM)")

    # Optimization flags (WASM)
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -fno-math-errno -fno-trapping-math -fno-signed-zeros -freciprocal-math -ffp-contract=fast -flto -fexceptions -msimd128 -DNDEBUG")
    set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -O3 -fno-math-errno -fno-trapping-math -fno-signed-zeros -freciprocal-math -ffp-contract=fast -flto -fexceptions -msimd128 -DNDEBUG")

    # Build wasm engine without ONNX Runtime and require native bundle weights.
    set(IO_WASM_MODEL_PATH "${CMAKE_SOURCE_DIR}/../training/moe_cache/updated_loss_exported" CACHE PATH "Model directory embedded in wasm build")
    if(NOT EXISTS "${IO_WASM_MODEL_PATH}/native_weights.bin")
        message(FATAL_ERROR "IO_WASM_MODEL_PATH must contain native_weights.bin. Current: ${IO_WASM_MODEL_PATH}")
    endif()
    include_directories(
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/../preprocessing/include
        ${CMAKE_SOURCE_DIR}/../preprocessing/lib/chess
        ${CMAKE_SOURCE_DIR}/external/fathom/src
    )

    set(WASM_EMBED_BOOK_ARGS)
    set(WASM_BOOK_FILE "${CMAKE_SOURCE_DIR}/src/book/Perfect2023.bin")
    if(EXISTS "${WASM_BOOK_FILE}")
        list(APPEND WASM_EMBED_BOOK_ARGS "SHELL:--embed-file ${WASM_BOOK_FILE}@/book/Perfect2023.bin")
    else()
        message(WARNING "WASM opening book not found at ${WASM_BOOK_FILE}; continuing without embedded book")
    endif()

    add_executable(io-chess ${ENGINE_SOURCES})
    target_link_options(io-chess PRIVATE
        "-O3"
        "-flto"
        "-msimd128"
        "-sWASM=1"
        "-sALLOW_MEMORY_GROWTH=1"
        "-sINITIAL_MEMORY=536870912"
        "-sMAXIMUM_MEMORY=4GB"
        "-sUSE_PTHREADS=1"
        "-sPROXY_TO_PTHREAD=1"
        "-sPTHREAD_POOL_SIZE=8"
        "-sEXIT_RUNTIME=0"
        "-sINVOKE_RUN=0"
        "-sEXPORTED_RUNTIME_METHODS=['ccall','cwrap','callMain']"
        "-sENVIRONMENT=web,worker,node"
        "-sMODULARIZE=1"
        "-sEXPORT_NAME=createChessEngine"
        "-sSTACK_SIZE=5242880"
        "-sDEFAULT_PTHREAD_STACK_SIZE=1048576"
        "SHELL:--embed-file ${IO_WASM_MODEL_PATH}/native_weights.bin@/model/native_weights.bin"
        ${WASM_EMBED_BOOK_ARGS}
    )
    set_target_properties(io-chess PROPERTIES SUFFIX ".js")

    # Feature-only WASM (no ONNX, no pthreads)
    add_executable(feature_wasm
        src/feature_api.cpp
        ${CMAKE_SOURCE_DIR}/../preprocessing/src/FeatureExtractor.cpp
        ${CMAKE_SOURCE_DIR}/../preprocessing/src/FactorizedFeatureExtractor.cpp
    )
    set_target_properties(feature_wasm PROPERTIES SUFFIX ".js")
    target_compile_definitions(feature_wasm PRIVATE FEATURE_WASM_MAIN=1)
    target_link_options(feature_wasm PRIVATE
        "-sUSE_PTHREADS=0"
        "-sPROXY_TO_PTHREAD=0"
        "-sPTHREAD_POOL_SIZE=0"
        "-sEXIT_RUNTIME=0"
        "-sINVOKE_RUN=0"
        "-sEXPORTED_FUNCTIONS=['_malloc','_free']"
        "-sEXPORTED_RUNTIME_METHODS=['ccall','cwrap','HEAPU8','HEAPF32']"
        "-sENVIRONMENT=web,worker"
        "-sMODULARIZE=1"
        "-sEXPORT_NAME=createFeatureWasm"
    )

# --- NATIVE BUILD ---
else()
    message(STATUS "Configuring for Native (Linux/macOS)")

    # Keep native incremental evaluator hot path optimized even if the
    # user configured a Debug build directory for diagnostics elsewhere,
    # except in actual Debug configurations where -O0 -g is desired.
    if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
        set(NATIVE_ARCH_FLAG "-mcpu=native")
    else()
        set(NATIVE_ARCH_FLAG "-march=native")
    endif()

    set(IO_PGO_MODE "OFF" CACHE STRING "PGO mode: OFF, GENERATE, USE")
    set(IO_PGO_PROFILE "" CACHE FILEPATH "Path to merged PGO profile (or GCC profile dir) for PGO")
    set(IO_PGO_COMPILER_ID "${CMAKE_CXX_COMPILER_ID}" CACHE INTERNAL "Detected CXX compiler ID for build_pgo.sh")

    function(enable_native_perf_flags target_name)
        if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
            target_compile_options(${target_name} PRIVATE
                $<$<NOT:$<CONFIG:Debug>>:-O3;${NATIVE_ARCH_FLAG};-fno-math-errno;-fno-trapping-math;-fno-signed-zeros;-freciprocal-math;-ffp-contract=fast>)
            target_link_options(${target_name} PRIVATE )
            if(IO_PGO_MODE STREQUAL "GENERATE")
                if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                    target_compile_options(${target_name} PRIVATE -fprofile-instr-generate)
                    target_link_options(${target_name} PRIVATE -fprofile-instr-generate)
                else()
                    if(IO_PGO_PROFILE)
                        target_compile_options(${target_name} PRIVATE "-fprofile-generate=${IO_PGO_PROFILE}")
                        target_link_options(${target_name} PRIVATE "-fprofile-generate=${IO_PGO_PROFILE}")
                    else()
                        target_compile_options(${target_name} PRIVATE -fprofile-generate)
                        target_link_options(${target_name} PRIVATE -fprofile-generate)
                    endif()
                endif()
            elseif(IO_PGO_MODE STREQUAL "USE")
                if(NOT EXISTS "${IO_PGO_PROFILE}")
                    message(FATAL_ERROR "IO_PGO_MODE=USE requires an existing IO_PGO_PROFILE file/dir. Current: ${IO_PGO_PROFILE}")
                endif()
                if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
                    target_compile_options(${target_name} PRIVATE "-fprofile-instr-use=${IO_PGO_PROFILE}")
                    target_link_options(${target_name} PRIVATE "-fprofile-instr-use=${IO_PGO_PROFILE}")
                else()
                    target_compile_options(${target_name} PRIVATE "-fprofile-use=${IO_PGO_PROFILE}" -fprofile-correction -Wno-missing-profile)
                    target_link_options(${target_name} PRIVATE "-fprofile-use=${IO_PGO_PROFILE}" -fprofile-correction -Wno-missing-profile)
                endif()
            endif()
        endif()
    endfunction()

    # IPO/LTO
    include(CheckIPOSupported)
    check_ipo_supported(RESULT result OUTPUT output)
    if(result)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON)
    endif()

    # Optimization flags (Native)
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -fno-math-errno -fno-trapping-math -fno-signed-zeros -freciprocal-math -ffp-contract=fast ${NATIVE_ARCH_FLAG} -fno-plt -funroll-loops -DNDEBUG")
    else()
        set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -fno-math-errno -fno-trapping-math -fno-signed-zeros -freciprocal-math -ffp-contract=fast ${NATIVE_ARCH_FLAG} -funroll-loops -DNDEBUG")
    endif()
    set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")

    # OpenMP (Optional, for non-Apple platforms)
    if(NOT APPLE)
        find_package(OpenMP QUIET)
        if(OpenMP_CXX_FOUND)
            link_libraries(OpenMP::OpenMP_CXX)
            message(STATUS "OpenMP found and enabled")
        endif()
    endif()

    # Includes
    if(APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        execute_process(COMMAND xcrun --show-sdk-path OUTPUT_VARIABLE MACOS_SDK_PATH OUTPUT_STRIP_TRAILING_WHITESPACE)
        include_directories(SYSTEM "${MACOS_SDK_PATH}/usr/include/c++/v1")
    elseif(APPLE)
        message(STATUS "Non-Clang compiler on macOS detected; skipping libc++ include injection to avoid stdlib header conflicts")
    endif()
    include_directories(
        ${CMAKE_SOURCE_DIR}/src
        ${CMAKE_SOURCE_DIR}/../preprocessing/include
        ${CMAKE_SOURCE_DIR}/../preprocessing/lib/chess
        ${CMAKE_SOURCE_DIR}/external/fathom/src
    )

    # Main Engine (runtime only: native weights path, no ONNX runtime dependency)
    add_executable(io-chess ${ENGINE_SOURCES})
    target_link_libraries(io-chess pthread)
    enable_native_perf_flags(io-chess)

endif()
