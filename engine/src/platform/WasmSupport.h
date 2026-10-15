#pragma once

/**
 * @file WasmSupport.h
 * @brief Platform-specific utilities for WebAssembly execution.
 *
 * Provides synchronization primitives necessary when running the engine
 * as a WebWorker via Emscripten.
 */

namespace platform {

/**
 * @brief Waits for standard input to become available.
 * 
 * On native platforms, this returns false immediately, allowing the caller 
 * to handle EOF appropriately. On WebAssembly (WASM), it blocks on a futex 
 * until JavaScript signals that new data is available to be read.
 * 
 * @return true if data is ready, false if EOF or not applicable.
 */
bool waitForStdin();

} // namespace platform
