/**
 * @file WasmSupport.cpp
 * @brief Implementation of platform-specific utilities.
 */

#include "WasmSupport.h"
#include <iostream>

#ifdef __EMSCRIPTEN__
#include <cstdio>
#include <emscripten.h>
#include <emscripten/threading.h>

// Futex-based stdin notification: instead of polling with sleep_for(5ms),
// the UCI loop waits on this flag. JS calls notify_stdin() after writing
// data to the SharedArrayBuffer, waking the futex immediately.
static int32_t g_stdinReady __attribute__((aligned(4))) = 0;

extern "C" EMSCRIPTEN_KEEPALIVE void notify_stdin() {
  __atomic_store_n(&g_stdinReady, 1, __ATOMIC_SEQ_CST);
  emscripten_futex_wake(&g_stdinReady, 1);
}

namespace platform {
bool waitForStdin() {
  // WASM non-blocking stdin: Module.stdin returns null when no data
  // is available, causing std::getline to fail with EOF. Clear both
  // the C++ stream and musl FILE* EOF flag, then wait for JS to
  // signal new data via notify_stdin() instead of polling.
  std::cin.clear();
  clearerr(stdin);
  // Wait once on futex until JS signals data is available (or 5s safety
  // timeout expires so caller can retry std::getline if a notify was missed).
  if (__atomic_exchange_n(&g_stdinReady, 0, __ATOMIC_SEQ_CST) == 0) {
    emscripten_futex_wait(&g_stdinReady, 0, 5000.0);
    __atomic_store_n(&g_stdinReady, 0, __ATOMIC_SEQ_CST);
  }
  return true;
}
} // namespace platform

#else // Native

namespace platform {
bool waitForStdin() {
  // On native platforms, EOF on stdin means the pipe is closed.
  return false;
}
} // namespace platform

#endif
