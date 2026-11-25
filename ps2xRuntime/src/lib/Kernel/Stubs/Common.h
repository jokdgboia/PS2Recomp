#pragma once

#include <cstdint>

// GS drawing may run on a worker thread; this waits for queued drawing (ps2_runtime.cpp).
extern void (*g_ps2GsSyncHook)();
// With the GS worker: queue a display register write behind the drawing (ps2_runtime.cpp).
extern void (*g_ps2GsDisplayWriteHook)(uint32_t regOffset, uint64_t value, uint64_t vsyncTick);
#include "ps2_stubs.h"
#include "ps2_log.h"
#include "ps2_runtime.h"
#include "ps2_runtime_macros.h"
#include "ps2_syscalls.h"
#include "Unimplemented.h"

#include <iostream>
#include <algorithm>
#include <array>
#include <cctype>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <ctime>
#include <fstream>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <filesystem>
#include <mutex>
#include <atomic>
#include <limits>

#include "ps2_host_backend.h"
#include "Helpers/Support.h"
