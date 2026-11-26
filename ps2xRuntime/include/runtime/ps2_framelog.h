#pragma once

#include <cstdint>

// Frame timeline (diagnostic): PS2X_FRAMELOG=START:SECS records events with
// host time from START seconds for SECS seconds and writes them to
// framelog.txt (in the working directory) when the window ends, for seeing
// where a game frame's time goes. One line per event: microseconds since
// the runner started, the kind and up to three values.
//   K  game thread hands transfers to the DMA worker: bytes, DMA end cause or -1, vsync
//   S  DMA worker starts a job: bytes, kind (0 GIF, 1 VIF1, 2 display)
//   E  DMA worker finished it: microseconds it took, DMA end cause or -1
//   A  game thread applies worker completions: how many
//   W  game thread waited for the worker: microseconds
//   V  vblank: vsync count, 1 if the game showed a new frame
//   P  vblank pacing wait: microseconds, 1 if an event woke it early
extern const bool g_frameLogOn;
void ps2xFrameLog(char kind, int64_t a = 0, int64_t b = 0, int64_t c = 0);
void ps2xFrameLogFlushIfDone();
