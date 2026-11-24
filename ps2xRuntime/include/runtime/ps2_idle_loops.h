#ifndef PS2_IDLE_LOOPS_H
#define PS2_IDLE_LOOPS_H

#include <cstdint>

struct R5900Context;

// Guest loops that only poll for a change made by an interrupt handler (for
// example RenderWare waiting for its frame's DMA and vblank). On a PS2 the
// loop burns real time; recompiled, every pass is a few scheduler dispatches
// that charge only a few EE cycles, so the emulated clock crawls and the game
// cannot even wait at full speed. A game override registers the loop's head:
// whenever the scheduler is about to run it and stillWaiting() says another
// pass would change nothing, the EE clock jumps to the next scheduled event
// (at most 1 ms, never past an EE timer interrupt), which is what spinning
// until then would have done. Host pacing still holds events to real time.
using Ps2IdleLoopCheck = bool (*)(const R5900Context &context, const uint8_t *rdram);
void ps2xRegisterIdleLoop(uint32_t pc, Ps2IdleLoopCheck stillWaiting);

#endif
