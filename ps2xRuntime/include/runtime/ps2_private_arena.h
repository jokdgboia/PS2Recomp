#pragma once
#include <cstdint>

// Guest memory the runtime allocates for itself (SIF packets, IOP host
// buffers, MPEG callback data). It comes from a private arena below the
// game's program (see ps2_runtime.cpp), not from the game's heap, so a game
// that claims all free RAM in one malloc (Manhunt) still leaves room for it.
// PS2Runtime::guestFree() hands addresses in the arena back to ps2PrivateFree.
uint32_t ps2PrivateMalloc(uint32_t size, uint32_t alignment = 16u);
bool ps2PrivateFree(uint32_t guestAddr);
