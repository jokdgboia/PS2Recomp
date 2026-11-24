// Used when src/lib/vu/aot/ holds no generated blocks (a clean checkout):
// no translated VU1 code, everything runs in the interpreter. Run the game
// with PS2X_VU1CAPTURE=<dir>, then tools/vu1_aot.py, to generate the blocks.
#include "runtime/ps2_vu1_aot.h"

const Vu1AotBlockInfo *vu1AotBlocks(size_t &count)
{
    count = 0;
    return nullptr;
}
