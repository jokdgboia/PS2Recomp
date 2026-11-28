// Controller vibration where no host support exists (see ps2_rumble_mac.mm).
#include <cstdint>

void ps2xRumbleSet(bool, uint8_t) {}
void ps2xRumbleUpdate(bool) {}
void ps2xRumbleShutdown() {}
