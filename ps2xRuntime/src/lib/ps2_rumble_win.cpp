// Controller vibration on Windows: the DualShock 2 motors the game drives
// (scePadSetActDirect, Kernel/Stubs/Pad.cpp) played on the first connected
// XInput controller (Xbox and most PC pads). The large motor (0-255) goes to
// the left, low-frequency motor; the small one (on/off) to the right motor at
// a lighter level, as on the Mac (ps2_rumble_mac.mm).
//
// The game thread only stores the levels (ps2xRumbleSet); the window thread
// applies them (ps2xRumbleUpdate) when they change. The motors stop when the
// game has not set them for half a second (loading, a stalled frame), when the
// window is in the background, and at exit. A controller is looked for every
// 2 s until one answers, and again after it is unplugged. controls.txt
// "vibration = no" turns it off.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <Xinput.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>

bool ps2xVibrationSetting(); // ps2_pad.cpp: controls.txt "vibration"

namespace
{
    std::atomic<uint32_t> g_motors{0};    // bit 8: small motor on; bits 0-7: large motor level
    std::atomic<int64_t> g_lastSetMs{0};

    // Window thread only.
    uint32_t g_applied = ~0u;
    int g_controller = -1; // XInput user index in use
    int64_t g_lastSearchMs = -10000;

    int64_t nowMs()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
}

void ps2xRumbleSet(bool smallMotor, uint8_t largeMotor)
{
    g_motors.store((smallMotor ? 0x100u : 0u) | largeMotor, std::memory_order_relaxed);
    g_lastSetMs.store(nowMs(), std::memory_order_relaxed);
}

// Window thread, once per window pass. `active`: the game window is in front.
void ps2xRumbleUpdate(bool active)
{
    static const bool s_on = ps2xVibrationSetting();
    if (!s_on)
        return;
    const int64_t now = nowMs();
    uint32_t motors = g_motors.load(std::memory_order_relaxed);
    if (!active || now - g_lastSetMs.load(std::memory_order_relaxed) > 500)
        motors = 0u;
    if (g_controller < 0)
    {
        if (now - g_lastSearchMs < 2000)
            return;
        g_lastSearchMs = now;
        for (DWORD i = 0; i < XUSER_MAX_COUNT; ++i)
        {
            XINPUT_STATE state{};
            if (XInputGetState(i, &state) == ERROR_SUCCESS)
            {
                g_controller = static_cast<int>(i);
                g_applied = ~0u;
                std::fprintf(stderr, "[rumble] vibration on XInput controller %lu\n", static_cast<unsigned long>(i));
                break;
            }
        }
        if (g_controller < 0)
            return;
    }
    if (motors == g_applied)
        return;
    XINPUT_VIBRATION vibration{};
    vibration.wLeftMotorSpeed = static_cast<WORD>((motors & 0xFFu) * 257u);
    vibration.wRightMotorSpeed = (motors & 0x100u) ? static_cast<WORD>(0x6000) : static_cast<WORD>(0);
    if (XInputSetState(static_cast<DWORD>(g_controller), &vibration) == ERROR_SUCCESS)
        g_applied = motors;
    else
    {
        g_controller = -1; // unplugged: look again
        g_applied = ~0u;
    }
}

void ps2xRumbleShutdown()
{
    if (g_controller < 0)
        return;
    XINPUT_VIBRATION off{};
    XInputSetState(static_cast<DWORD>(g_controller), &off);
}
