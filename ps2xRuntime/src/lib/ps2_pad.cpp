#include "runtime/ps2_pad.h"
#include "ps2_host_backend.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    constexpr uint8_t kPadAnalogMarker = 0x73;
    constexpr uint8_t kPadStickCenter = 0x80;

    constexpr uint16_t PAD_LEFT = 0x0080u;
    constexpr uint16_t PAD_DOWN = 0x0040u;
    constexpr uint16_t PAD_RIGHT = 0x0020u;
    constexpr uint16_t PAD_UP = 0x0010u;
    constexpr uint16_t PAD_START = 0x0008u;
    constexpr uint16_t PAD_R3 = 0x0004u;
    constexpr uint16_t PAD_L3 = 0x0002u;
    constexpr uint16_t PAD_SELECT = 0x0001u;
    constexpr uint16_t PAD_SQUARE = 0x8000u;
    constexpr uint16_t PAD_CROSS = 0x4000u;
    constexpr uint16_t PAD_CIRCLE = 0x2000u;
    constexpr uint16_t PAD_TRIANGLE = 0x1000u;
    constexpr uint16_t PAD_R1 = 0x0800u;
    constexpr uint16_t PAD_L1 = 0x0400u;
    constexpr uint16_t PAD_R2 = 0x0200u;
    constexpr uint16_t PAD_L2 = 0x0100u;
}

// Seconds since the runner started; shared by the scripted presses and the
// call profiler so their windows line up.
static const std::chrono::steady_clock::time_point g_hostStart = std::chrono::steady_clock::now();

double ps2xHostSeconds()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - g_hostStart).count();
}

namespace
{
    // PS2X_AUTOPRESS="35:X,40:X,45:ST,200:LU:5" presses a button (or pushes
    // a stick) at the given number of seconds after the runner started, for
    // 0.2 s or the optional third field in seconds. Buttons: X O S T (cross
    // circle square triangle), ST, SE, U, D, L, R (d-pad), L1, R1, L2, R2.
    // Sticks: LU LD LL LR (left), RU RD RL RR (right), pushed fully.
    // A leading v counts emulated vsyncs instead (60 a second of game time):
    // "v900:X,v8400:LU:600" presses X at vsync 900 for 12 vsyncs and pushes
    // the left stick up from vsync 8400 for 600 vsyncs. Game time is the same
    // in every run whatever the host speed, so such a route replays the same.
    // For reproducing sequences without a person at the keyboard.
    struct AutoPress
    {
        double start = 0.0;     // seconds, or vsyncs when byVsync
        double duration = 0.2;  // same unit as start
        bool byVsync = false;
        uint16_t bit = 0;
        int stick = -1; // 0..3 = data[4..7] byte index offset, with value below
        uint8_t stickValue = 0x80;
        bool logged = false;
    };

    // Where a press stands on its own clock.
    double autoPressNow(const AutoPress &press, uint64_t vsyncTick)
    {
        return press.byVsync ? static_cast<double>(vsyncTick) : ps2xHostSeconds();
    }

    bool autoPressActive(const AutoPress &press, uint64_t vsyncTick)
    {
        const double now = autoPressNow(press, vsyncTick);
        return now >= press.start && now < press.start + press.duration;
    }

    void logAutoPress(const AutoPress &press, uint64_t vsyncTick, const char *what, unsigned value)
    {
        if (press.byVsync)
            std::fprintf(stderr, "[autopress] vsync=%llu t=%.1f %s 0x%04x for %.0f vsyncs\n",
                         static_cast<unsigned long long>(vsyncTick), ps2xHostSeconds(), what, value, press.duration);
        else
            std::fprintf(stderr, "[autopress] t=%.1f %s 0x%04x for %.1f s\n", ps2xHostSeconds(), what, value, press.duration);
    }

    // Stick pushes: data[4] right X, data[5] right Y, data[6] left X, data[7] left Y.
    bool autoPressStick(const std::string &name, int &index, uint8_t &value)
    {
        if (name == "LU") { index = 3; value = 0x00; return true; }
        if (name == "LD") { index = 3; value = 0xFF; return true; }
        if (name == "LL") { index = 2; value = 0x00; return true; }
        if (name == "LR") { index = 2; value = 0xFF; return true; }
        if (name == "RU") { index = 1; value = 0x00; return true; }
        if (name == "RD") { index = 1; value = 0xFF; return true; }
        if (name == "RL") { index = 0; value = 0x00; return true; }
        if (name == "RR") { index = 0; value = 0xFF; return true; }
        return false;
    }

    uint16_t autoPressBit(const std::string &name)
    {
        if (name == "X") return PAD_CROSS;
        if (name == "O") return PAD_CIRCLE;
        if (name == "S") return PAD_SQUARE;
        if (name == "T") return PAD_TRIANGLE;
        if (name == "ST") return PAD_START;
        if (name == "SE") return PAD_SELECT;
        if (name == "U") return PAD_UP;
        if (name == "D") return PAD_DOWN;
        if (name == "L") return PAD_LEFT;
        if (name == "R") return PAD_RIGHT;
        if (name == "L1") return PAD_L1;
        if (name == "R1") return PAD_R1;
        if (name == "L2") return PAD_L2;
        if (name == "R2") return PAD_R2;
        return 0u;
    }

    std::vector<AutoPress> &autoPresses()
    {
        static std::vector<AutoPress> presses = []()
        {
            std::vector<AutoPress> list;
            const char *script = std::getenv("PS2X_AUTOPRESS");
            if (!script)
                return list;
            std::string text(script);
            size_t start = 0;
            while (start < text.size())
            {
                size_t end = text.find(',', start);
                if (end == std::string::npos)
                    end = text.size();
                const std::string item = text.substr(start, end - start);
                const size_t colon = item.find(':');
                if (colon != std::string::npos)
                {
                    AutoPress press;
                    const char *when = item.c_str();
                    if (*when == 'v' || *when == 'V')
                    {
                        press.byVsync = true;
                        press.duration = 12.0;
                        ++when;
                    }
                    press.start = std::strtod(when, nullptr);
                    std::string name = item.substr(colon + 1);
                    const size_t second = name.find(':');
                    if (second != std::string::npos)
                    {
                        press.duration = std::strtod(name.c_str() + second + 1, nullptr);
                        name = name.substr(0, second);
                    }
                    press.bit = autoPressBit(name);
                    if (press.bit != 0u || autoPressStick(name, press.stick, press.stickValue))
                        list.push_back(press);
                }
                start = end + 1;
            }
            return list;
        }();
        return presses;
    }

    uint16_t autoPressedBits(uint64_t vsyncTick)
    {
        std::vector<AutoPress> &presses = autoPresses();
        if (presses.empty())
            return 0u;
        uint16_t bits = 0u;
        for (AutoPress &press : presses)
        {
            if (press.bit != 0u && autoPressActive(press, vsyncTick))
            {
                bits |= press.bit;
                if (!press.logged)
                {
                    press.logged = true;
                    logAutoPress(press, vsyncTick, "bit", press.bit);
                }
            }
        }
        return bits;
    }

    // Applies scripted stick pushes to the four analog bytes.
    void applyAutoSticks(uint8_t *data, uint64_t vsyncTick)
    {
        for (AutoPress &press : autoPresses())
        {
            if (press.stick >= 0 && autoPressActive(press, vsyncTick))
            {
                data[4 + press.stick] = press.stickValue;
                if (!press.logged)
                {
                    press.logged = true;
                    logAutoPress(press, vsyncTick, press.stick == 3 || press.stick == 2 ? "left stick" : "right stick",
                                 (static_cast<unsigned>(4 + press.stick) << 8) | press.stickValue);
                }
            }
        }
    }
}

// The emulated vsync count, the clock of PS2X_AUTOPRESS presses written with
// a leading v; the pad stub sets it before each read (kept out of ps2_pad.h,
// which every translated file includes).
static std::atomic<uint64_t> g_autoPressVsync{0u};

void ps2xAutoPressSetVsync(uint64_t vsyncTick)
{
    g_autoPressVsync.store(vsyncTick, std::memory_order_relaxed);
}

bool PSPadBackend::readState(int /*port*/, int /*slot*/, uint8_t *data, size_t size)
{
    if (!data || size < 32)
        return false;

    std::memset(data, 0, 32);
    data[0] = 0x01;
    data[1] = kPadAnalogMarker;
    data[2] = 0xFF;
    data[3] = 0xFF;
    data[4] = data[5] = data[6] = data[7] = kPadStickCenter;

    uint16_t btns = 0xFFFFu;
    constexpr int kGamepad = 0;
    const bool useGamepad = IsGamepadAvailable(kGamepad);
    auto clearBit = [&btns](uint16_t mask)
    { btns &= ~mask; };

    if (useGamepad)
    {
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_UP))
            clearBit(PAD_UP);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_DOWN))
            clearBit(PAD_DOWN);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_LEFT))
            clearBit(PAD_LEFT);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_FACE_RIGHT))
            clearBit(PAD_RIGHT);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_DOWN))
            clearBit(PAD_CROSS);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_RIGHT))
            clearBit(PAD_CIRCLE);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_LEFT))
            clearBit(PAD_SQUARE);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_FACE_UP))
            clearBit(PAD_TRIANGLE);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_TRIGGER_1))
            clearBit(PAD_L1);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_TRIGGER_1))
            clearBit(PAD_R1);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_TRIGGER_2))
            clearBit(PAD_L2);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_TRIGGER_2))
            clearBit(PAD_R2);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_MIDDLE_RIGHT))
            clearBit(PAD_START);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_MIDDLE_LEFT))
            clearBit(PAD_SELECT);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_LEFT_THUMB))
            clearBit(PAD_L3);
        if (IsGamepadButtonDown(kGamepad, GAMEPAD_BUTTON_RIGHT_THUMB))
            clearBit(PAD_R3);

        float lx = GetGamepadAxisMovement(kGamepad, GAMEPAD_AXIS_LEFT_X);
        float ly = GetGamepadAxisMovement(kGamepad, GAMEPAD_AXIS_LEFT_Y);
        float rx = GetGamepadAxisMovement(kGamepad, GAMEPAD_AXIS_RIGHT_X);
        float ry = GetGamepadAxisMovement(kGamepad, GAMEPAD_AXIS_RIGHT_Y);
        data[6] = static_cast<uint8_t>(128 + lx * 127);
        data[7] = static_cast<uint8_t>(128 + ly * 127);
        data[4] = static_cast<uint8_t>(128 + rx * 127);
        data[5] = static_cast<uint8_t>(128 + ry * 127);
    }
    else
    {
        // Arrow keys: d-pad (menus). WASD: left stick (walking).
        // I J K L: right stick (camera).
        if (IsKeyDown(KEY_UP))
            clearBit(PAD_UP);
        if (IsKeyDown(KEY_DOWN))
            clearBit(PAD_DOWN);
        if (IsKeyDown(KEY_LEFT))
            clearBit(PAD_LEFT);
        if (IsKeyDown(KEY_RIGHT))
            clearBit(PAD_RIGHT);
        if (IsKeyDown(KEY_W))
            data[7] = 0x00;
        else if (IsKeyDown(KEY_S))
            data[7] = 0xFF;
        if (IsKeyDown(KEY_A))
            data[6] = 0x00;
        else if (IsKeyDown(KEY_D))
            data[6] = 0xFF;
        if (IsKeyDown(KEY_I))
            data[5] = 0x00;
        else if (IsKeyDown(KEY_K))
            data[5] = 0xFF;
        if (IsKeyDown(KEY_J))
            data[4] = 0x00;
        else if (IsKeyDown(KEY_L))
            data[4] = 0xFF;
        if (IsKeyDown(KEY_X) || IsKeyDown(KEY_SPACE))
            clearBit(PAD_CROSS);
        if (IsKeyDown(KEY_C) || IsKeyDown(KEY_ESCAPE))
            clearBit(PAD_CIRCLE);
        if (IsKeyDown(KEY_Z) || IsKeyDown(KEY_KP_0))
            clearBit(PAD_SQUARE);
        if (IsKeyDown(KEY_V) || IsKeyDown(KEY_KP_1))
            clearBit(PAD_TRIANGLE);
        if (IsKeyDown(KEY_Q))
            clearBit(PAD_L1);
        if (IsKeyDown(KEY_E))
            clearBit(PAD_R1);
        if (IsKeyDown(KEY_LEFT_SHIFT))
            clearBit(PAD_L2);
        if (IsKeyDown(KEY_RIGHT_SHIFT))
            clearBit(PAD_R2);
        if (IsKeyDown(KEY_ENTER))
            clearBit(PAD_START);
        if (IsKeyDown(KEY_TAB))
            clearBit(PAD_SELECT);
    }

    const uint64_t vsyncTick = g_autoPressVsync.load(std::memory_order_relaxed);
    btns &= static_cast<uint16_t>(~autoPressedBits(vsyncTick));
    applyAutoSticks(data, vsyncTick);
    data[2] = static_cast<uint8_t>(btns & 0xFF);
    data[3] = static_cast<uint8_t>(btns >> 8);
    return true;
}
