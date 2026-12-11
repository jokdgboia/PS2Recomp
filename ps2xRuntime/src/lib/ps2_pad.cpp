#include "runtime/ps2_pad.h"
#include "ps2_host_backend.h"
#include <algorithm>
#include <atomic>
#include <cctype>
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

// Keyboard controls. Defaults below; a text file named by PS2X_KEYMAP (the
// launchers pass controls.txt) can rebind any of them, one per line:
//     cross = X, SPACE        # the keys, comma separated, "none" for none
//     fullscreen_at_start = yes
// Key names: A-Z, 0-9, F1-F12, UP DOWN LEFT RIGHT, SPACE, RETURN/ENTER, ESC,
// TAB, BACKSPACE, DELETE, SHIFT/RSHIFT, CTRL/RCTRL, OPTION/ROPTION, CMD/RCMD,
// KP0-KP9, and , . / ; ' [ ] \ - = ` (as COMMA PERIOD SLASH SEMICOLON
// APOSTROPHE LBRACKET RBRACKET BACKSLASH MINUS EQUAL GRAVE).
namespace
{
    enum Action
    {
        ActUp, ActDown, ActLeft, ActRight,
        ActCross, ActCircle, ActSquare, ActTriangle,
        ActL1, ActR1, ActL2, ActR2, ActL3, ActR3,
        ActStart, ActSelect,
        ActMoveUp, ActMoveDown, ActMoveLeft, ActMoveRight,
        ActLookUp, ActLookDown, ActLookLeft, ActLookRight,
        ActSaveState, ActLoadState, ActPicture, ActFullscreen, ActSwitchResolution,
        ActSwitchTextureFilter, ActSwitchTexturePack, ActSaveSlot,
        ActCount
    };

    struct ActionInfo
    {
        const char *name;
        std::vector<int> defaults;
    };

    const std::vector<ActionInfo> &actionInfo()
    {
        static const std::vector<ActionInfo> s_info = {
            {"up", {KEY_UP}}, {"down", {KEY_DOWN}}, {"left", {KEY_LEFT}}, {"right", {KEY_RIGHT}},
            {"cross", {KEY_X, KEY_SPACE}}, {"circle", {KEY_C, KEY_ESCAPE}},
            {"square", {KEY_Z, KEY_KP_0}}, {"triangle", {KEY_V, KEY_KP_1}},
            {"l1", {KEY_Q}}, {"r1", {KEY_E}}, {"l2", {KEY_LEFT_SHIFT}}, {"r2", {KEY_RIGHT_SHIFT}},
            {"l3", {}}, {"r3", {}},
            {"start", {KEY_ENTER}}, {"select", {KEY_TAB}},
            {"move_up", {KEY_W}}, {"move_down", {KEY_S}}, {"move_left", {KEY_A}}, {"move_right", {KEY_D}},
            {"look_up", {KEY_I}}, {"look_down", {KEY_K}}, {"look_left", {KEY_J}}, {"look_right", {KEY_L}},
            {"save_state", {KEY_F5}}, {"load_state", {KEY_F9}}, {"picture", {KEY_G}}, {"fullscreen", {KEY_F11}},
            {"switch_resolution", {KEY_H}},
            {"switch_texture_filter", {KEY_T}}, {"switch_texture_pack", {KEY_Y}},
            {"save_slot", {KEY_F6}},
        };
        return s_info;
    }

    int keyFromName(std::string raw)
    {
        // Forgiving spelling: case, underscores, dashes and spaces do not
        // matter ("KP_ENTER", "left shift"), LEFT/RIGHT may be spelt out.
        std::string name;
        for (const char c : raw)
            if (c != '_' && c != '-' && c != ' ')
                name += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        static const std::vector<std::pair<const char *, const char *>> s_spelling = {
            {"LEFTSHIFT", "SHIFT"}, {"RIGHTSHIFT", "RSHIFT"}, {"LEFTCTRL", "CTRL"}, {"RIGHTCTRL", "RCTRL"},
            {"LEFTCONTROL", "CTRL"}, {"RIGHTCONTROL", "RCTRL"}, {"CONTROL", "CTRL"},
            {"LEFTALT", "OPTION"}, {"RIGHTALT", "ROPTION"}, {"LEFTOPTION", "OPTION"}, {"RIGHTOPTION", "ROPTION"},
            {"LEFTCMD", "CMD"}, {"RIGHTCMD", "RCMD"}, {"LEFTCOMMAND", "CMD"}, {"RIGHTCOMMAND", "RCMD"},
            {"LEFTBRACKET", "LBRACKET"}, {"RIGHTBRACKET", "RBRACKET"}, {"ARROWUP", "UP"}, {"ARROWDOWN", "DOWN"},
            {"ARROWLEFT", "LEFT"}, {"ARROWRIGHT", "RIGHT"}, {"KEYPADENTER", "KPENTER"},
        };
        for (const auto &[from, to] : s_spelling)
            if (name == from)
                name = to;
        if (name.size() == 9 && name.compare(0, 6, "KEYPAD") == 0)
            name = "KP" + name.substr(6);
        if (name.size() == 1 && name[0] >= 'A' && name[0] <= 'Z')
            return KEY_A + (name[0] - 'A');
        if (name.size() == 1 && name[0] >= '0' && name[0] <= '9')
            return KEY_ZERO + (name[0] - '0');
        if (name.size() >= 2 && name[0] == 'F' && std::isdigit(static_cast<unsigned char>(name[1])))
        {
            const int n = std::atoi(name.c_str() + 1);
            if (n >= 1 && n <= 12)
                return KEY_F1 + (n - 1);
        }
        if (name.size() == 3 && name[0] == 'K' && name[1] == 'P' && std::isdigit(static_cast<unsigned char>(name[2])))
            return KEY_KP_0 + (name[2] - '0');
        static const std::vector<std::pair<const char *, int>> s_named = {
            {"UP", KEY_UP}, {"DOWN", KEY_DOWN}, {"LEFT", KEY_LEFT}, {"RIGHT", KEY_RIGHT},
            {"SPACE", KEY_SPACE}, {"RETURN", KEY_ENTER}, {"ENTER", KEY_ENTER}, {"ESC", KEY_ESCAPE}, {"ESCAPE", KEY_ESCAPE},
            {"TAB", KEY_TAB}, {"BACKSPACE", KEY_BACKSPACE}, {"DELETE", KEY_DELETE},
            {"SHIFT", KEY_LEFT_SHIFT}, {"LSHIFT", KEY_LEFT_SHIFT}, {"RSHIFT", KEY_RIGHT_SHIFT},
            {"CTRL", KEY_LEFT_CONTROL}, {"LCTRL", KEY_LEFT_CONTROL}, {"RCTRL", KEY_RIGHT_CONTROL},
            {"OPTION", KEY_LEFT_ALT}, {"ALT", KEY_LEFT_ALT}, {"ROPTION", KEY_RIGHT_ALT}, {"RALT", KEY_RIGHT_ALT},
            {"CMD", KEY_LEFT_SUPER}, {"COMMAND", KEY_LEFT_SUPER}, {"RCMD", KEY_RIGHT_SUPER},
            {"KPENTER", KEY_KP_ENTER}, {"KPPLUS", KEY_KP_ADD}, {"KPMINUS", KEY_KP_SUBTRACT},
            {"KPSTAR", KEY_KP_MULTIPLY}, {"KPSLASH", KEY_KP_DIVIDE}, {"KPPERIOD", KEY_KP_DECIMAL},
            {"COMMA", KEY_COMMA}, {"PERIOD", KEY_PERIOD}, {"SLASH", KEY_SLASH}, {"SEMICOLON", KEY_SEMICOLON},
            {"APOSTROPHE", KEY_APOSTROPHE}, {"LBRACKET", KEY_LEFT_BRACKET}, {"RBRACKET", KEY_RIGHT_BRACKET},
            {"BACKSLASH", KEY_BACKSLASH}, {"MINUS", KEY_MINUS}, {"EQUAL", KEY_EQUAL}, {"GRAVE", KEY_GRAVE},
            {"PAGEUP", KEY_PAGE_UP}, {"PAGEDOWN", KEY_PAGE_DOWN}, {"HOME", KEY_HOME}, {"END", KEY_END},
        };
        for (const auto &[text, key] : s_named)
            if (name == text)
                return key;
        return -1;
    }

    struct KeyMap
    {
        std::vector<std::vector<int>> keys; // per Action
        bool fullscreenAtStart = false;
        int resolution = 4; // GPU redraw scale; 1 = the PS2's own picture
        bool smoothTextures = true; // texture_filter = smooth (or ps2)
        bool texturePack = true;    // texture_pack = yes: use recomp/textures/replace if it has pictures
        bool dumpTextures = false;  // dump_textures = yes: save the game's textures to recomp/textures/dump
        bool hideMouse = true;      // hide_mouse = yes: no mouse pointer over the game picture
        bool vibration = true;      // vibration = yes: the game's controller vibration (ps2_rumble_mac.mm)
    };

    std::string trimmed(const std::string &text)
    {
        const size_t a = text.find_first_not_of(" \t\r\n");
        if (a == std::string::npos)
            return std::string();
        const size_t b = text.find_last_not_of(" \t\r\n");
        return text.substr(a, b - a + 1);
    }

    const KeyMap &keyMap()
    {
        static const KeyMap s_map = []()
        {
            KeyMap map;
            for (const ActionInfo &info : actionInfo())
                map.keys.push_back(info.defaults);
            const char *path = std::getenv("PS2X_KEYMAP");
            if (!path)
                return map;
            std::FILE *file = std::fopen(path, "r");
            if (!file)
            {
                std::fprintf(stderr, "[keys] %s not found, using the default controls\n", path);
                return map;
            }
            char buffer[512];
            int lineNumber = 0;
            while (std::fgets(buffer, sizeof(buffer), file))
            {
                ++lineNumber;
                std::string line(buffer);
                if (const size_t hash = line.find('#'); hash != std::string::npos)
                    line.resize(hash);
                const size_t equals = line.find('=');
                if (equals == std::string::npos)
                {
                    if (!trimmed(line).empty())
                        std::fprintf(stderr, "[keys] line %d: no '=' (ignored)\n", lineNumber);
                    continue;
                }
                std::string action = trimmed(line.substr(0, equals));
                for (char &c : action)
                    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                const std::string value = trimmed(line.substr(equals + 1));
                if (action == "fullscreen_at_start")
                {
                    map.fullscreenAtStart = !value.empty() && (value[0] == 'y' || value[0] == 'Y' || value[0] == '1');
                    continue;
                }
                const auto yes = [&]() { return !value.empty() && (value[0] == 'y' || value[0] == 'Y' || value[0] == '1'); };
                if (action == "texture_filter")
                {
                    std::string v = value;
                    for (char &c : v)
                        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    if (v == "smooth" || v == "ps2")
                        map.smoothTextures = v == "smooth";
                    else
                        std::fprintf(stderr, "[keys] line %d: texture_filter is smooth or ps2 (ignored)\n", lineNumber);
                    continue;
                }
                if (action == "texture_pack")
                {
                    map.texturePack = yes();
                    continue;
                }
                if (action == "dump_textures")
                {
                    map.dumpTextures = yes();
                    continue;
                }
                if (action == "hide_mouse")
                {
                    map.hideMouse = yes();
                    continue;
                }
                if (action == "vibration")
                {
                    map.vibration = yes();
                    continue;
                }
                if (action == "resolution")
                {
                    const int scale = std::atoi(value.c_str());
                    if (scale >= 1 && scale <= 6)
                        map.resolution = scale;
                    else
                        std::fprintf(stderr, "[keys] line %d: resolution must be 1 to 6 (ignored)\n", lineNumber);
                    continue;
                }
                int index = -1;
                for (size_t i = 0; i < actionInfo().size(); ++i)
                    if (action == actionInfo()[i].name)
                        index = static_cast<int>(i);
                if (index < 0)
                {
                    std::fprintf(stderr, "[keys] line %d: unknown control '%s' (ignored)\n", lineNumber, action.c_str());
                    continue;
                }
                std::vector<int> keys;
                bool ok = true;
                size_t start = 0;
                while (start <= value.size())
                {
                    size_t comma = value.find(',', start);
                    if (comma == std::string::npos)
                        comma = value.size();
                    const std::string name = trimmed(value.substr(start, comma - start));
                    start = comma + 1;
                    if (name.empty())
                        continue;
                    std::string lower = name;
                    for (char &c : lower)
                        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                    if (lower == "none")
                        continue;
                    const int key = keyFromName(name);
                    if (key < 0)
                    {
                        std::fprintf(stderr, "[keys] line %d: unknown key '%s', '%s' keeps its default\n", lineNumber,
                                     name.c_str(), action.c_str());
                        ok = false;
                        break;
                    }
                    keys.push_back(key);
                }
                if (ok)
                    map.keys[static_cast<size_t>(index)] = keys;
            }
            std::fclose(file);
            std::fprintf(stderr, "[keys] controls read from %s\n", path);
            return map;
        }();
        return s_map;
    }

    bool actionDown(Action action)
    {
        for (const int key : keyMap().keys[static_cast<size_t>(action)])
            if (IsKeyDown(key))
                return true;
        return false;
    }

    bool actionPressed(Action action)
    {
        for (const int key : keyMap().keys[static_cast<size_t>(action)])
            if (IsKeyPressed(key))
                return true;
        return false;
    }
}

// Window hotkeys for the runtime (ps2_runtime.cpp): "save_state", "load_state",
// "save_slot", "picture", "fullscreen".
bool ps2xHotkeyPressed(const char *name)
{
    const std::vector<ActionInfo> &info = actionInfo();
    for (size_t i = 0; i < info.size(); ++i)
        if (std::strcmp(info[i].name, name) == 0)
            return actionPressed(static_cast<Action>(i));
    return false;
}

bool ps2xFullscreenAtStart()
{
    return keyMap().fullscreenAtStart;
}

// controls.txt "resolution = N": draw the picture N times as sharp (1 = off).
int ps2xResolutionSetting()
{
    return keyMap().resolution;
}

// controls.txt "texture_filter", "texture_pack", "dump_textures" (gs_hires,
// gs_texture_pack).
bool ps2xSmoothTexturesSetting()
{
    return keyMap().smoothTextures;
}

bool ps2xTexturePackSetting()
{
    return keyMap().texturePack;
}

bool ps2xDumpTexturesSetting()
{
    return keyMap().dumpTextures;
}

// controls.txt "hide_mouse": the pointer hides while over the game picture.
bool ps2xHideMouseSetting()
{
    return keyMap().hideMouse;
}

// controls.txt "vibration": the game's controller vibration.
bool ps2xVibrationSetting()
{
    return keyMap().vibration;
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
    auto clearBit = [&btns](uint16_t mask)
    { btns &= ~mask; };

    // Keyboard, as bound in controls.txt (defaults: arrows = d-pad, WASD =
    // left stick, IJKL = right stick; see keyMap above). Always read, so a
    // connected controller never locks the keyboard out.
    const std::pair<Action, uint16_t> keyButtons[] = {
        {ActUp, PAD_UP}, {ActDown, PAD_DOWN}, {ActLeft, PAD_LEFT}, {ActRight, PAD_RIGHT},
        {ActCross, PAD_CROSS}, {ActCircle, PAD_CIRCLE}, {ActSquare, PAD_SQUARE}, {ActTriangle, PAD_TRIANGLE},
        {ActL1, PAD_L1}, {ActR1, PAD_R1}, {ActL2, PAD_L2}, {ActR2, PAD_R2}, {ActL3, PAD_L3}, {ActR3, PAD_R3},
        {ActStart, PAD_START}, {ActSelect, PAD_SELECT},
    };
    for (const auto &[action, bit] : keyButtons)
        if (actionDown(action))
            clearBit(bit);
    if (actionDown(ActMoveUp))
        data[7] = 0x00;
    else if (actionDown(ActMoveDown))
        data[7] = 0xFF;
    if (actionDown(ActMoveLeft))
        data[6] = 0x00;
    else if (actionDown(ActMoveRight))
        data[6] = 0xFF;
    if (actionDown(ActLookUp))
        data[5] = 0x00;
    else if (actionDown(ActLookDown))
        data[5] = 0xFF;
    if (actionDown(ActLookLeft))
        data[4] = 0x00;
    else if (actionDown(ActLookRight))
        data[4] = 0xFF;

    // A controller (Xbox layout names: face buttons A B X Y = cross circle
    // square triangle, LB/RB = L1/R1, LT/RT = L2/R2, Menu/View = Start/Select,
    // stick clicks = L3/R3). Its buttons add to the keyboard's; a stick counts
    // once pushed past a small dead zone.
    constexpr int kGamepad = 0;
    if (IsGamepadAvailable(kGamepad))
    {
        const std::pair<int, uint16_t> padButtons[] = {
            {GAMEPAD_BUTTON_LEFT_FACE_UP, PAD_UP}, {GAMEPAD_BUTTON_LEFT_FACE_DOWN, PAD_DOWN},
            {GAMEPAD_BUTTON_LEFT_FACE_LEFT, PAD_LEFT}, {GAMEPAD_BUTTON_LEFT_FACE_RIGHT, PAD_RIGHT},
            {GAMEPAD_BUTTON_RIGHT_FACE_DOWN, PAD_CROSS}, {GAMEPAD_BUTTON_RIGHT_FACE_RIGHT, PAD_CIRCLE},
            {GAMEPAD_BUTTON_RIGHT_FACE_LEFT, PAD_SQUARE}, {GAMEPAD_BUTTON_RIGHT_FACE_UP, PAD_TRIANGLE},
            {GAMEPAD_BUTTON_LEFT_TRIGGER_1, PAD_L1}, {GAMEPAD_BUTTON_RIGHT_TRIGGER_1, PAD_R1},
            {GAMEPAD_BUTTON_LEFT_TRIGGER_2, PAD_L2}, {GAMEPAD_BUTTON_RIGHT_TRIGGER_2, PAD_R2},
            {GAMEPAD_BUTTON_MIDDLE_RIGHT, PAD_START}, {GAMEPAD_BUTTON_MIDDLE_LEFT, PAD_SELECT},
            {GAMEPAD_BUTTON_LEFT_THUMB, PAD_L3}, {GAMEPAD_BUTTON_RIGHT_THUMB, PAD_R3},
        };
        for (const auto &[button, bit] : padButtons)
            if (IsGamepadButtonDown(kGamepad, button))
                clearBit(bit);
        constexpr float kDeadZone = 0.15f;
        const std::pair<int, int> axes[] = {
            {GAMEPAD_AXIS_LEFT_X, 6}, {GAMEPAD_AXIS_LEFT_Y, 7}, {GAMEPAD_AXIS_RIGHT_X, 4}, {GAMEPAD_AXIS_RIGHT_Y, 5},
        };
        for (const auto &[axis, byte] : axes)
        {
            const float value = GetGamepadAxisMovement(kGamepad, axis);
            if (value > kDeadZone || value < -kDeadZone)
                data[byte] = static_cast<uint8_t>(std::clamp(128.0f + value * 127.0f, 0.0f, 255.0f));
        }
    }

    const uint64_t vsyncTick = g_autoPressVsync.load(std::memory_order_relaxed);
    btns &= static_cast<uint16_t>(~autoPressedBits(vsyncTick));
    applyAutoSticks(data, vsyncTick);
    data[2] = static_cast<uint8_t>(btns & 0xFF);
    data[3] = static_cast<uint8_t>(btns >> 8);
    return true;
}
