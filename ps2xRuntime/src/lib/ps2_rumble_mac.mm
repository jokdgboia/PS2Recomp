// Controller vibration on macOS: the DualShock 2 motors the game drives
// (scePadSetActDirect, Kernel/Stubs/Pad.cpp) played on the connected
// controller with GameController + Core Haptics. The large motor (0-255) goes
// to the left handle, the small one (on/off, a lighter buzz) to the right;
// controllers without separate handles get the stronger of the two.
//
// Each motor plays one continuous haptic event of infinite duration at its
// level, with a plain pattern player, started again when the level changes.
// Not an advanced player (whose intensity can change while it plays): on
// macOS 27 with an Xbox Wireless Controller, createAdvancedPlayerWithPattern
// fails with "Couldn't communicate with a helper application"
// (NSCocoaErrorDomain 4097) while plain players work.
//
// The game thread only stores the levels (ps2xRumbleSet); the window thread
// applies them (ps2xRumbleUpdate), as GameController wants. The motors stop
// when the game has not set them for half a second (loading, a stalled
// frame), when the window is in the background, and at exit. Failures are
// logged with their error and retried a few times (a controller that has just
// connected, a haptics server reset). controls.txt "vibration = no" turns it off.

#import <CoreHaptics/CoreHaptics.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

bool ps2xVibrationSetting(); // ps2_pad.cpp: controls.txt "vibration"

namespace
{
    std::atomic<uint32_t> g_motors{0u};  // bit 8: small motor on, bits 0-7: large motor level
    std::atomic<int64_t> g_lastSetMs{0}; // when the game last set them
    std::atomic<bool> g_engineLost{false}; // Core Haptics stopped or reset an engine

    constexpr int kLevels = 16;      // motor levels played: 1-16 (0 = off)
    constexpr int kSmallLevel = 10;  // the small motor's buzz, ~0.6
    constexpr int kMaxAttempts = 5;  // per controller
    constexpr int64_t kRetryMs = 3000;

    int64_t nowMs()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    struct Motor
    {
        CHHapticEngine *engine = nil;
        id<CHHapticPatternPlayer> player = nil; // playing at `level`
        int level = 0;
    };

    GCController *g_controller = nil;
    Motor g_motor[2];      // 0: left handle (large motor), 1: right handle (small motor)
    bool g_split = false;  // separate handles; else g_motor[0] plays both
    bool g_ready = false;  // motors made for g_controller
    bool g_failed = false; // a player failed: make the motors again
    int g_attempts = 0;
    int64_t g_retryAtMs = 0;
    int g_errorsShown = 0;
    bool g_reportedPlay = false;

    void logError(const char *what, NSError *error)
    {
        if (g_errorsShown >= 8)
            return;
        ++g_errorsShown;
        std::fprintf(stderr, "[rumble] %s failed: %s %ld %s\n", what, error ? error.domain.UTF8String : "(no error)",
                     error ? static_cast<long>(error.code) : 0L, error ? error.localizedDescription.UTF8String : "");
    }

    void stopMotor(Motor &m)
    {
        if (m.player)
            [m.player stopAtTime:CHHapticTimeImmediate error:nil];
        m.player = nil;
        m.level = 0;
    }

    void dropMotor(Motor &m)
    {
        stopMotor(m);
        if (m.engine)
        {
            m.engine.stoppedHandler = ^(CHHapticEngineStoppedReason) {};
            m.engine.resetHandler = ^{};
            [m.engine stopWithCompletionHandler:nil];
        }
        m.engine = nil;
    }

    void dropMotors()
    {
        dropMotor(g_motor[0]);
        dropMotor(g_motor[1]);
        g_ready = false;
        g_split = false;
    }

    bool makeMotor(Motor &m, GCController *controller, GCHapticsLocality locality)
    {
        m.engine = [controller.haptics createEngineWithLocality:locality];
        if (!m.engine)
        {
            logError("haptic engine", nil);
            return false;
        }
        m.engine.stoppedHandler = ^(CHHapticEngineStoppedReason) { g_engineLost.store(true, std::memory_order_relaxed); };
        m.engine.resetHandler = ^{ g_engineLost.store(true, std::memory_order_relaxed); };
        NSError *error = nil;
        if (![m.engine startAndReturnError:&error])
        {
            logError("haptic engine start", error);
            m.engine = nil;
            return false;
        }
        return true;
    }

    bool makeMotors(GCController *controller)
    {
        dropMotors();
        NSSet<GCHapticsLocality> *where = controller.haptics.supportedLocalities;
        if ([where containsObject:GCHapticsLocalityLeftHandle] && [where containsObject:GCHapticsLocalityRightHandle] &&
            makeMotor(g_motor[0], controller, GCHapticsLocalityLeftHandle) &&
            makeMotor(g_motor[1], controller, GCHapticsLocalityRightHandle))
            g_split = true;
        else
        {
            dropMotors();
            makeMotor(g_motor[0], controller, GCHapticsLocalityDefault);
        }
        g_ready = g_motor[0].engine != nil;
        return g_ready;
    }

    // Plays `level` (0 = off, 1-kLevels) on the motor.
    void setMotor(Motor &m, int level)
    {
        if (!m.engine || level == m.level)
            return;
        stopMotor(m);
        if (level <= 0)
            return;
        CHHapticEventParameter *intensity =
            [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticIntensity
                                                          value:static_cast<float>(level) / kLevels];
        CHHapticEventParameter *sharpness =
            [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticSharpness value:0.3f];
        CHHapticEvent *event = [[CHHapticEvent alloc] initWithEventType:CHHapticEventTypeHapticContinuous
                                                             parameters:@[ intensity, sharpness ]
                                                           relativeTime:0
                                                               duration:GCHapticDurationInfinite];
        NSError *error = nil;
        CHHapticPattern *pattern = [[CHHapticPattern alloc] initWithEvents:@[ event ] parameters:@[] error:&error];
        id<CHHapticPatternPlayer> player = pattern ? [m.engine createPlayerWithPattern:pattern error:&error] : nil;
        if (!player || ![player startAtTime:CHHapticTimeImmediate error:&error])
        {
            logError("haptic player", error);
            g_failed = true;
            return;
        }
        m.player = player;
        m.level = level;
        g_attempts = 0; // only failures in a row count
        if (!g_reportedPlay)
        {
            g_reportedPlay = true;
            std::fprintf(stderr, "[rumble] vibrating (first time this session)\n");
        }
    }

    // PS2X_RUMBLE_TEST=1: once the motors are made, 0.6 s of the large motor at
    // full strength, 0.4 s off, 0.6 s of the small motor (in the background too).
    bool testMotors(int64_t now, uint32_t &motors)
    {
        static const bool s_test = std::getenv("PS2X_RUMBLE_TEST") != nullptr;
        static int64_t s_start = 0;
        if (!s_test)
            return false;
        if (s_start == 0)
            s_start = now;
        const int64_t t = now - s_start;
        if (t >= 1600)
            return false;
        motors = (t < 600) ? 0xFFu : (t < 1000) ? 0u : 0x100u;
        return true;
    }
}

void ps2xRumbleSet(bool smallMotor, uint8_t largeMotor)
{
    g_motors.store((smallMotor ? 0x100u : 0u) | largeMotor, std::memory_order_relaxed);
    g_lastSetMs.store(nowMs(), std::memory_order_relaxed);
}

// Window thread, once per window frame. `active`: the game window is in front.
void ps2xRumbleUpdate(bool active)
{
    static const bool s_on = ps2xVibrationSetting();
    if (!s_on)
        return;
    @autoreleasepool
    {
        const int64_t now = nowMs();
        uint32_t motors = g_motors.load(std::memory_order_relaxed);
        if (now - g_lastSetMs.load(std::memory_order_relaxed) > 500)
            motors = 0u;
        // The session log tells whether the game asked at all, and how it went.
        static bool s_askReported = false;
        if (motors != 0u && !s_askReported)
        {
            s_askReported = true;
            std::fprintf(stderr, "[rumble] the game asks for vibration (first time this session)%s\n",
                         !g_ready ? "; no controller vibration ready"
                         : !active ? "; the window is in the background, so not played" : "");
        }
        if (!active)
            motors = 0u;
        GCController *controller = GCController.current;
        if (!controller)
            controller = GCController.controllers.firstObject;
        if (controller != g_controller)
        {
            dropMotors();
            g_controller = controller;
            g_attempts = 0;
            g_retryAtMs = now;
        }
        if (g_engineLost.exchange(false, std::memory_order_relaxed) || g_failed)
        {
            dropMotors();
            g_failed = false;
            g_retryAtMs = now + 500;
        }
        if (!g_ready)
        {
            if (!controller || g_attempts >= kMaxAttempts || now < g_retryAtMs || !controller.haptics)
                return;
            ++g_attempts;
            const char *name = controller.vendorName ? controller.vendorName.UTF8String : "controller";
            if (!makeMotors(controller))
            {
                g_retryAtMs = now + kRetryMs;
                if (g_attempts == kMaxAttempts)
                    std::fprintf(stderr, "[rumble] %s: vibration not available\n", name);
                return;
            }
            static bool s_announced = false;
            if (!s_announced)
            {
                s_announced = true;
                std::fprintf(stderr, "[rumble] %s: vibration on%s\n", name, g_split ? " (left and right handles)" : "");
            }
        }
        testMotors(now, motors);
        const uint32_t largeRaw = motors & 0xFFu;
        const int large = largeRaw ? std::max(1, static_cast<int>((largeRaw * kLevels + 127u) / 255u)) : 0;
        const int small = (motors & 0x100u) ? kSmallLevel : 0;
        if (g_split)
        {
            setMotor(g_motor[0], large);
            setMotor(g_motor[1], small);
        }
        else
            setMotor(g_motor[0], std::max(large, small));
    }
}

void ps2xRumbleShutdown()
{
    @autoreleasepool
    {
        dropMotors();
        g_controller = nil;
    }
}
