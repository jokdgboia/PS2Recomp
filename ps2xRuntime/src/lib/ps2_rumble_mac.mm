// Controller vibration on macOS: the DualShock 2 motors the game drives
// (scePadSetActDirect, Kernel/Stubs/Pad.cpp) played on the connected
// controller with GameController + Core Haptics. The large motor (0-255) goes
// to the left handle, the small one (on/off, a lighter buzz) to the right;
// controllers without separate handles get the stronger of the two.
//
// The game thread only stores the levels (ps2xRumbleSet); the window thread
// applies them (ps2xRumbleUpdate), as GameController wants. The motors stop
// when the game has not set them for half a second (loading, a stalled
// frame), when the window is in the background, and at exit.
// controls.txt "vibration = no" turns it off.

#import <CoreHaptics/CoreHaptics.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>

bool ps2xVibrationSetting(); // ps2_pad.cpp: controls.txt "vibration"

namespace
{
    std::atomic<uint32_t> g_motors{0u};   // bit 8: small motor on, bits 0-7: large motor level
    std::atomic<int64_t> g_lastSetMs{0};  // when the game last set them

    int64_t nowMs()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    struct Motor
    {
        CHHapticEngine *engine = nil;
        id<CHHapticAdvancedPatternPlayer> player = nil;
        float level = 0.0f;
        bool playing = false;
    };

    GCController *g_controller = nil;
    Motor g_motor[2]; // 0: left handle (large motor), 1: right handle (small motor)
    bool g_split = false; // separate handles; else g_motor[0] plays both
    bool g_announced = false;

    void stopMotor(Motor &m)
    {
        if (m.player && m.playing)
            [m.player stopAtTime:CHHapticTimeImmediate error:nil];
        m.playing = false;
        m.level = 0.0f;
    }

    void dropMotor(Motor &m)
    {
        stopMotor(m);
        if (m.engine)
            [m.engine stopWithCompletionHandler:nil];
        m.player = nil;
        m.engine = nil;
    }

    bool makeMotor(Motor &m, GCController *controller, GCHapticsLocality locality)
    {
        NSError *error = nil;
        m.engine = [controller.haptics createEngineWithLocality:locality];
        if (!m.engine || ![m.engine startAndReturnError:&error])
        {
            m.engine = nil;
            return false;
        }
        m.engine.playsHapticsOnly = YES;
        CHHapticEventParameter *intensity =
            [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticIntensity value:1.0f];
        CHHapticEventParameter *sharpness =
            [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticSharpness value:0.3f];
        CHHapticEvent *event = [[CHHapticEvent alloc] initWithEventType:CHHapticEventTypeHapticContinuous
                                                             parameters:@[ intensity, sharpness ]
                                                           relativeTime:0
                                                               duration:GCHapticDurationInfinite];
        CHHapticPattern *pattern = [[CHHapticPattern alloc] initWithEvents:@[ event ] parameters:@[] error:&error];
        if (pattern)
            m.player = [m.engine createAdvancedPlayerWithPattern:pattern error:&error];
        if (!m.player)
        {
            [m.engine stopWithCompletionHandler:nil];
            m.engine = nil;
            return false;
        }
        return true;
    }

    void setMotor(Motor &m, float level)
    {
        if (!m.player)
            return;
        if (level <= 0.0f)
        {
            stopMotor(m);
            return;
        }
        NSError *error = nil;
        if (!m.playing)
        {
            if (![m.player startAtTime:CHHapticTimeImmediate error:&error])
                return;
            m.playing = true;
            m.level = -1.0f;
        }
        if (std::abs(level - m.level) > 0.01f)
        {
            CHHapticDynamicParameter *p =
                [[CHHapticDynamicParameter alloc] initWithParameterID:CHHapticDynamicParameterIDHapticIntensityControl
                                                                value:level
                                                         relativeTime:0];
            [m.player sendParameters:@[ p ] atTime:CHHapticTimeImmediate error:&error];
            m.level = level;
        }
    }

    void attach(GCController *controller)
    {
        dropMotor(g_motor[0]);
        dropMotor(g_motor[1]);
        g_controller = controller;
        g_split = false;
        if (!controller || !controller.haptics)
            return;
        NSSet<GCHapticsLocality> *where = controller.haptics.supportedLocalities;
        if ([where containsObject:GCHapticsLocalityLeftHandle] && [where containsObject:GCHapticsLocalityRightHandle] &&
            makeMotor(g_motor[0], controller, GCHapticsLocalityLeftHandle) &&
            makeMotor(g_motor[1], controller, GCHapticsLocalityRightHandle))
            g_split = true;
        else
        {
            dropMotor(g_motor[0]);
            dropMotor(g_motor[1]);
            makeMotor(g_motor[0], controller, GCHapticsLocalityDefault);
        }
        if (!g_announced)
        {
            g_announced = true;
            std::fprintf(stderr, "[rumble] %s: vibration %s\n", controller.vendorName ? controller.vendorName.UTF8String : "controller",
                         g_motor[0].player ? (g_split ? "on (left and right handles)" : "on") : "not available");
        }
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
        GCController *controller = GCController.current;
        if (!controller)
            controller = GCController.controllers.firstObject;
        if (controller != g_controller)
            attach(controller);
        if (!g_motor[0].player)
            return;
        uint32_t motors = g_motors.load(std::memory_order_relaxed);
        if (!active || nowMs() - g_lastSetMs.load(std::memory_order_relaxed) > 500)
            motors = 0u;
        const float large = static_cast<float>(motors & 0xFFu) / 255.0f;
        const float small = (motors & 0x100u) ? 0.6f : 0.0f;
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
        dropMotor(g_motor[0]);
        dropMotor(g_motor[1]);
        g_controller = nil;
    }
}
