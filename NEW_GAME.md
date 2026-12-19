# Starting a new game

A checklist for recompiling another PS2 game with this fork. It condenses what the
first full game (Manhunt, branch `manhunt-recomp`) taught. The details, numbers and
dead ends are in that project's notes:

* [RECOMP_LEARNINGS.md](https://github.com/jokdgboia/manhunt-recomp/blob/main/RECOMP_LEARNINGS.md):
  engine bugs already fixed (section 3), **symptom → likely cause** (section 4), every
  test switch (section 5), performance (sections 6, 9-11)
* [manhunt-recomp/tools](https://github.com/jokdgboia/manhunt-recomp/tree/main/tools):
  the scripts named below. Copy the ones you need into the new game's repo and change
  the game's names in them.

## 0. Ground rules

* **Your own disc only.** Work from an image of a disc you own.
* **No game content in git, ever:** disc images, extracted files, the generated C++
  (`ps2xRuntime/src/runner/*` except the override file, `ps2_recompiled_*.h`), VU1
  translations (`src/lib/vu/aot/`), textures, save files, screenshots, movies.
  `.gitignore` already covers the generated paths.
* **Game-specific code goes in one override file** on the game's branch (step 6),
  never on `main`.
* **Install nothing without asking**, and only official builds (Homebrew, vendor sites).
* **macOS:** test runs must not wake the display. Keep the Mac awake with
  `caffeinate -i` only (`-d` and `-u` wake a TV on HDMI).

## 1. Folders and repos

```
<game>.nosync/            .nosync keeps iCloud away from build output
  <Game>.iso              your disc image (never committed)
  PS2Recomp/              this fork, on branch <game>-recomp
  tools/                  copied from manhunt-recomp, adapted
  extracted/ps2/          the boot program (ELF)
  recomp/game/            the disc's files: the runner's working directory
  recomp/ghidra/          function map and translator config
```

```sh
mkdir ~/Desktop/<game>.nosync && cd ~/Desktop/<game>.nosync
git init                     # the game's own repo: tools, notes, config
git clone https://github.com/jokdgboia/PS2Recomp.git PS2Recomp
git -C PS2Recomp remote add upstream https://github.com/ran-j/PS2Recomp.git
git -C PS2Recomp checkout -b <game>-recomp main
```

Check `git config user.name` / `user.email` in both repos before the first commit.

## 2. Get the program off the disc

```sh
python3 tools/iso9660.py <Game>.iso cat /SYSTEM.CNF          # names the boot ELF
python3 tools/iso9660.py <Game>.iso extract /SLUS_xxx.xx extracted/ps2
python3 tools/iso9660.py <Game>.iso extract-all recomp/game
```

The runner reads game files relative to `recomp/game`, and gets the image as its
second argument for games that read raw sectors.

## 3. Function map

Build the analyzer and the translator first:

```sh
cmake -S PS2Recomp -B PS2Recomp/out/build -DCMAKE_BUILD_TYPE=Release   # M4: -DPS2X_TARGET_CPU=apple-m4
cmake --build PS2Recomp/out/build --target ps2_recomp ps2_analyzer -j8
```

1. **Analyzer** (fast, names Sony library functions):
   `PS2Recomp/out/build/ps2xAnalyzer/ps2_analyzer extracted/ps2/SLUS_xxx.xx recomp/config.toml`
2. **Ghidra** (better function boundaries): Ghidra and a JDK from the official sites,
   plus a PS2 (Emotion Engine) processor extension. Import the ELF, let auto-analysis
   finish, run `PS2Recomp/ps2xRecomp/tools/ghidra/ExportPS2Functions.java` from the
   Script Manager; it asks where to write a TOML config and a functions CSV
   (`recomp/ghidra/`).
3. **Merge** them: `tools/merge_stubs.py` keeps Ghidra's boundaries (capping functions
   that run past the next one, adding code Ghidra left undecoded) and the analyzer's
   library names. Change the file names at its top.

Keep `patch_cop0 = true`, `patch_cache = true` and `single_file_output = false` in the
config's `[general]` section.

## 4. Translate and build

```sh
PS2Recomp/out/build/ps2xRecomp/ps2_recomp recomp/ghidra/<game>_merged.toml > recomp/recomp.log
sh tools/sync_runner.sh
cmake --build PS2Recomp/out/build --target ps2EntryRunner -j8
```

* `sync_runner.sh` copies only changed files (by content), so one changed function
  doesn't rebuild ~2,400 unity batches. It never deletes, so your override file stays.
* The first build takes 10-15 minutes. Editing a header included by the generated code
  (`ps2_runtime.h`, `ps2_runtime_macros.h`, `runtime/ps2_vu1.h`) rebuilds everything:
  batch such edits, and keep new state in `.cpp` files.
* `tools/build.py` in manhunt-recomp does all of this on macOS, Windows and Linux; adapt
  it once the steps work by hand.

## 5. First boot

```sh
python3 tools/run_boot.py 60 recomp/boot1.log     # change ELF and ISO names at its top
```

`run_boot.py` runs the game for N seconds under a pseudo-terminal, so no log line is
lost. Work in this order, one layer at a time:

1. **Boot to the first picture.** Hangs here are usually an IOP call that never
   returns (`PS2X_RPC_TRACE=1`, `PS2X_FIO_TRACE_FROM=0`), or a module the game expects.
2. **Logos and menus:** display registers, controller, memory card (`[MC]` lines).
3. **Movies:** `PS2X_SKIP_MOVIES=1` gets past them while something else is broken.
4. **In-game 3D:** garbage geometry → MMI instructions; black 3D with a working HUD →
   a NaN from one FPU instruction. Peek memory with `PS2X_PEEKV`.
5. **Sound**, then **saves and loads**, then **speed** (step 7).

For every symptom, check section 4 of the learnings first: most first-boot problems
already have an entry there. Known engine gap: the VU0 macro ops `VDIV`, `VSQRT` and
`VRSQRT` are still wrong (Manhunt doesn't use them).

## 6. The game's override file

One file, `PS2Recomp/ps2xRuntime/src/runner/<game>_overrides.cpp`, committed on the
game's branch. Runner sources are globbed, so it links without CMake changes.

```cpp
#include "game_overrides.h"
#include "ps2_runtime.h"

#include <cstdio>

namespace
{
    constexpr uint32_t kSomeFunction = 0x00123456u; // a guest function's address
    PS2Runtime::RecompiledFunction g_originalSomeFunction = nullptr;

    // Same signature as every translated function.
    void someFunction(uint8_t *rdram, R5900Context *ctx, PS2Runtime *runtime)
    {
        std::fprintf(stderr, "[mygame] someFunction(a0=0x%x)\n", getRegU32(ctx, 4));
        g_originalSomeFunction(rdram, ctx, runtime); // then run the game's own code
    }

    void applyMyGame(PS2Runtime &runtime)
    {
        g_originalSomeFunction = runtime.lookupFunction(kSomeFunction);
        if (g_originalSomeFunction)
            runtime.registerFunction(kSomeFunction, &someFunction);
    }
}

// Name, boot ELF, entry point and CRC32 of the ELF (0 = don't check).
PS2_REGISTER_GAME_OVERRIDE("My Game (NTSC-U)", "SLUS_xxx.xx", 0u, 0u, &applyMyGame)
```

Rules learned the hard way:

* **A replacement that doesn't call the original must return like `jr ra`:** set the
  result in `ctx->r[2]` and `ctx->pc = getRegU32(ctx, 31)`. Otherwise the dispatcher
  can call it again and again, and the game freezes.
* **Tail calls (`j func`) become direct C++ calls,** so a hook on `func` doesn't see
  them. Hook the caller, or patch the call site.
* Functions other files use must be at global scope, not in the anonymous namespace.
* Give every change an environment switch to turn it off (`PS2X_<GAME>_<THING>=0`) and
  a one-line `[<game>]` log message, so A/B runs and bug reports are easy.

## 7. Speed

* **Translate the VU1 programs** (about 2x on 3D-heavy scenes): run once with
  `PS2X_VU1CAPTURE=$PWD/recomp/vu1capture`, playing the parts you care about, then
  `python3 tools/vu1_aot.py recomp/vu1capture PS2Recomp/ps2xRuntime/src/lib/vu/aot` and
  rebuild. Untranslated code falls back to the interpreter, so it is always correct.
  `PS2X_VU1AOT_CHECK=16` compares translated blocks with the interpreter;
  `tools/vu1_recipe.py` lets every build rebuild them from the player's own disc.
* **Measure per game frame, not by eye:** `PS2X_FRAMELOG` (the 3D unit's time on the
  host and on a PS2), `[perf]` lines every 2 s, `PS2X_GSLOAD=1` (drawing cost).
  `tools/perf.py` plays fixed stretches the same way every time to compare builds.
* **Optional:** profile-guided builds: configure with `-DPS2X_PGO=generate`, play,
  merge the counts, then `-DPS2X_PGO=use -DPS2X_PGO_PROFILE=<file>.profdata`.

## 8. Test harness

Scripted runs make bugs reproducible and catch regressions:

* `PS2X_AUTOPRESS="v880:X,v1200:ST,v1500:LU:60"`: button presses at game frames
  (vsyncs), so runs match whatever the host speed. Buttons `X O S T` (cross, circle,
  square, triangle), `ST SE`, d-pad `U D L R`, `L1 R1 L2 R2`; sticks `LU LD LL LR`,
  `RU RD RL RR`; the optional third field is how long, in vsyncs.
* `PS2X_SHOTS=1 PS2X_SHOT_VSYNC="2500,3300"`: screenshots at exact frames;
  `PS2X_SHOT_WINDOW=1` also saves the scaled window picture.
* `PS2X_MC_ROOT=<copy of a card>`: every test on a copy of a memory-card snapshot
  (`tools/card.sh save NAME`), never on the player's card.
* Save states: F5/F9 in play; `PS2X_SAVESTATE_DIR`, `_SLOT`, `_AT="load:25"` in tests.
* `tools/regress.py`: routes = card + presses + shot frames, compared with approved
  pictures after every engine change.

Debugging switches used most: `PS2X_WRITEWATCH=addr,secs` (who writes a word),
`PS2X_WATCHV` (words every frame), `PS2X_RAMDUMP`, `PS2X_CALLPROFILE` (which functions
run), `PS2X_THREADS_AT`, `PS2X_PAD_TRACE`, `PS2X_FRAMEDUMP`, `PS2X_VU1STATS`.

## 9. Features already in the engine

Turn these on once the game runs correctly:

* **Sharper picture:** the GPU redraw (`PS2X_HIRES=4`). Compare against the PS2-sized
  picture (`PS2X_GPU_ONLY=0`) when something looks wrong in one only.
* **Texture packs:** `PS2X_TEXTURE_DUMP=1` collects textures while playing;
  `PS2X_TEXTURE_PACK` / `PS2X_TEXTURE_DIR` load replacements. Reading every texture
  straight from the game files (`tools/textures.py extract`) works for RenderWare games
  only.
* **Save-state slots, controller vibration, keyboard controls file** (`PS2X_KEYMAP`),
  fullscreen, and a Mac app (`tools/make_app.sh`, `tools/launch.sh`).
* **Widescreen** depends on the game: a game option or a camera patch in the override
  file. The engine's redraw already keeps 4:3 screens and the HUD in shape.

## 10. Git workflow

* **General fixes** (would help any game): commit on `main`, then merge `main` into the
  game branch. Keep a second checkout of `main` for this:
  `git -C PS2Recomp worktree add .worktrees/main main` (add `.worktrees/` to
  `.git/info/exclude`). If a fix was made and tested on the game branch first,
  `git cherry-pick -x` it onto `main`, then merge `main` back.
* **Game-only changes:** commit on `<game>-recomp`.
* **Upstream:** to take newer PS2Recomp work, merge `upstream/main` into `main`, then
  retest every game branch before merging `main` into it.
* **The game's repo** holds tools, notes, configs and the function map (useful to keep:
  regenerating it needs Ghidra). Its README tells players to clone this fork at the
  game's branch.
* Commit after each verified step; the history becomes the record of how the game was
  brought up.
