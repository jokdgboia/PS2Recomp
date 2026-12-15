#pragma once

#include "runtime/gs/gs_hires.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

// Texture dumps and replacement packs for the GPU redraw (runtime/gs/gs_hires.h).
//
// Folder: PS2X_TEXTURE_DIR, else ../textures from the game folder.
//   dump/<hash>.png      each texture the game draws with, once per content
//                        (controls.txt "dump_textures = yes", PS2X_TEXTURE_DUMP=1),
//                        plus dump/index.csv (hash, size, highest alpha)
//   replace/<hash>*.png  drawn instead of the texture with that hash: any size
//                        (usually 2-8x), anything after the 16 hex digits of the
//                        name is ignored (controls.txt "texture_pack"; Y switches)
// The hash is a fixed function of the decoded pixels (gs_hires::contentHash),
// the same in every run. PNG alpha is the usual 0-255, 255 = opaque (the GS's
// 0x80); dump/index.csv lists textures that use alpha above that.
namespace gs_texture_pack
{
    std::string folder();

    // GS worker: the game drew with this decoded texture in display frame
    // `frame` (gs_hires::Recorder::displayCount). It is written out in the
    // background once it has been used in three frames, so movie frames and
    // other one-frame pictures are left out.
    bool dumping();
    void noteUse(const std::shared_ptr<const gs_hires::Texture> &texture, uint64_t frame);

    // Any thread (the IOP's disc reads): the game began reading this disc file
    // ("LEVELS/MALL/MODELS.TXD"). For a texture file listed in files/index.csv
    // (tools/textures.py extract), the pictures of its textures are decoded in
    // the background before they are drawn, so a level shows them from its
    // first frames instead of popping in (at most 1 GB waits decoded).
    void noteDiscFile(std::string_view path);

    // Any thread: the game draws a texture of its files in another form than
    // the file holds (a game override converted it, e.g. to 16-bit colour):
    // the texture drawn (drawnHash) takes the pictures of the file's (fileHash).
    void addAlias(uint64_t drawnHash, uint64_t fileHash);

    // Window thread: does the pack (shown) have a picture for this texture?
    // Nothing is loaded.
    bool hasPicture(uint64_t hash);

    // Window thread: is this texture in the game's files (files/index.csv)?
    // 1 yes, 0 no (a movie frame, an effect the game draws itself), -1 no index.
    int inGameFiles(uint64_t hash);

    // Window thread (the one drawing with OpenGL).
    // The pack: replace/ has pictures and texture_pack is not "no".
    bool available();
    size_t pictureCount();
    bool shown();
    // Turning it on reads replace/ again (pictures added while playing) and
    // counts up generation(): drop pictures already on the GPU.
    void setShown(bool on);
    uint64_t generation();
    // A replacement for this content hash? False: none. True and !ready: it is
    // being loaded in the background (ask again later). True and ready: the
    // pixels (RGBA8 with the GS's alpha, 0x80 = opaque), handed over once:
    // width x height, then each mip level below it down to 1x1 (2x2 averages),
    // and the lowest alpha of the picture.
    bool lookup(uint64_t hash, bool &ready, std::vector<uint32_t> &rgba, uint32_t &width, uint32_t &height,
                uint8_t &minAlpha);
    // A picture decoded ahead for a level (noteDiscFile) and not drawn yet, handed
    // over once (as lookup does), with its texture's own size: the renderer puts
    // it on the GPU in spare time, before the texture's first draw. False: none.
    bool takeReadyPicture(uint64_t &hash, std::vector<uint32_t> &rgba, uint32_t &width, uint32_t &height,
                          uint8_t &minAlpha, uint32_t &textureWidth, uint32_t &textureHeight);
    // The hash whose pictures a drawn texture takes (addAlias), else the same.
    uint64_t fileHash(uint64_t drawnHash);

    void shutdown();
}
