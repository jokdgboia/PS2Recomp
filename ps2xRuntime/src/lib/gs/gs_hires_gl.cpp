// Higher-resolution redraw of the recorded GS stream (runtime/gs/gs_hires.h)
// with OpenGL, on the thread that owns the window's GL context.
//
// Each frame buffer the game draws into gets a scaled copy (colour + depth).
// Conventions: PS2 row 0 is GL row 0 (so a copy reads the right way up when
// drawn as a texture with raylib); the stored alpha is A/128 (0x80 = 1.0),
// the blend factor the GS uses, clamped to 1. The shader follows the software
// renderer's rules: pixels sample at their corner (half a scaled pixel), texels
// half a texel back for both filters, (Ct*Cf)>>7 texture functions, fog >>8.

#include "runtime/gs/gs_hires.h"
#include "runtime/gs/gs_texture_pack.h"

// OpenGL 3.3 through raylib's loader (glad), on every system: InitWindow loads
// the functions before the first redraw. macOS's own <OpenGL/gl3.h> would only
// exist there; Windows and Linux need a loader.
#include "external/glad.h"
#ifndef GL_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_TEXTURE_MAX_ANISOTROPY_EXT 0x84FE
#endif
#ifndef GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT
#define GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT 0x84FF
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <thread>
#include <chrono>

double ps2xHostSeconds(); // ps2_pad.cpp: seconds since the runner started
bool ps2xWidescreenShown(); // ps2_runtime.cpp: the game draws a 16:9 view, shown at 16:9 now (no movie)
uint32_t ps2xShownHeight();  // ps2_runtime.cpp: lines of the frame buffer the window shows

namespace
{
    const char *const kVertexShader = R"(#version 330
layout(location = 0) in vec3 aPos;    // x, y in PS2 pixels, z depth 0..1
layout(location = 1) in vec4 aColor;  // 0..255
layout(location = 2) in vec3 aTex;    // s, t, q (texels with q = 1 for UV)
layout(location = 3) in float aFog;   // 0..255
uniform vec2 uTarget;                 // frame buffer size in PS2 pixels
uniform float uScale;
uniform float uZBias;                 // a 16-bit depth buffer: rounding there truncates as the GS does
out vec4 vColor;
out vec3 vTex;
out float vFog;
flat out vec4 vFlatColor;
void main()
{
    // The GS samples a pixel at its corner: half a (scaled) pixel later.
    vec2 p = aPos.xy + vec2(0.5 / uScale);
    gl_Position = vec4(p / uTarget * 2.0 - 1.0, (aPos.z + uZBias) * 2.0 - 1.0, 1.0);
    vColor = aColor;
    vFlatColor = aColor;
    vTex = aTex;
    vFog = aFog;
}
)";

    const char *const kFragmentShader = R"(#version 330
in vec4 vColor;
in vec3 vTex;
in float vFog;
flat in vec4 vFlatColor;
uniform int uTexMode;        // 0 none, 1 decoded texture, 2 frame buffer copy
uniform sampler2D uTexture;
uniform vec2 uTexSize;       // texture size in PS2 texels
uniform vec2 uTexDims;       // TW, TH (STQ scale)
uniform vec2 uSrcScale;      // scale of a frame buffer copy or point-sampled replacement (else 1)
uniform int uFst;
uniform int uLinear;
uniform int uWrapU, uWrapV;  // 0 repeat, 1 clamp
uniform int uTfx, uTcc;
uniform int uIip;
uniform int uFog;
uniform vec3 uFogColor;
uniform int uAtst;
uniform float uAref;
uniform int uAlphaPass;      // 0 all, 1 passing the alpha test, 2 failing it
uniform int uMip;            // mip levels + anisotropic filtering (smooth textures)
uniform int uAlphaBase;      // alpha from the full-size texture (alpha-tested cut-outs)
uniform float uZQuant;        // > 0: depth in whole Z-buffer steps, as the GS compares (16-bit Z)
uniform int uNative;         // a shrinking read of a frame buffer: sampled on the PS2's own pixel grid
uniform float uScale;        // the target's scale (as in the vertex shader)
out vec4 outColor;

vec2 wrapCoord(vec2 c)
{
    if (uWrapU == 1) c.x = clamp(c.x, 0.5 / (uTexSize.x * uSrcScale.x), 1.0 - 0.5 / (uTexSize.x * uSrcScale.x));
    else c.x = fract(c.x);
    if (uWrapV == 1) c.y = clamp(c.y, 0.5 / (uTexSize.y * uSrcScale.y), 1.0 - 0.5 / (uTexSize.y * uSrcScale.y));
    else c.y = fract(c.y);
    return c;
}

vec4 fetchTexel(vec2 uv)     // uv in PS2 texels
{
    vec4 t;
    if (uLinear != 0)
    {
        // Bilinear from (u - 0.5): GL blends around coordinate * size - 0.5.
        vec2 c = (uv - 0.5 + 0.5 / uSrcScale) / uTexSize;
        if (uMip != 0)
        {
            // Mip level and anisotropy from the derivatives of the coordinate:
            // unwrapped along a repeating axis (fract() would make a seam of
            // the smallest level), clamped along a clamping one. Where a
            // clamping axis is outside the picture the GS reads its edge
            // texels, so the full-size level does: blood decals are projected
            // onto walls with coordinates far outside a small picture, and
            // the smallest level (the whole picture averaged, red) covered
            // those walls with big red triangles where the edge is clear.
            vec2 w = (uWrapU == 0 && uWrapV == 0) ? c : wrapCoord(c);
            vec2 g = vec2(uWrapU == 1 ? w.x : c.x, uWrapV == 1 ? w.y : c.y);
            vec2 dx = dFdx(g), dy = dFdy(g);
            if (g != c)
            {
                dx = vec2(0.0);
                dy = vec2(0.0);
            }
            t = textureGrad(uTexture, w, dx, dy);
            if (uAlphaBase != 0)
                t.a = textureLod(uTexture, w, 0.0).a; // cut-outs keep their full-size outline
        }
        else if (uWrapU == 0 && uWrapV == 0)
            t = texture(uTexture, c);
        else
            t = texture(uTexture, wrapCoord(c));
    }
    else
    {
        vec2 c = (floor((uv - 0.5) * uSrcScale) + 0.5) / (uTexSize * uSrcScale);
        t = texture(uTexture, wrapCoord(c));
    }
    vec4 v = t * 255.0;
    if (uTexMode == 2)
        v.a = t.a * 128.0;   // frame buffer copies keep A/128
    return v;
}

// One PS2 texel of a scaled frame buffer copy: the mean of its block of scaled
// texels (its colour as the PS2 would hold it, with the finer coverage averaged).
vec4 blockTexel(ivec2 t)
{
    int s = max(int(uSrcScale.x + 0.5), 1);
    ivec2 size = textureSize(uTexture, 0);
    vec4 sum = vec4(0.0);
    for (int y = 0; y < s; ++y)
        for (int x = 0; x < s; ++x)
            sum += texelFetch(uTexture, clamp(t * s + ivec2(x, y), ivec2(0), size - 1), 0);
    return sum / float(s * s);
}

// Bilinear as the GS does it (around uv - 0.5), between whole PS2 texels.
vec4 fetchNative(vec2 uv)
{
    vec2 t = uv - 0.5;
    vec2 t0 = floor(t);
    vec2 f = t - t0;
    ivec2 i0 = ivec2(t0);
    vec4 a = blockTexel(i0), b = blockTexel(i0 + ivec2(1, 0));
    vec4 c = blockTexel(i0 + ivec2(0, 1)), d = blockTexel(i0 + ivec2(1, 1));
    vec4 t4 = mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
    vec4 v = t4 * 255.0;
    v.a = t4.a * 128.0;   // frame buffer copies keep A/128
    return v;
}

void main()
{
    vec4 cf = (uIip != 0) ? vColor : vFlatColor;
    vec4 c = cf;
    if (uTexMode != 0)
    {
        vec2 uv = (uFst != 0) ? vTex.xy : (vTex.xy / vTex.z) * uTexDims;
        vec4 ct;
        if (uNative != 0)
        {
            // Halving a region to average it (a lamp's visibility: 16x16 pixels
            // down to one in four steps) only averages on the PS2's grid: at a
            // scale each step would pick every other scaled pixel, and the last
            // pixel be one point of the region. Every scaled pixel of a PS2 pixel
            // takes the value at that pixel's own sample point (scaled pixel
            // s * P samples at P), from whole PS2 texels.
            vec2 frag = floor(gl_FragCoord.xy);
            vec2 base = floor(frag / uScale) * uScale;
            vec2 snapped = uv + dFdx(uv) * (base.x - frag.x) + dFdy(uv) * (base.y - frag.y);
            ct = fetchNative(snapped);
        }
        else
            ct = fetchTexel(uv);
        if (uTfx == 0)
        {
            c.rgb = floor(ct.rgb * cf.rgb / 128.0);
            c.a = (uTcc != 0) ? floor(ct.a * cf.a / 128.0) : cf.a;
        }
        else if (uTfx == 1)
        {
            c.rgb = ct.rgb;
            c.a = (uTcc != 0) ? ct.a : cf.a;
        }
        else if (uTfx == 2)
        {
            c.rgb = floor(ct.rgb * cf.rgb / 128.0) + cf.a;
            c.a = (uTcc != 0) ? ct.a + cf.a : cf.a;
        }
        else
        {
            c.rgb = floor(ct.rgb * cf.rgb / 128.0) + cf.a;
            c.a = (uTcc != 0) ? ct.a : cf.a;
        }
        c = clamp(c, 0.0, 255.0);
    }
    if (uFog != 0)
    {
        float f = floor(vFog);
        c.rgb = floor(f * c.rgb / 256.0) + floor((255.0 - f) * uFogColor / 256.0);
    }
    float a = floor(c.a + 0.0001);
    bool pass = true;
    if (uAtst == 0) pass = false;
    else if (uAtst == 2) pass = a < uAref;
    else if (uAtst == 3) pass = a <= uAref;
    else if (uAtst == 4) pass = a == uAref;
    else if (uAtst == 5) pass = a >= uAref;
    else if (uAtst == 6) pass = a > uAref;
    else if (uAtst == 7) pass = a != uAref;
    if (uAlphaPass == 1 && !pass) discard;
    if (uAlphaPass == 2 && pass) discard;
    outColor = vec4(c.rgb / 255.0, min(a / 128.0, 1.0));
    // The GS truncates the interpolated Z to whole steps before the test and
    // the write: a lamp's visibility square and the bulb within one step of
    // it are equal there (visible), not a hair behind. Only where 16-bit depth
    // buffers cannot do it (initRenderer's check): writing the depth here turns
    // off the GPU's hidden-surface removal for every draw.
    gl_FragDepth = uZQuant > 0.0 ? floor(gl_FragCoord.z * uZQuant + 0.01) / uZQuant : gl_FragCoord.z;
}
)";

    // Region copies for self-reading draws (feedbackRefresh): one triangle over
    // the whole target, clipped by the scissor to the region, each pixel
    // fetched from the same place in the source.
    const char *const kCopyVertexShader = R"(#version 330
void main()
{
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
)";

    const char *const kCopyFragmentShader = R"(#version 330
uniform sampler2D uSource;
uniform ivec2 uOffset; // the target pixel of the source's first texel
uniform int uDivide;   // target pixels per source texel (1, or the scale for uploads)
out vec4 outColor;
void main()
{
    outColor = texelFetch(uSource, (ivec2(gl_FragCoord.xy) - uOffset) / uDivide, 0);
}
)";

    // A rectangle in PS2 pixels (x1, y1 exclusive).
    struct FeedbackRect
    {
        int x0, y0, x1, y1;
    };

    // The 512 x 512 copy of a 512-wide frame buffer covers 448-line pictures.
    struct Surface
    {
        GLuint fbo = 0, color = 0, depth = 0;
        uint32_t width = 0, height = 0; // PS2 pixels
        int scale = 1;
        bool depth16 = false; // 16-bit depth (useDepth16), else 32-bit float
    };

    struct GlVertex
    {
        float x, y, z;
        float r, g, b, a;
        float s, t, q;
        float fog;
    };

    struct Renderer
    {
        bool tried = false, ready = false;
        GLuint program = 0, vao = 0, vbo = 0;
        GLuint programNoDiscard = 0; // the same shader without discard (draws without an alpha test), 0: none
        GLint uTarget = -1, uScale = -1, uTexMode = -1, uTexture = -1, uTexSize = -1, uTexDims = -1, uSrcScale = -1,
              uFst = -1, uLinear = -1, uWrapU = -1, uWrapV = -1, uTfx = -1, uTcc = -1, uIip = -1, uFog = -1,
              uFogColor = -1, uAtst = -1, uAref = -1, uAlphaPass = -1, uMip = -1, uAlphaBase = -1, uZQuant = -1, uNative = -1,
              uZBias = -1;
        float maxAniso = 1.0f; // 1: anisotropic filtering unavailable
        // 16-bit Z (the GS's whole steps) by 16-bit depth buffers instead of a
        // depth write in the shader (checkDepth16): the depth shift that makes
        // the GPU's conversion truncate like the GS, in 0..1 depth units.
        bool depth16 = false;
        float zBias16 = 0.0f;
        bool warnedMixedZ = false;
        std::unordered_map<uint32_t, Surface> surfaces;
        struct CachedTexture
        {
            GLuint id = 0;
            uint64_t lastUse = 0;
            bool mips = false; // mip levels made (first smooth use)
        };
        std::unordered_map<uint64_t, CachedTexture> textures; // by content hash
        uint64_t lastTextureSweep = 0;
        // Replacement pictures (gs_texture_pack), by content hash; id 0: none.
        struct HdTexture
        {
            GLuint id = 0;
            float scaleX = 1.0f, scaleY = 1.0f; // picture size / texture size
            uint8_t minAlpha = 0;
            uint64_t lastUse = 0;
            bool drawn = false; // counted in the coverage (a picture put on the GPU ahead is not, until drawn)
        };
        std::unordered_map<uint64_t, HdTexture> hd; // by the file's hash (gs_texture_pack::fileHash)
        uint64_t hdAhead = 0; // pictures put on the GPU before their first draw
        uint64_t lastPictureSweep = ~0ull;
        uint64_t hdGeneration = 0;
        uint64_t hdUploaded = 0;
        // Bytes of pack pictures still to upload this window update (a new
        // place brings hundreds; a 2048x2048 picture is 16 MB): at least one.
        int64_t hdBudget = 0;
        // Feedback runs (drawRun): write rectangles of the current group, and
        // counts for PS2X_HIRES_STATS=1.
        std::vector<FeedbackRect> feedbackWrites;
        uint64_t statFeedbackGroups = 0, statFeedbackPrims = 0;
        uint64_t statFeedbackRuns = 0, statFeedbackMaxRun = 0;
        uint64_t updates = 0;
        std::vector<GlVertex> vertices;
        GLuint uploadTexture = 0, uploadFbo = 0;
        GLuint feedbackTexture = 0, feedbackFbo = 0;
        GLsizei feedbackW = 0, feedbackH = 0;
        GLuint copyProgram = 0, copyVao = 0; // region copies by drawing (0: blits)
        // Regions of the snapshot (feedbackTexture) still equal to the surface
        // they were copied from: not drawn over since.
        GLuint snapshotFbo = 0;
        std::vector<FeedbackRect> snapshotValid;
        uint64_t statCopiesSkipped = 0;
        GLint copySource = -1, copyOffset = -1, copyDivide = -1;
        double statCopySeconds = 0.0;        // CPU time in region copies (PS2X_HIRES_STATS)
        double statWideSeconds = 0.0;        // CPU time in widenFlatDraws
        double statPassSeconds = 0.0, statPassMax = 0.0; // whole update() passes
        uint64_t statPasses = 0, statFrames = 0, statPrims = 0, statRuns = 0, statFlipGroups = 0, statBufferChanges = 0;
        // GPU time of the replays (PS2X_HIRES_STATS): a few timer queries in turn.
        GLuint gpuQueries[4] = {0, 0, 0, 0};
        bool gpuQueryBusy[4] = {false, false, false, false};
        int gpuQueryNext = 0;
        double statGpuMs = 0.0, statGpuMaxMs = 0.0;
        uint64_t statGpuPasses = 0;
        uint32_t statLastFbp = 0xFFFFFFFFu;
        uint64_t statWideFlats = 0, statWideChecks = 0;
        // Changes of the frame buffer drawn into (bindDraw): each ends a render
        // pass. Cheap on the M4 as measured (a region copy, two of them, cost
        // ~0.03 ms of GPU time at 5x), but worth counting where a scene is slow.
        GLuint lastDrawFbo = 0xFFFFFFFFu;
        uint64_t statTargetSwitches = 0;
        // PS2X_HIRES_GPU_TARGETS=1 (with PS2X_HIRES_STATS): GPU time per render
        // target, a timer query from each switch to the next, every 2 s.
        struct TargetQuery
        {
            GLuint query = 0;
            uint64_t key = 0; // the fbo, or with PS2X_HIRES_GPU_CATEGORIES fbo << 16 | the kind of draw
            bool busy = false;
        };
        std::vector<TargetQuery> targetQueries;
        int activeTargetQuery = -1;
        uint64_t currentCategory = ~0ull;
        std::unordered_map<uint64_t, std::pair<double, uint32_t>> targetGpu; // key -> ms, passes
        // PS2X_HIRES_PASS_TRACE=seconds: the targets of one update() pass in
        // order, with the draw runs and primitives each got (bindDraw, drawRun).
        bool tracePass = false;
        struct TraceStep
        {
            GLuint fbo;
            uint32_t runs, prims;
        };
        std::vector<TraceStep> passTrace;
        uint64_t unsupportedBlends = 0;
        bool haveDisplay = false;
        uint32_t displayFbp = 0, displayX = 0, displayY = 0;
        // Widescreen (widenFlatDraws): frame buffers the game has displayed, and the
        // one its 3D scene (depth-tested triangles) was last drawn into.
        std::vector<uint32_t> displayedFbps;
        int64_t sceneFbp = -1;
        // Frames without any 3D world (title cards, loading screens, menus):
        // nothing in them is narrowed, and after a second of them in a row the
        // window shows them at 4:3, like movies. (Such screens draw the picture
        // once and then only what moves: a part narrowed with other pieces in
        // the first frame and alone later landed twice, e.g. a tape's reels.)
        bool frameHas3D = false;   // the frame being drawn, so far (across passes)
        bool frameHasLayout = false; // ... has drawn a textured 2D piece smaller than the screen (text, pictures)
        uint32_t layoutFrames = 0; // frames in a row with a 2D layout and no 3D
        bool flatMode = true;      // show at 4:3 (until the first 3D frame: logos, menus)
    };

    gs_hires_gl::UpdateStats g_updateStats; // the current / last update()

    // packCoverage(): textures drawn with the pack shown, with and without a picture.
    // Counts changes of the picture on screen: a flip to another buffer, or a
    // draw into the shown one (window thread; drawn streams into other buffers
    // do not change what the window shows).
    uint64_t g_pictureGeneration = 0;
    std::mutex g_packCoverageMutex;
    std::unordered_set<uint64_t> g_packWith, g_packWithout, g_packWaited, g_packOthers;
    // Textures drawn as the original while their picture exists (still decoding,
    // or waiting for the frame's upload budget): when that first happened, how
    // many there were once the picture came, and the longest wait (a visible pop).
    std::unordered_map<uint64_t, double> g_packWaitStart; // window thread
    size_t g_packPopped = 0;
    double g_packLongestWait = 0.0;

    void notePackWait(uint64_t hash)
    {
        g_packWaitStart.emplace(hash, ps2xHostSeconds());
    }

    void notePackShown(uint64_t hash)
    {
        const auto it = g_packWaitStart.find(hash);
        if (it == g_packWaitStart.end())
            return;
        const double waited = ps2xHostSeconds() - it->second;
        g_packWaitStart.erase(it);
        std::lock_guard<std::mutex> lock(g_packCoverageMutex);
        ++g_packPopped;
        g_packLongestWait = std::max(g_packLongestWait, waited);
    }
    std::vector<uint64_t> g_packWithoutFirst;

    Renderer &renderer()
    {
        static Renderer s_renderer;
        return s_renderer;
    }

    // Binds the frame buffer to draw into (GL_FRAMEBUFFER or GL_DRAW_FRAMEBUFFER),
    // counting changes of it for PS2X_HIRES_STATS.
    bool gpuTargetsOn()
    {
        static const bool s_on = std::getenv("PS2X_HIRES_GPU_TARGETS") != nullptr && std::getenv("PS2X_HIRES_STATS") != nullptr;
        return s_on;
    }

    void endTargetQuery(Renderer &r)
    {
        if (r.activeTargetQuery < 0)
            return;
        glEndQuery(GL_TIME_ELAPSED);
        r.activeTargetQuery = -1;
    }

    bool gpuCategoriesOn()
    {
        static const bool s_on = gpuTargetsOn() && std::getenv("PS2X_HIRES_GPU_CATEGORIES") != nullptr;
        return s_on;
    }

    void beginTargetQuery(Renderer &r, uint64_t key)
    {
        if (r.targetQueries.empty())
        {
            r.targetQueries.resize(4096);
            for (auto &q : r.targetQueries)
                glGenQueries(1, &q.query);
        }
        for (size_t k = 0; k < r.targetQueries.size(); ++k)
            if (!r.targetQueries[k].busy)
            {
                r.targetQueries[k].busy = true;
                r.targetQueries[k].key = key;
                glBeginQuery(GL_TIME_ELAPSED, r.targetQueries[k].query);
                r.activeTargetQuery = static_cast<int>(k);
                return;
            }
    }

    void collectTargetQueries(Renderer &r)
    {
        for (size_t k = 0; k < r.targetQueries.size(); ++k)
        {
            Renderer::TargetQuery &q = r.targetQueries[k];
            if (!q.busy || static_cast<int>(k) == r.activeTargetQuery)
                continue;
            GLuint available = 0;
            glGetQueryObjectuiv(q.query, GL_QUERY_RESULT_AVAILABLE, &available);
            if (!available)
                continue;
            GLuint64 ns = 0;
            glGetQueryObjectui64v(q.query, GL_QUERY_RESULT, &ns);
            auto &entry = r.targetGpu[q.key];
            entry.first += static_cast<double>(ns) / 1e6;
            ++entry.second;
            q.busy = false;
        }
    }

    void bindDraw(Renderer &r, GLenum which, GLuint fbo)
    {
        glBindFramebuffer(which, fbo);
        if (fbo != r.lastDrawFbo)
        {
            r.lastDrawFbo = fbo;
            ++r.statTargetSwitches;
            if (gpuTargetsOn())
            {
                endTargetQuery(r);
                beginTargetQuery(r, gpuCategoriesOn() ? (static_cast<uint64_t>(fbo) << 16 | 0xFFFFu) : fbo);
                r.currentCategory = ~0ull;
            }
            if (r.tracePass)
                r.passTrace.push_back(Renderer::TraceStep{fbo, 0u, 0u});
        }
    }

    // A draw that reads the frame buffer it writes sees the pixels as they are
    // before it (as on the GS): each primitive of such a run reads a snapshot
    // of the region it samples, refreshed just before it is drawn.
    GLuint feedbackTexture(Renderer &r, const Surface &s)
    {
        const GLsizei w = static_cast<GLsizei>(s.width * s.scale), h = static_cast<GLsizei>(s.height * s.scale);
        if (r.feedbackW != w || r.feedbackH != h)
        {
            if (r.feedbackTexture == 0)
            {
                glGenTextures(1, &r.feedbackTexture);
                glGenFramebuffers(1, &r.feedbackFbo);
            }
            glBindTexture(GL_TEXTURE_2D, r.feedbackTexture);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            bindDraw(r, GL_FRAMEBUFFER, r.feedbackFbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, r.feedbackTexture, 0);
            r.feedbackW = w;
            r.feedbackH = h;
            r.snapshotValid.clear();
            r.snapshotFbo = 0;
        }
        return r.feedbackTexture;
    }

    FeedbackRect clampToSurface(const Surface &s, FeedbackRect a)
    {
        a.x0 = std::clamp(a.x0, 0, static_cast<int>(s.width));
        a.x1 = std::clamp(a.x1, 0, static_cast<int>(s.width));
        a.y0 = std::clamp(a.y0, 0, static_cast<int>(s.height));
        a.y1 = std::clamp(a.y1, 0, static_cast<int>(s.height));
        return a;
    }

    // The snapshot still holds these pixels as they are on the surface (copied,
    // not drawn over since): the light boxes around a lamp all read its one
    // visibility pixel, and only the first needs a copy.
    bool snapshotHas(const Renderer &r, const Surface &s, const FeedbackRect &want)
    {
        if (r.snapshotFbo != s.fbo)
            return false;
        for (const FeedbackRect &v : r.snapshotValid)
            if (want.x0 >= v.x0 && want.y0 >= v.y0 && want.x1 <= v.x1 && want.y1 <= v.y1)
                return true;
        return false;
    }

    // Something was drawn into [x0, x1) x [y0, y1) of the surface with this fbo.
    void snapshotDrawn(Renderer &r, GLuint fbo, const FeedbackRect &w)
    {
        if (fbo != r.snapshotFbo || r.snapshotValid.empty())
            return;
        std::vector<FeedbackRect> &v = r.snapshotValid;
        v.erase(std::remove_if(v.begin(), v.end(),
                               [&](const FeedbackRect &a) { return a.x0 < w.x1 && w.x0 < a.x1 && a.y0 < w.y1 && w.y0 < a.y1; }),
                v.end());
    }

    // Copies the region [x0, x1) x [y0, y1) (PS2 pixels) of the surface into
    // the snapshot. Leaves the read/draw frame buffers bound elsewhere.
    void feedbackRefresh(Renderer &r, const Surface &s, int x0, int y0, int x1, int y1)
    {
        const int sc = s.scale;
        x0 = std::clamp(x0, 0, static_cast<int>(s.width));
        x1 = std::clamp(x1, 0, static_cast<int>(s.width));
        y0 = std::clamp(y0, 0, static_cast<int>(s.height));
        y1 = std::clamp(y1, 0, static_cast<int>(s.height));
        if (x1 <= x0 || y1 <= y0)
            return;
        const double start = ps2xHostSeconds();
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        if (r.copyProgram != 0)
        {
            // Drawn: the feedback texture has the target's size, so each pixel
            // copies the one at the same place. The caller sets the program,
            // scissor and blending again (bind() and drawRun's restore).
            bindDraw(r, GL_FRAMEBUFFER, r.feedbackFbo);
            glEnable(GL_SCISSOR_TEST);
            glScissor(x0 * sc, y0 * sc, (x1 - x0) * sc, (y1 - y0) * sc);
            glDisable(GL_BLEND);
            glDisable(GL_DEPTH_TEST);
            glUseProgram(r.copyProgram);
            glUniform1i(r.copySource, 0);
            glUniform2i(r.copyOffset, 0, 0);
            glUniform1i(r.copyDivide, 1);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, s.color);
            glBindVertexArray(r.copyVao);
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
        else
        {
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s.fbo);
            bindDraw(r, GL_DRAW_FRAMEBUFFER, r.feedbackFbo);
            glDisable(GL_SCISSOR_TEST);
            glBlitFramebuffer(x0 * sc, y0 * sc, x1 * sc, y1 * sc, x0 * sc, y0 * sc, x1 * sc, y1 * sc, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        }
        ++g_updateStats.regionCopies;
        if (r.snapshotFbo != s.fbo)
        {
            r.snapshotValid.clear();
            r.snapshotFbo = s.fbo;
        }
        if (r.snapshotValid.size() >= 64u)
            r.snapshotValid.erase(r.snapshotValid.begin());
        r.snapshotValid.push_back(FeedbackRect{x0, y0, x1, y1});
        const double seconds = ps2xHostSeconds() - start;
        r.statCopySeconds += seconds;
        g_updateStats.copyMs += seconds * 1000.0;
    }

    GLuint compile(GLenum kind, const char *source)
    {
        const GLuint shader = glCreateShader(kind);
        glShaderSource(shader, 1, &source, nullptr);
        glCompileShader(shader);
        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok)
        {
            char log[2048];
            glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
            std::fprintf(stderr, "[hires] shader: %s\n", log);
            glDeleteShader(shader);
            return 0;
        }
        return shader;
    }

    // PS2X_HIRES_ZQUANT=0: compare exact depths (before the lamp fix).
    bool zQuantOn()
    {
        static const bool s_on = []()
        {
            const char *text = std::getenv("PS2X_HIRES_ZQUANT");
            return !(text && text[0] == '0');
        }();
        return s_on;
    }

    // Can 16-bit depth buffers compare in the GS's whole Z steps? The GS
    // truncates Z to the buffer's steps before the test; a shader writing the
    // depth did it, but that turns off the GPU's hidden-surface removal (every
    // covered pixel shaded: 75% against 53% GPU at 5x in the rainy train yard).
    // A 16-bit buffer quantizes in the hardware if the GPU converts a fragment's
    // depth to the buffer's 16 bits before the test. Checked on a 1x1 target:
    // depths within one step must compare equal, and whether the conversion
    // rounds or truncates gives the shift (r.zBias16) that makes it truncate.
    // Anything unexpected keeps the depth write in the shader.
    void checkDepth16(Renderer &r)
    {
        static const char *const kTestVertex = R"(#version 330
uniform float uZ;
void main()
{
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(p * 2.0 - 1.0, uZ * 2.0 - 1.0, 1.0);
}
)";
        static const char *const kTestFragment = R"(#version 330
out vec4 outColor;
void main()
{
    outColor = vec4(1.0);
}
)";
        GLint viewport[4], program = 0, vao = 0, drawFbo = 0, readFbo = 0, depthFunc = 0, texture = 0;
        GLboolean depthTest = glIsEnabled(GL_DEPTH_TEST), scissor = glIsEnabled(GL_SCISSOR_TEST), blend = glIsEnabled(GL_BLEND),
                  depthMask = GL_TRUE;
        GLfloat clearColor[4], clearDepth = 1.0f;
        glGetIntegerv(GL_VIEWPORT, viewport);
        glGetIntegerv(GL_CURRENT_PROGRAM, &program);
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
        glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFbo);
        glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &readFbo);
        glGetIntegerv(GL_DEPTH_FUNC, &depthFunc);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &texture);
        glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);
        glGetFloatv(GL_COLOR_CLEAR_VALUE, clearColor);
        glGetFloatv(GL_DEPTH_CLEAR_VALUE, &clearDepth);

        const char *outcome = "the shader writes the depth";
        const GLuint vs = compile(GL_VERTEX_SHADER, kTestVertex), fs = compile(GL_FRAGMENT_SHADER, kTestFragment);
        GLuint testProgram = 0, testVao = 0, color = 0, depth = 0, fbo = 0;
        if (vs && fs)
        {
            testProgram = glCreateProgram();
            glAttachShader(testProgram, vs);
            glAttachShader(testProgram, fs);
            glLinkProgram(testProgram);
            GLint linked = 0;
            glGetProgramiv(testProgram, GL_LINK_STATUS, &linked);
            if (!linked)
            {
                glDeleteProgram(testProgram);
                testProgram = 0;
            }
        }
        if (vs)
            glDeleteShader(vs);
        if (fs)
            glDeleteShader(fs);
        if (testProgram != 0)
        {
            glGenVertexArrays(1, &testVao);
            glGenTextures(1, &color);
            glBindTexture(GL_TEXTURE_2D, color);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
            glGenTextures(1, &depth);
            glBindTexture(GL_TEXTURE_2D, depth);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT16, 1, 1, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, nullptr);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glGenFramebuffers(1, &fbo);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, color, 0);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, depth, 0);
            if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
            {
                glViewport(0, 0, 1, 1);
                glDisable(GL_SCISSOR_TEST);
                glDisable(GL_BLEND);
                glEnable(GL_DEPTH_TEST);
                glUseProgram(testProgram);
                glBindVertexArray(testVao);
                const GLint uZ = glGetUniformLocation(testProgram, "uZ");
                // Store `base` (in steps), then draw `probe` with `func`: drawn?
                const auto passes = [&](double base, double probe, GLenum func)
                {
                    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    glDepthMask(GL_TRUE);
                    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
                    glClearDepth(0.0);
                    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
                    glDepthFunc(GL_ALWAYS);
                    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                    glUniform1f(uZ, static_cast<float>(base / 65535.0));
                    glDrawArrays(GL_TRIANGLES, 0, 3);
                    glDepthFunc(func);
                    glDepthMask(GL_FALSE);
                    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    glUniform1f(uZ, static_cast<float>(probe / 65535.0));
                    glDrawArrays(GL_TRIANGLES, 0, 3);
                    uint8_t pixel[4] = {0, 0, 0, 0};
                    glReadPixels(0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
                    return pixel[0] != 0;
                };
                // How a stored depth converts: 1000.75 steps reads back as 1001 or 1000.
                passes(1000.75, 1000.75, GL_ALWAYS);
                uint16_t stored = 0;
                glReadPixels(0, 0, 1, 1, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, &stored);
                const bool rounds = stored == 1001u, truncates = stored == 1000u;
                // Two depths in the same step: equal (>= passes, > fails), and a
                // probe below the stored depth must not lose to it.
                const double lo = rounds ? 1000.6 : 1000.2, hi = rounds ? 1001.4 : 1000.9;
                if ((rounds || truncates) && passes(1000.75, lo, GL_GEQUAL) &&
                    !passes(1000.75, hi, GL_GREATER) && passes(1000.75, hi, GL_GEQUAL))
                {
                    r.depth16 = true;
                    // floor(z + 0.01), as the shader did: round(z - 0.49) or trunc(z + 0.01).
                    r.zBias16 = static_cast<float>((rounds ? 0.01 - 0.5 : 0.01) / 65535.0);
                    outcome = rounds ? "16-bit depth buffers (the GPU rounds; shifted half a step)"
                                     : "16-bit depth buffers (the GPU truncates)";
                }
                else
                    std::fprintf(stderr, "[hires] 16-bit depth check: stored %u, unexpected comparisons\n", stored);
            }
            glDeleteFramebuffers(1, &fbo);
            glDeleteTextures(1, &color);
            glDeleteTextures(1, &depth);
            glDeleteVertexArrays(1, &testVao);
            glDeleteProgram(testProgram);
        }
        std::fprintf(stderr, "[hires] 16-bit Z in whole steps: %s\n", outcome);

        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, static_cast<GLuint>(drawFbo));
        glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(readFbo));
        r.lastDrawFbo = 0xFFFFFFFFu;
        glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
        glUseProgram(static_cast<GLuint>(program));
        glBindVertexArray(static_cast<GLuint>(vao));
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(texture));
        if (depthTest) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST);
        if (scissor) glEnable(GL_SCISSOR_TEST); else glDisable(GL_SCISSOR_TEST);
        if (blend) glEnable(GL_BLEND); else glDisable(GL_BLEND);
        glDepthFunc(static_cast<GLenum>(depthFunc));
        glDepthMask(depthMask);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glClearColor(clearColor[0], clearColor[1], clearColor[2], clearColor[3]);
        glClearDepth(clearDepth);
    }

    bool initRenderer(Renderer &r)
    {
        if (zQuantOn())
            checkDepth16(r);
        const GLuint vs = compile(GL_VERTEX_SHADER, kVertexShader);
        // The depth write only where 16-bit buffers cannot quantize (checkDepth16).
        std::string fragment = kFragmentShader;
        const auto dropLines = [&fragment](const char *needle)
        {
            for (size_t at; (at = fragment.find(needle)) != std::string::npos;)
            {
                const size_t start = fragment.rfind('\n', at) + 1;
                fragment.erase(start, fragment.find('\n', at) + 1 - start);
            }
        };
        if (r.depth16 || !zQuantOn())
            dropLines("gl_FragDepth =");
        const GLuint fs = compile(GL_FRAGMENT_SHADER, fragment.c_str());
        if (!vs || !fs)
            return false;
        r.program = glCreateProgram();
        glAttachShader(r.program, vs);
        glAttachShader(r.program, fs);
        glLinkProgram(r.program);
        glDeleteShader(vs);
        glDeleteShader(fs);
        GLint ok = 0;
        glGetProgramiv(r.program, GL_LINK_STATUS, &ok);
        if (!ok)
        {
            char log[2048];
            glGetProgramInfoLog(r.program, sizeof(log), nullptr, log);
            std::fprintf(stderr, "[hires] program: %s\n", log);
            return false;
        }
        const auto loc = [&](const char *name) { return glGetUniformLocation(r.program, name); };
        r.uTarget = loc("uTarget");
        r.uScale = loc("uScale");
        r.uTexMode = loc("uTexMode");
        r.uTexture = loc("uTexture");
        r.uTexSize = loc("uTexSize");
        r.uTexDims = loc("uTexDims");
        r.uSrcScale = loc("uSrcScale");
        r.uFst = loc("uFst");
        r.uLinear = loc("uLinear");
        r.uWrapU = loc("uWrapU");
        r.uWrapV = loc("uWrapV");
        r.uTfx = loc("uTfx");
        r.uTcc = loc("uTcc");
        r.uIip = loc("uIip");
        r.uFog = loc("uFog");
        r.uFogColor = loc("uFogColor");
        r.uAtst = loc("uAtst");
        r.uAref = loc("uAref");
        r.uAlphaPass = loc("uAlphaPass");
        r.uZBias = loc("uZBias");
        {
            // The same shader without discard, for draws without an alpha test
            // (most): a shader that may discard keeps the GPU from removing
            // hidden pixels before shading them (53% against 44% GPU at 5x in
            // the train yard). The draws set uniforms by r.program's locations,
            // so the twin's must be the same: it keeps the test's inputs alive
            // (kill is never true there; its draws have uAlphaPass 0).
            std::string plain = fragment;
            const std::string discard1 = "    if (uAlphaPass == 1 && !pass) discard;\n";
            const std::string discard2 = "    if (uAlphaPass == 2 && pass) discard;\n";
            const std::string colour = "    outColor = vec4(c.rgb / 255.0, min(a / 128.0, 1.0));\n";
            const size_t at1 = plain.find(discard1), at2 = plain.find(discard2), atColour = plain.find(colour);
            GLuint twin = 0;
            if (at1 != std::string::npos && at2 == at1 + discard1.size() && atColour == at2 + discard2.size())
            {
                plain.replace(at1, discard1.size() + discard2.size() + colour.size(),
                              "    bool kill = (uAlphaPass == 1 && !pass) || (uAlphaPass == 2 && pass);\n" + colour +
                                  "    if (kill) outColor = vec4(0.0);\n");
                const GLuint tvs = compile(GL_VERTEX_SHADER, kVertexShader), tfs = compile(GL_FRAGMENT_SHADER, plain.c_str());
                if (tvs && tfs)
                {
                    twin = glCreateProgram();
                    glAttachShader(twin, tvs);
                    glAttachShader(twin, tfs);
                    glLinkProgram(twin);
                    GLint linked = 0;
                    glGetProgramiv(twin, GL_LINK_STATUS, &linked);
                    if (!linked)
                    {
                        glDeleteProgram(twin);
                        twin = 0;
                    }
                }
                if (tvs)
                    glDeleteShader(tvs);
                if (tfs)
                    glDeleteShader(tfs);
            }
            const char *why = twin ? nullptr : "did not build";
            if (twin)
            {
                GLint count = 0, twinCount = 0;
                glGetProgramiv(r.program, GL_ACTIVE_UNIFORMS, &count);
                glGetProgramiv(twin, GL_ACTIVE_UNIFORMS, &twinCount);
                if (count != twinCount)
                    why = "other uniforms";
                for (GLint i = 0; i < count && !why; ++i)
                {
                    char name[128];
                    GLint size = 0;
                    GLenum type = 0;
                    glGetActiveUniform(r.program, static_cast<GLuint>(i), sizeof(name), nullptr, &size, &type, name);
                    if (glGetUniformLocation(r.program, name) != glGetUniformLocation(twin, name))
                        why = "uniforms elsewhere";
                }
            }
            if (why)
            {
                if (twin)
                    glDeleteProgram(twin);
                std::fprintf(stderr, "[hires] shader without discard: %s; one shader for all draws\n", why);
            }
            else
                r.programNoDiscard = twin;
        }
        r.uMip = loc("uMip");
        r.uAlphaBase = loc("uAlphaBase");
        r.uZQuant = loc("uZQuant");
        r.uNative = loc("uNative");
        {
            while (glGetError() != GL_NO_ERROR)
            {
            }
            GLfloat maxAniso = 0.0f;
            glGetFloatv(GL_MAX_TEXTURE_MAX_ANISOTROPY_EXT, &maxAniso);
            r.maxAniso = (glGetError() == GL_NO_ERROR && maxAniso >= 1.0f) ? std::min(maxAniso, 16.0f) : 1.0f;
        }

        glGenVertexArrays(1, &r.vao);
        glGenBuffers(1, &r.vbo);
        glBindVertexArray(r.vao);
        glBindBuffer(GL_ARRAY_BUFFER, r.vbo);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(GlVertex), reinterpret_cast<void *>(offsetof(GlVertex, x)));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(GlVertex), reinterpret_cast<void *>(offsetof(GlVertex, r)));
        glEnableVertexAttribArray(2);
        glVertexAttribPointer(2, 3, GL_FLOAT, GL_FALSE, sizeof(GlVertex), reinterpret_cast<void *>(offsetof(GlVertex, s)));
        glEnableVertexAttribArray(3);
        glVertexAttribPointer(3, 1, GL_FLOAT, GL_FALSE, sizeof(GlVertex), reinterpret_cast<void *>(offsetof(GlVertex, fog)));
        glBindVertexArray(0);

        glGenTextures(1, &r.uploadTexture);
        glGenFramebuffers(1, &r.uploadFbo);

        // Region copies by drawing: on macOS every glBlitFramebuffer commits the
        // command buffer and waits until it is submitted (hundreds a frame where
        // many lamps shine). PS2X_HIRES_COPY=blit keeps the blits.
        if (const char *text = std::getenv("PS2X_HIRES_COPY"); !(text && std::strcmp(text, "blit") == 0))
        {
            const GLuint cvs = compile(GL_VERTEX_SHADER, kCopyVertexShader);
            const GLuint cfs = compile(GL_FRAGMENT_SHADER, kCopyFragmentShader);
            if (cvs && cfs)
            {
                const GLuint program = glCreateProgram();
                glAttachShader(program, cvs);
                glAttachShader(program, cfs);
                glLinkProgram(program);
                GLint linked = 0;
                glGetProgramiv(program, GL_LINK_STATUS, &linked);
                if (linked)
                {
                    r.copyProgram = program;
                    r.copySource = glGetUniformLocation(program, "uSource");
                    r.copyOffset = glGetUniformLocation(program, "uOffset");
                    r.copyDivide = glGetUniformLocation(program, "uDivide");
                    glGenVertexArrays(1, &r.copyVao);
                }
                else
                    glDeleteProgram(program);
            }
            if (cvs)
                glDeleteShader(cvs);
            if (cfs)
                glDeleteShader(cfs);
        }
        std::fprintf(stderr, "[hires] GPU redraw at %dx; smooth textures %s (anisotropic up to %.0fx)\n", gs_hires::scale(),
                     gs_hires::smoothTextures() ? "on" : "off", r.maxAniso);
        return true;
    }

    // The surface's depth as a 16-bit buffer (checkDepth16), cleared like a new
    // surface's: at its first draw with 16-bit Z, before which its depth holds
    // nothing of that format. Its frame buffer is bound.
    void useDepth16(Surface &s)
    {
        const GLsizei w = static_cast<GLsizei>(s.width * s.scale), h = static_cast<GLsizei>(s.height * s.scale);
        glDeleteTextures(1, &s.depth);
        glGenTextures(1, &s.depth);
        glBindTexture(GL_TEXTURE_2D, s.depth);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT16, w, h, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, s.depth, 0);
        glDisable(GL_SCISSOR_TEST);
        glDepthMask(GL_TRUE);
        glClearDepth(0.0);
        glClear(GL_DEPTH_BUFFER_BIT);
        s.depth16 = true;
    }

    Surface &surfaceFor(Renderer &r, uint32_t fbp, uint32_t width)
    {
        Surface &s = r.surfaces[fbp];
        if (s.fbo != 0 && s.width == width)
            return s;
        const double createStart = ps2xHostSeconds();
        struct Timed
        {
            double start;
            ~Timed()
            {
                ++g_updateStats.newSurfaces;
                g_updateStats.surfaceMs += (ps2xHostSeconds() - start) * 1000.0;
            }
        } timed{createStart};
        if (s.fbo != 0)
        {
            glDeleteFramebuffers(1, &s.fbo);
            glDeleteTextures(1, &s.color);
            glDeleteTextures(1, &s.depth);
        }
        s.width = width;
        s.height = std::max<uint32_t>(width, 512u);
        s.scale = gs_hires::scale();
        s.depth16 = false;
        const GLsizei w = static_cast<GLsizei>(s.width * s.scale), h = static_cast<GLsizei>(s.height * s.scale);
        glGenTextures(1, &s.color);
        glBindTexture(GL_TEXTURE_2D, s.color);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
        // Depth with the target (attaching one later, at the first draw that
        // needs it, made the driver stall: 55 ms at the Mall's first frame).
        glGenTextures(1, &s.depth);
        glBindTexture(GL_TEXTURE_2D, s.depth);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT32F, w, h, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glGenFramebuffers(1, &s.fbo);
        if (s.fbo == r.snapshotFbo)
        {
            r.snapshotValid.clear(); // a reused name: its snapshot regions are not this surface's
            r.snapshotFbo = 0;
        }
        bindDraw(r, GL_FRAMEBUFFER, s.fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s.color, 0);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, s.depth, 0);
        glViewport(0, 0, w, h);
        glDisable(GL_SCISSOR_TEST);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthMask(GL_TRUE);
        glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
        glClearDepth(0.0);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        return s;
    }

    // A texture's storage for all its mip levels down to 1x1, allocated at once;
    // the levels are then filled with fillLevels. Giving glTexImage2D the pixels
    // level after level made the driver reallocate: 11-12 ms for a 2048x2048
    // picture against ~1.5 ms this way (and glGenerateMipmap took 8-16 ms).
    void allocateLevels(uint32_t width, uint32_t height)
    {
        GLint level = 0;
        for (uint32_t w = width, h = height;; ++level)
        {
            glTexImage2D(GL_TEXTURE_2D, level, GL_RGBA8, static_cast<GLsizei>(w), static_cast<GLsizei>(h), 0, GL_RGBA,
                         GL_UNSIGNED_BYTE, nullptr);
            if (w == 1u && h == 1u)
                break;
            w = std::max(1u, w / 2u);
            h = std::max(1u, h / 2u);
        }
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, level);
    }

    // Copies levels from `first` on (as many as `count` texels hold, each level
    // after the previous) into the bound texture made by allocateLevels.
    void fillLevels(const uint32_t *data, size_t count, uint32_t width, uint32_t height, GLint first)
    {
        uint32_t w = width, h = height;
        for (GLint level = 0; level < first; ++level)
        {
            w = std::max(1u, w / 2u);
            h = std::max(1u, h / 2u);
        }
        size_t offset = 0;
        for (GLint level = first;; ++level)
        {
            const size_t texels = static_cast<size_t>(w) * h;
            if (offset + texels > count)
                break;
            glTexSubImage2D(GL_TEXTURE_2D, level, 0, 0, static_cast<GLsizei>(w), static_cast<GLsizei>(h), GL_RGBA,
                            GL_UNSIGNED_BYTE, data + offset);
            offset += texels;
            if (w == 1u && h == 1u)
                break;
            w = std::max(1u, w / 2u);
            h = std::max(1u, h / 2u);
        }
    }

    // One GPU copy per picture: keyed by the content hash, so a texture the
    // game moved to another place in GS memory, or decoded again, is not
    // uploaded and mip-mapped again (in the scrapyard that was hundreds per
    // frame: 50-250 ms window stalls).
    Renderer::CachedTexture &textureFor(Renderer &r, const gs_hires::Texture &texture)
    {
        auto it = r.textures.find(texture.hash);
        if (it != r.textures.end())
        {
            it->second.lastUse = r.updates;
            return it->second;
        }
        static const size_t s_cacheLimit = []()
        {
            const char *text = std::getenv("PS2X_HIRES_TEXTURE_CACHE"); // tests: sweep sooner
            return text ? static_cast<size_t>(std::strtoul(text, nullptr, 10)) : size_t{2000};
        }();
        if (r.textures.size() > s_cacheLimit && r.lastTextureSweep != r.updates)
        {
            r.lastTextureSweep = r.updates; // at most once per update
            const double sweepStart = ps2xHostSeconds();
            // Textures not drawn with for a while (about 10 s of window updates),
            // at most 32 per update: a GL texture takes ~0.08 ms to delete, and
            // dropping ~2000 at once after a long movie froze the window ~185 ms.
            uint32_t dropped = 0;
            for (auto e = r.textures.begin(); e != r.textures.end() && dropped < 32u;)
            {
                if (e->second.lastUse + 600u < r.updates)
                {
                    glDeleteTextures(1, &e->second.id);
                    e = r.textures.erase(e);
                    ++dropped;
                    ++g_updateStats.droppedTextures;
                }
                else
                    ++e;
            }
            g_updateStats.dropMs += (ps2xHostSeconds() - sweepStart) * 1000.0;
        }
        const double uploadStart = ps2xHostSeconds();
        GLuint id = 0;
        glGenTextures(1, &id);
        glBindTexture(GL_TEXTURE_2D, id);
        allocateLevels(texture.width, texture.height); // levels below are made on the first smooth use
        fillLevels(texture.rgba.data(), texture.rgba.size(), texture.width, texture.height, 0);
        g_updateStats.newTextureMs += (ps2xHostSeconds() - uploadStart) * 1000.0;
        Renderer::CachedTexture &entry = r.textures[texture.hash];
        entry = Renderer::CachedTexture{id, r.updates, false};
        ++g_updateStats.newTextures;
        g_updateStats.newTextureBytes += static_cast<uint64_t>(texture.width) * texture.height * 4u;
        return entry;
    }

    // The pack was read again (Y): pictures may have changed.
    void syncHdGeneration(Renderer &r)
    {
        if (r.hdGeneration == gs_texture_pack::generation())
            return;
        for (auto &entry : r.hd)
            if (entry.second.id)
                glDeleteTextures(1, &entry.second.id);
        r.hd.clear();
        r.hdGeneration = gs_texture_pack::generation();
    }

    // A pack picture on the GPU for a texture of this size: the picture and the
    // mip levels the decoder made after it in `rgba` (gs_texture_pack::lookup).
    Renderer::HdTexture &uploadPicture(Renderer &r, uint64_t key, const std::vector<uint32_t> &rgba, uint32_t width,
                                       uint32_t height, uint8_t minAlpha, uint32_t textureWidth, uint32_t textureHeight)
    {
        if (r.hd.size() > 4000u && r.lastPictureSweep != r.updates)
        {
            // As for textures: a few per update (deleting thousands at once stalls).
            r.lastPictureSweep = r.updates;
            uint32_t dropped = 0;
            for (auto e = r.hd.begin(); e != r.hd.end() && dropped < 32u;)
            {
                if (e->second.lastUse + 600u < r.updates)
                {
                    if (e->second.id)
                    {
                        glDeleteTextures(1, &e->second.id);
                        ++dropped;
                        ++g_updateStats.droppedTextures;
                    }
                    e = r.hd.erase(e);
                }
                else
                    ++e;
            }
        }
        const double packStart = ps2xHostSeconds();
        GLuint id = 0;
        glGenTextures(1, &id);
        glBindTexture(GL_TEXTURE_2D, id);
        allocateLevels(width, height);
        fillLevels(rgba.data(), rgba.size(), width, height, 0);
        if (rgba.size() <= static_cast<size_t>(width) * height && (width > 1u || height > 1u))
            glGenerateMipmap(GL_TEXTURE_2D); // a picture without its levels
        ++g_updateStats.packPictures;
        g_updateStats.packBytes += static_cast<uint64_t>(width) * height * 4u;
        g_updateStats.packMs += (ps2xHostSeconds() - packStart) * 1000.0;
        Renderer::HdTexture &entry = r.hd[key];
        entry.id = id;
        entry.scaleX = static_cast<float>(width) / static_cast<float>(std::max<uint32_t>(textureWidth, 1u));
        entry.scaleY = static_cast<float>(height) / static_cast<float>(std::max<uint32_t>(textureHeight, 1u));
        entry.minAlpha = static_cast<uint8_t>(minAlpha);
        entry.lastUse = r.updates;
        notePackShown(key);
        if (std::fabs(entry.scaleX - entry.scaleY) > 0.02f * std::max(entry.scaleX, entry.scaleY))
            std::fprintf(stderr, "[textures] %016llx: the picture is %ux%u, the texture %ux%u (other proportions)\n",
                         static_cast<unsigned long long>(key), width, height, textureWidth, textureHeight);
        if (++r.hdUploaded <= 3u || r.hdUploaded % 100u == 0u)
            std::fprintf(stderr, "[textures] %llu pack pictures in use (last %016llx, %ux%u for %ux%u; %llu put on the GPU before their first draw)\n",
                         static_cast<unsigned long long>(r.hdUploaded), static_cast<unsigned long long>(key), width,
                         height, textureWidth, textureHeight, static_cast<unsigned long long>(r.hdAhead));
        return entry;
    }

    // The texture pack's picture for this texture, once loaded (null: none,
    // or still loading in the background).
    const Renderer::HdTexture *hdTextureFor(Renderer &r, const gs_hires::Texture &texture)
    {
        if (!gs_texture_pack::shown())
            return nullptr;
        syncHdGeneration(r);
        const uint64_t key = gs_texture_pack::fileHash(texture.hash);
        auto it = r.hd.find(key);
        if (it != r.hd.end())
        {
            it->second.lastUse = r.updates;
            if (it->second.id != 0 && !it->second.drawn)
            {
                it->second.drawn = true; // put on the GPU ahead: drawn now
                std::lock_guard<std::mutex> lock(g_packCoverageMutex);
                g_packWith.insert(key);
            }
            return it->second.id ? &it->second : nullptr;
        }
        if (r.hdBudget <= 0)
        {
            if (gs_texture_pack::hasPicture(key))
                notePackWait(key);
            return nullptr; // the original this frame; the picture comes in a later one
        }
        bool ready = false;
        std::vector<uint32_t> rgba;
        uint32_t width = 0, height = 0;
        uint8_t minAlpha = 0;
        if (!gs_texture_pack::lookup(key, ready, rgba, width, height, minAlpha))
        {
            r.hd[key] = Renderer::HdTexture{0, 1.0f, 1.0f, 0, r.updates}; // none: don't ask again
            const bool fromFiles = gs_texture_pack::inGameFiles(key) != 0;
            std::lock_guard<std::mutex> lock(g_packCoverageMutex);
            if (!fromFiles)
                g_packOthers.insert(key);
            else if (g_packWithout.insert(key).second && g_packWithoutFirst.size() < 32u)
                g_packWithoutFirst.push_back(key);
            return nullptr;
        }
        {
            std::lock_guard<std::mutex> lock(g_packCoverageMutex);
            g_packWith.insert(key);
        }
        if (!ready)
        {
            notePackWait(key);
            std::lock_guard<std::mutex> lock(g_packCoverageMutex);
            g_packWaited.insert(key);
            return nullptr; // loading
        }
        r.hdBudget -= static_cast<int64_t>(width) * height * 4;
        Renderer::HdTexture &entry = uploadPicture(r, key, rgba, width, height, minAlpha, texture.width, texture.height);
        entry.drawn = true;
        return &entry;
    }

    // Spare time in a window update: pictures decoded ahead for the level go on
    // the GPU before their first draw (no switch from the original then). Until
    // `until` (host seconds); the texture binding is restored.
    void putPicturesAhead(Renderer &r, double until)
    {
        if (!gs_texture_pack::shown() || ps2xHostSeconds() >= until)
            return;
        syncHdGeneration(r);
        uint64_t hash = 0;
        std::vector<uint32_t> rgba;
        uint32_t width = 0, height = 0, textureWidth = 0, textureHeight = 0;
        uint8_t minAlpha = 0;
        bool saved = false;
        GLint activeTexture = GL_TEXTURE0, boundTexture = 0;
        while (ps2xHostSeconds() < until &&
               gs_texture_pack::takeReadyPicture(hash, rgba, width, height, minAlpha, textureWidth, textureHeight))
        {
            if (r.hd.count(hash))
                continue;
            if (!saved)
            {
                saved = true;
                glGetIntegerv(GL_ACTIVE_TEXTURE, &activeTexture);
                glActiveTexture(GL_TEXTURE0);
                glGetIntegerv(GL_TEXTURE_BINDING_2D, &boundTexture);
            }
            ++r.hdAhead;
            uploadPicture(r, hash, rgba, width, height, minAlpha, textureWidth, textureHeight);
        }
        if (saved)
        {
            glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(boundTexture));
            glActiveTexture(static_cast<GLenum>(activeTexture));
        }
    }

    // (A - B) * C + D with A, B, D in {Cs, Cd, 0} and C in {As, Ad, FIX}, as
    // GL blending: src * Fs (+/-) dst * Fd. False where GL cannot express it
    // (a factor above 1); those draw unblended.
    bool setBlend(uint64_t alphaReg, bool abe)
    {
        if (!abe)
        {
            glDisable(GL_BLEND);
            return true;
        }
        const uint32_t A = alphaReg & 3u, B = (alphaReg >> 2) & 3u, C = (alphaReg >> 4) & 3u, D = (alphaReg >> 6) & 3u;
        const uint32_t fix = static_cast<uint32_t>((alphaReg >> 32) & 0xFFu);
        GLenum cFactor = GL_SRC_ALPHA, cInverse = GL_ONE_MINUS_SRC_ALPHA;
        if (C == 1u)
        {
            cFactor = GL_DST_ALPHA;
            cInverse = GL_ONE_MINUS_DST_ALPHA;
        }
        else if (C == 2u)
        {
            cFactor = GL_CONSTANT_ALPHA;
            cInverse = GL_ONE_MINUS_CONSTANT_ALPHA;
            glBlendColor(0.0f, 0.0f, 0.0f, std::min(1.0f, static_cast<float>(fix) / 128.0f));
        }
        enum { Cs = 0, Cd = 1, Zero = 2 };
        GLenum src = GL_ONE, dst = GL_ZERO, eq = GL_FUNC_ADD;
        bool ok = true;
        if (A == B)
        {
            src = (D == Cs) ? GL_ONE : GL_ZERO;
            dst = (D == Cd) ? GL_ONE : GL_ZERO;
        }
        else if (A == Cs && B == Cd)
        {
            if (D == Cd) { src = cFactor; dst = cInverse; }
            else if (D == Zero) { src = cFactor; dst = cFactor; eq = GL_FUNC_SUBTRACT; }
            else ok = false;
        }
        else if (A == Cs && B == Zero)
        {
            if (D == Cd) { src = cFactor; dst = GL_ONE; }
            else if (D == Zero) { src = cFactor; dst = GL_ZERO; }
            else ok = false;
        }
        else if (A == Cd && B == Cs)
        {
            if (D == Cs) { src = cInverse; dst = cFactor; }
            else if (D == Zero) { src = cFactor; dst = cFactor; eq = GL_FUNC_REVERSE_SUBTRACT; }
            else ok = false;
        }
        else if (A == Cd && B == Zero)
        {
            if (D == Cs) { src = GL_ONE; dst = cFactor; }
            else if (D == Zero) { src = GL_ZERO; dst = cFactor; }
            else ok = false;
        }
        else if (A == Zero && B == Cs)
        {
            if (D == Cs) { src = cInverse; dst = GL_ZERO; }
            else if (D == Cd) { src = cFactor; dst = GL_ONE; eq = GL_FUNC_REVERSE_SUBTRACT; }
            else { src = GL_ZERO; dst = GL_ZERO; }
        }
        else // A == Zero && B == Cd
        {
            if (D == Cs) { src = GL_ONE; dst = cFactor; eq = GL_FUNC_SUBTRACT; }
            else if (D == Cd) { src = GL_ZERO; dst = cInverse; }
            else { src = GL_ZERO; dst = GL_ZERO; }
        }
        if (!ok)
        {
            glDisable(GL_BLEND);
            return false;
        }
        glEnable(GL_BLEND);
        // The GS writes the source alpha, unblended.
        glBlendFuncSeparate(src, dst, GL_ONE, GL_ZERO);
        glBlendEquationSeparate(eq, GL_FUNC_ADD);
        return true;
    }

    double depthScale(uint8_t zpsm)
    {
        switch (zpsm & 0x0Fu)
        {
        case 0x0: return 4294967295.0; // PSMZ32
        case 0x1: return 16777215.0;   // PSMZ24
        default: return 65535.0;       // PSMZ16, PSMZ16S
        }
    }

    void appendPrim(std::vector<GlVertex> &out, const gs_hires::Prim &p, double zScale)
    {
        const auto make = [&](const gs_hires::Vertex &v, const gs_hires::Vertex &colorFrom) -> GlVertex
        {
            GlVertex g{};
            g.x = v.x;
            g.y = v.y;
            g.z = static_cast<float>(std::clamp(v.z / zScale, 0.0, 1.0));
            g.r = colorFrom.r;
            g.g = colorFrom.g;
            g.b = colorFrom.b;
            g.a = colorFrom.a;
            g.s = v.s;
            g.t = v.t;
            g.q = v.q;
            g.fog = v.fog;
            return g;
        };
        if (p.type == GS_PRIM_SPRITE && p.count >= 2u)
        {
            // Two corners: flat colour and depth of the second, texture
            // coordinates from each corner.
            const gs_hires::Vertex &a = p.v[0], &b = p.v[1];
            gs_hires::Vertex c[4] = {a, b, a, b};
            c[0].x = a.x; c[0].y = a.y; c[0].s = a.s / a.q; c[0].t = a.t / a.q;
            c[1].x = b.x; c[1].y = a.y; c[1].s = b.s / b.q; c[1].t = a.t / a.q;
            c[2].x = a.x; c[2].y = b.y; c[2].s = a.s / a.q; c[2].t = b.t / b.q;
            c[3].x = b.x; c[3].y = b.y; c[3].s = b.s / b.q; c[3].t = b.t / b.q;
            for (gs_hires::Vertex &v : c)
            {
                v.q = 1.0f;
                v.z = b.z;
                v.fog = b.fog;
            }
            const int order[6] = {0, 1, 2, 1, 3, 2};
            for (int i : order)
                out.push_back(make(c[i], b));
            return;
        }
        if ((p.type == GS_PRIM_LINE || p.type == GS_PRIM_LINESTRIP) && p.count >= 2u)
        {
            // A line one PS2 pixel thick (wide GL lines are not available),
            // across its minor axis.
            const gs_hires::Vertex &a = p.v[0], &b = p.v[1];
            const bool xMajor = std::fabs(b.x - a.x) >= std::fabs(b.y - a.y);
            gs_hires::Vertex c[4] = {a, a, b, b};
            if (xMajor)
            {
                c[1].y += 1.0f;
                c[3].y += 1.0f;
            }
            else
            {
                c[1].x += 1.0f;
                c[3].x += 1.0f;
            }
            const int order[6] = {0, 1, 2, 1, 3, 2};
            for (int i : order)
                out.push_back(make(c[i], c[i]));
            return;
        }
        if (p.count == 3u)
        {
            for (int i = 0; i < 3; ++i)
                out.push_back(make(p.v[i], p.v[i]));
        }
    }

    void writePpm(const char *name, const std::vector<uint8_t> &rgba, int w, int h, bool flip);

    void readSurface(const Surface &s, std::vector<uint8_t> &pixels)
    {
        const int w = static_cast<int>(s.width * s.scale), h = static_cast<int>(s.height * s.scale);
        pixels.resize(static_cast<size_t>(w) * h * 4u);
        glBindTexture(GL_TEXTURE_2D, s.color);
        glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
    }

    void drawRunInner(Renderer &r, const gs_hires::Stream &stream, const gs_hires::State &st, size_t first, size_t last)
    {
        const GSDrawState &d = st.draw;
        const GSContext &ctx = d.context;
        const uint32_t width = std::max<uint32_t>(ctx.frame.fbw, 1u) * 64u;
        Surface &target = surfaceFor(r, ctx.frame.fbp, width);

        r.vertices.clear();
        const double zScale = depthScale(ctx.zbuf.psm);
        for (size_t i = first; i < last; ++i)
            appendPrim(r.vertices, stream.prims[i], zScale);
        if (r.vertices.empty())
            return;
        // The texture first: a frame buffer copy may need a snapshot (which
        // binds other frame buffers).
        int texMode = 0;
        bool feedback = false;
        GLuint textureId = 0;
        float srcScaleX = 1.0f, srcScaleY = 1.0f, sizeU = d.textureWidth, sizeV = d.textureHeight;
        Renderer::CachedTexture *cached = nullptr;
        const Renderer::HdTexture *hd = nullptr;
        if (d.prim.tme)
        {
            if (st.sourceFbp >= 0)
            {
                auto it = r.surfaces.find(static_cast<uint32_t>(st.sourceFbp));
                if (it != r.surfaces.end() && it->second.fbo != 0)
                {
                    feedback = it->second.fbo == target.fbo;
                    textureId = feedback ? feedbackTexture(r, target) : it->second.color;
                    srcScaleX = srcScaleY = static_cast<float>(it->second.scale);
                    sizeU = static_cast<float>(it->second.width);
                    sizeV = static_cast<float>(it->second.height);
                    texMode = 2;
                }
            }
            else if (st.texture)
            {
                cached = &textureFor(r, *st.texture);
                textureId = cached->id;
                texMode = 1;
                hd = hdTextureFor(r, *st.texture);
                if (hd)
                {
                    // Bilinear: the same coordinates at any size. Point
                    // sampling picks the picture's own texels, like a scaled copy.
                    textureId = hd->id;
                    if (!d.linearFilter)
                    {
                        srcScaleX = hd->scaleX;
                        srcScaleY = hd->scaleY;
                    }
                }
            }
        }
        // Smooth textures: mip levels and anisotropic filtering for bilinear
        // 3D surfaces (not sprites: text, HUD, movies, screen effects), and
        // for pack pictures (which are bigger than the screen needs).
        const bool triangles = d.prim.type == GS_PRIM_TRIANGLE || d.prim.type == GS_PRIM_TRISTRIP ||
                               d.prim.type == GS_PRIM_TRIFAN;
        const bool mip = texMode == 1 && d.linearFilter && (hd != nullptr || (triangles && gs_hires::smoothTextures()));
        {
            // PS2X_TEXTURE_STATS=1: every 2 s, how the textured draw runs were filtered.
            static const bool s_stats = std::getenv("PS2X_TEXTURE_STATS") != nullptr;
            static uint64_t s_runs[6] = {};
            static double s_last = 0.0;
            if (s_stats && texMode != 0)
            {
                ++s_runs[0];
                s_runs[1] += texMode == 1;
                s_runs[2] += texMode == 1 && triangles;
                s_runs[3] += texMode == 1 && triangles && d.linearFilter;
                s_runs[4] += mip;
                s_runs[5] += hd != nullptr;
                if (const double now = ps2xHostSeconds(); now - s_last >= 2.0)
                {
                    s_last = now;
                    std::fprintf(stderr, "[textures] runs %llu: decoded %llu, 3D %llu, 3D bilinear %llu, smooth %llu, pack %llu\n",
                                 static_cast<unsigned long long>(s_runs[0]), static_cast<unsigned long long>(s_runs[1]),
                                 static_cast<unsigned long long>(s_runs[2]), static_cast<unsigned long long>(s_runs[3]),
                                 static_cast<unsigned long long>(s_runs[4]), static_cast<unsigned long long>(s_runs[5]));
                    std::fill(std::begin(s_runs), std::end(s_runs), 0u);
                }
            }
        }

        {
            // PS2X_HIRES_TRACE=n: describe the first n draw runs that read a frame buffer.
            static int s_traceLeft = []()
            {
                const char *text = std::getenv("PS2X_HIRES_TRACE");
                return text ? std::atoi(text) : 0;
            }();
            // PS2X_HIRES_TRACE_AT=seconds: start then, and list every primitive of short runs.
            static const double s_traceAt = []()
            {
                const char *text = std::getenv("PS2X_HIRES_TRACE_AT");
                return text ? std::atof(text) : 0.0;
            }();
            if (s_traceLeft > 0 && (st.sourceFbp >= 0 || (d.prim.tme && !st.texture)) &&
                (s_traceAt <= 0.0 || ps2xHostSeconds() >= s_traceAt))
            {
                --s_traceLeft;
                if (s_traceAt > 0.0 && last - first <= 16)
                    for (size_t k = first; k < last; ++k)
                    {
                        const gs_hires::Prim &pk = stream.prims[k];
                        std::fprintf(stderr, "[hires]   prim %zu type %u:", k - first, pk.type);
                        for (uint32_t vtx = 0; vtx < pk.count; ++vtx)
                            std::fprintf(stderr, " (%.3f,%.3f z %.0f st %.3f,%.3f q %.3f a %u)", pk.v[vtx].x, pk.v[vtx].y, pk.v[vtx].z,
                                         pk.v[vtx].s, pk.v[vtx].t, pk.v[vtx].q, pk.v[vtx].a);
                        std::fprintf(stderr, "\n");
                    }
                const gs_hires::Prim &p0 = stream.prims[first];
                std::fprintf(stderr,
                             "[hires] run fb=%u src=%d texMode=%d tex=%u/%u/%02x tfx=%u tcc=%u fst=%u lin=%u clamp=%llx "
                             "alpha=%llx test=%llx prims=%zu v0=(%.1f,%.1f rgba %u,%u,%u,%u st %.3f,%.3f,%.3f) v1=(%.1f,%.1f st %.3f,%.3f,%.3f)\n",
                             ctx.frame.fbp, st.sourceFbp, texMode, ctx.tex0.tbp0, ctx.tex0.tbw, ctx.tex0.psm, ctx.tex0.tfx,
                             ctx.tex0.tcc, d.prim.fst ? 1u : 0u, d.linearFilter ? 1u : 0u,
                             static_cast<unsigned long long>(ctx.clamp), static_cast<unsigned long long>(ctx.alpha),
                             static_cast<unsigned long long>(ctx.test), last - first, p0.v[0].x, p0.v[0].y, p0.v[0].r,
                             p0.v[0].g, p0.v[0].b, p0.v[0].a, p0.v[0].s, p0.v[0].t, p0.v[0].q, p0.v[1].x, p0.v[1].y,
                             p0.v[1].s, p0.v[1].t, p0.v[1].q);
            }
        }

        // Flat shading: the last vertex's colour (the shader takes the
        // provoking vertex, set to the last one).
        bindDraw(r, GL_FRAMEBUFFER, target.fbo);
        if (r.haveDisplay && ctx.frame.fbp == r.displayFbp)
            ++g_pictureGeneration;
        if (r.depth16)
        {
            const bool zte = ((ctx.test >> 16) & 1u) != 0u;
            const uint32_t ztst = static_cast<uint32_t>((ctx.test >> 17) & 3u);
            const bool usesDepth = (zte && ztst != 1u) || (!ctx.zbuf.zmask && !(zte && ztst == 0u));
            const bool z16 = (ctx.zbuf.psm & 0x0Fu) >= 2u;
            if (usesDepth && z16 && !target.depth16)
                useDepth16(target);
            else if (usesDepth && !z16 && target.depth16 && !r.warnedMixedZ)
            {
                r.warnedMixedZ = true;
                std::fprintf(stderr, "[hires] a %s-bit Z draw into fbp %u, whose depth is 16-bit: compared in 16 bits\n",
                             (ctx.zbuf.psm & 0x0Fu) == 0u ? "32" : "24", ctx.frame.fbp);
            }
        }
        if (r.tracePass && !r.passTrace.empty())
        {
            ++r.passTrace.back().runs;
            r.passTrace.back().prims += static_cast<uint32_t>(last - first);
        }
        glViewport(0, 0, static_cast<GLsizei>(target.width * target.scale), static_cast<GLsizei>(target.height * target.scale));
        glEnable(GL_SCISSOR_TEST);
        glScissor(static_cast<GLint>(ctx.scissor.x0 * target.scale), static_cast<GLint>(ctx.scissor.y0 * target.scale),
                  static_cast<GLsizei>((ctx.scissor.x1 - ctx.scissor.x0 + 1u) * target.scale),
                  static_cast<GLsizei>((ctx.scissor.y1 - ctx.scissor.y0 + 1u) * target.scale));

        // The alpha test splits a draw into the pixels that pass and those
        // that fail (drawn per AFAIL). When the lowest possible alpha of the
        // draw already passes (opaque textures, the usual case), one pass
        // without the test is the same.
        const bool ateEarly = (ctx.test & 1u) != 0u;
        const uint32_t atstEarly = static_cast<uint32_t>((ctx.test >> 1) & 7u);
        bool testNeeded = ateEarly && atstEarly != 1u;
        if (testNeeded && (atstEarly == 5u || atstEarly == 6u))
        {
            uint32_t minAv = 255u;
            for (size_t i = first; i < last; ++i)
                for (uint32_t k = 0; k < stream.prims[i].count; ++k)
                    minAv = std::min<uint32_t>(minAv, stream.prims[i].v[k].a);
            uint32_t minA = minAv; // untextured, or the texture's alpha unused
            if (texMode != 0 && ctx.tex0.tcc != 0u)
            {
                uint32_t minAt = (texMode == 1 && st.texture) ? st.texture->minAlpha : 0u;
                if (hd)
                    minAt = std::min<uint32_t>(minAt, hd->minAlpha);
                if (ctx.tex0.tfx == 0u)
                    minA = (minAt * minAv) >> 7;
                else if (ctx.tex0.tfx == 2u)
                    minA = std::min<uint32_t>(255u, minAt + minAv);
                else
                    minA = minAt;
            }
            const uint32_t aref = static_cast<uint32_t>((ctx.test >> 4) & 0xFFu);
            if ((atstEarly == 5u && minA >= aref) || (atstEarly == 6u && minA > aref))
                testNeeded = false;
        }

        // Without the test, the program that cannot discard: a shader that may
        // discard keeps the GPU from removing hidden pixels before shading them.
        const GLuint runProgram = (!testNeeded && r.programNoDiscard != 0) ? r.programNoDiscard : r.program;

        glUseProgram(runProgram);
        glUniform2f(r.uTarget, static_cast<float>(target.width), static_cast<float>(target.height));
        glUniform1f(r.uScale, static_cast<float>(target.scale));
        glUniform1i(r.uIip, d.prim.iip ? 1 : 0);
        glUniform1i(r.uFog, d.prim.fge ? 1 : 0);
        glUniform3f(r.uFogColor, d.fogR, d.fogG, d.fogB);

        if (texMode != 0)
        {
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, textureId);
            {
                if (mip && !hd && !cached->mips)
                {
                    const double mipStart = ps2xHostSeconds();
                    static std::vector<uint32_t> s_levels; // window thread only
                    gs_hires::mipLevelsBelow(st.texture->rgba.data(), st.texture->width, st.texture->height, s_levels);
                    fillLevels(s_levels.data(), s_levels.size(), st.texture->width, st.texture->height, 1);
                    g_updateStats.mipmapMs += (ps2xHostSeconds() - mipStart) * 1000.0;
                    cached->mips = true;
                    ++g_updateStats.mipmaps;
                }
                const GLint filter = d.linearFilter ? GL_LINEAR : GL_NEAREST;
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, mip ? GL_LINEAR_MIPMAP_LINEAR : filter);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
                if (r.maxAniso > 1.0f)
                    glTexParameterf(GL_TEXTURE_2D, GL_TEXTURE_MAX_ANISOTROPY_EXT, mip ? r.maxAniso : 1.0f);
                const uint32_t wrapU = ctx.clamp & 3u, wrapV = (ctx.clamp >> 2) & 3u;
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrapU == 0u ? GL_REPEAT : GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrapV == 0u ? GL_REPEAT : GL_CLAMP_TO_EDGE);
                glUniform1i(r.uTexture, 0);
                glUniform2f(r.uTexSize, sizeU, sizeV);
                glUniform2f(r.uTexDims, static_cast<float>(d.textureWidth), static_cast<float>(d.textureHeight));
                glUniform2f(r.uSrcScale, srcScaleX, srcScaleY);
                glUniform1i(r.uFst, d.prim.fst ? 1 : 0);
                glUniform1i(r.uLinear, d.linearFilter ? 1 : 0);
                glUniform1i(r.uWrapU, wrapU == 0u ? 0 : 1);
                glUniform1i(r.uWrapV, wrapV == 0u ? 0 : 1);
                glUniform1i(r.uTfx, ctx.tex0.tfx);
                glUniform1i(r.uTcc, ctx.tex0.tcc);
            }
        }
        glUniform1i(r.uTexMode, texMode);
        glUniform1i(r.uMip, mip ? 1 : 0);
        bool nativeRead = false;
        {
            // A frame buffer copy read with bilinear filtering while shrinking it
            // (1.5 texels or more per pixel both ways: a lamp's visibility halved
            // 16 -> 8 -> 4 -> 2 -> 1) is sampled on the PS2's own grid, so the
            // halvings average as on the PS2 (shader uNative). PS2X_HIRES_NATIVE_REDUCE=0: off.
            static const bool s_nativeReduce = []()
            {
                const char *text = std::getenv("PS2X_HIRES_NATIVE_REDUCE");
                return !(text && text[0] == '0');
            }();
            bool native = false;
            nativeRead = false;
            if (s_nativeReduce && texMode == 2 && d.linearFilter)
            {
                const gs_hires::Prim &p0 = stream.prims[first];
                float x0 = 1e9f, x1 = -1e9f, y0 = 1e9f, y1 = -1e9f, u0 = 1e9f, u1 = -1e9f, v0 = 1e9f, v1 = -1e9f;
                for (uint32_t k = 0; k < p0.count && k < 3u; ++k)
                {
                    const gs_hires::Vertex &v = p0.v[k];
                    const float q = d.prim.fst ? 1.0f : (v.q != 0.0f ? v.q : 1.0f);
                    const float u = d.prim.fst ? v.s : v.s / q * static_cast<float>(d.textureWidth);
                    const float t = d.prim.fst ? v.t : v.t / q * static_cast<float>(d.textureHeight);
                    x0 = std::min(x0, v.x);
                    x1 = std::max(x1, v.x);
                    y0 = std::min(y0, v.y);
                    y1 = std::max(y1, v.y);
                    u0 = std::min(u0, u);
                    u1 = std::max(u1, u);
                    v0 = std::min(v0, t);
                    v1 = std::max(v1, t);
                }
                if (x1 > x0 && y1 > y0)
                    native = (u1 - u0) >= 1.5f * (x1 - x0) && (v1 - v0) >= 1.5f * (y1 - y0);
            }
            glUniform1i(r.uNative, native ? 1 : 0);
            nativeRead = native;
        }

        // Tests and masks.
        const uint64_t test = ctx.test;
        const bool ate = (test & 1u) != 0u;
        const uint32_t atst = static_cast<uint32_t>((test >> 1) & 7u);
        const uint32_t afail = static_cast<uint32_t>((test >> 12) & 3u);
        const bool zte = ((test >> 16) & 1u) != 0u;
        const uint32_t ztst = static_cast<uint32_t>((test >> 17) & 3u);
        glUniform1i(r.uAtst, ate ? static_cast<int>(atst) : 1);
        glUniform1f(r.uAref, static_cast<float>((test >> 4) & 0xFFu));

        glEnable(GL_DEPTH_TEST);
        static const GLenum kDepthFunc[4] = {GL_NEVER, GL_ALWAYS, GL_GEQUAL, GL_GREATER};
        glDepthFunc(zte ? kDepthFunc[ztst] : GL_ALWAYS);
        const bool zWrite = !ctx.zbuf.zmask && !(zte && ztst == 0u);
        {
            const bool z16 = (ctx.zbuf.psm & 0x0Fu) >= 2u;
            glUniform1f(r.uZQuant, !r.depth16 && zQuantOn() && z16 ? 65535.0f : 0.0f);
            glUniform1f(r.uZBias, r.depth16 && z16 && target.depth16 ? r.zBias16 : 0.0f);
        }
        const uint32_t fbmsk = ctx.frame.fbmsk;
        const bool rgb24 = ctx.frame.psm == GS_PSM_CT24;
        const GLboolean writeR = (fbmsk & 0xFFu) != 0xFFu, writeG = (fbmsk & 0xFF00u) != 0xFF00u,
                        writeB = (fbmsk & 0xFF0000u) != 0xFF0000u, writeA = !rgb24 && (fbmsk & 0xFF000000u) != 0xFF000000u;

        if (!setBlend(ctx.alpha, d.prim.abe))
            ++r.unsupportedBlends;

        // A test that drops failing pixels (AFAIL KEEP): averaged alpha would
        // thin cut-outs (fences, foliage) out with distance; keep the
        // full-size alpha there and smooth only the colour.
        glUniform1i(r.uAlphaBase, (mip && testNeeded && afail == 0u) ? 1 : 0);

        const auto drawPasses = [&]()
        {
            glBindVertexArray(r.vao);
            glBindBuffer(GL_ARRAY_BUFFER, r.vbo);
            glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(r.vertices.size() * sizeof(GlVertex)), r.vertices.data(),
                         GL_STREAM_DRAW);
            const GLsizei count = static_cast<GLsizei>(r.vertices.size());
            if (gpuCategoriesOn())
            {
                const uint64_t key = static_cast<uint64_t>(target.fbo) << 16 | static_cast<uint64_t>(texMode & 3) |
                                     (nativeRead ? 4u : 0u) | (d.prim.abe ? 8u : 0u) | (mip ? 16u : 0u) |
                                     (testNeeded ? 32u : 0u) | (hd ? 64u : 0u) | (zWrite ? 128u : 0u);
                if (key != r.currentCategory)
                {
                    endTargetQuery(r);
                    beginTargetQuery(r, key);
                    r.currentCategory = key;
                }
            }
            // Pixels that pass the alpha test (all of them without one).
            glColorMask(writeR, writeG, writeB, writeA);
            glDepthMask(zWrite ? GL_TRUE : GL_FALSE);
            glUniform1i(r.uAlphaPass, testNeeded ? 1 : 0);
            glDrawArrays(GL_TRIANGLES, 0, count);
            // Pixels that fail it, by AFAIL: frame only, Z only, or RGB only.
            if (testNeeded && afail != 0u)
            {
                glUniform1i(r.uAlphaPass, 2);
                if (afail == 1u)
                {
                    glColorMask(writeR, writeG, writeB, writeA);
                    glDepthMask(GL_FALSE);
                }
                else if (afail == 2u)
                {
                    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                    glDepthMask(zWrite ? GL_TRUE : GL_FALSE);
                }
                else
                {
                    glColorMask(writeR, writeG, writeB, ctx.frame.psm == GS_PSM_CT32 ? GL_FALSE : writeA);
                    glDepthMask(GL_FALSE);
                }
                glDrawArrays(GL_TRIANGLES, 0, count);
            }
        };

        if (!feedback)
        {
            drawPasses();
            if (target.fbo == r.snapshotFbo && !r.snapshotValid.empty())
            {
                // Drawn over: those snapshot regions are stale now.
                float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
                for (size_t k = first; k < last; ++k)
                    for (uint32_t vtx = 0; vtx < stream.prims[k].count; ++vtx)
                    {
                        x0 = std::min(x0, stream.prims[k].v[vtx].x);
                        y0 = std::min(y0, stream.prims[k].v[vtx].y);
                        x1 = std::max(x1, stream.prims[k].v[vtx].x);
                        y1 = std::max(y1, stream.prims[k].v[vtx].y);
                    }
                snapshotDrawn(r, target.fbo,
                              FeedbackRect{static_cast<int>(std::floor(x0)) - 1, static_cast<int>(std::floor(y0)) - 1,
                                           static_cast<int>(std::ceil(x1)) + 1, static_cast<int>(std::ceil(y1)) + 1});
            }
            return;
        }
        // Reads its own target. A primitive must see what earlier primitives
        // of the run drew where it samples (light visibility is averaged
        // down 16->8->4->2->1 pixels in place), so the region it samples is
        // copied first. A copy costs a whole GPU submission on macOS
        // (glBlitFramebuffer flushes the command buffer and waits): one per
        // primitive took the window to ~15 updates a second where many
        // lights shine. Primitives share one copy (of the regions they all
        // sample) until one samples where the group has drawn; earlier
        // groups are drawn before the next copy is taken.
        const auto bind = [&]()
        {
            bindDraw(r, GL_FRAMEBUFFER, target.fbo);
            glEnable(GL_SCISSOR_TEST);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, textureId);
            if (r.copyProgram != 0)
            {
                // The drawn copy changed these.
                glScissor(static_cast<GLint>(ctx.scissor.x0 * target.scale), static_cast<GLint>(ctx.scissor.y0 * target.scale),
                          static_cast<GLsizei>((ctx.scissor.x1 - ctx.scissor.x0 + 1u) * target.scale),
                          static_cast<GLsizei>((ctx.scissor.y1 - ctx.scissor.y0 + 1u) * target.scale));
                glEnable(GL_DEPTH_TEST);
                setBlend(ctx.alpha, d.prim.abe);
                glUseProgram(runProgram);
            }
        };
        using Rect = FeedbackRect;
        const auto readRect = [&](const gs_hires::Prim &p)
        {
            float u0 = 1e9f, v0 = 1e9f, u1 = -1e9f, v1 = -1e9f;
            for (uint32_t k = 0; k < p.count; ++k)
            {
                const float q = d.prim.fst ? 1.0f : (p.v[k].q != 0.0f ? p.v[k].q : 1.0f);
                const float u = d.prim.fst ? p.v[k].s : p.v[k].s / q * d.textureWidth;
                const float v = d.prim.fst ? p.v[k].t : p.v[k].t / q * d.textureHeight;
                u0 = std::min(u0, u);
                v0 = std::min(v0, v);
                u1 = std::max(u1, u);
                v1 = std::max(v1, v);
            }
            return Rect{static_cast<int>(std::floor(u0)) - 2, static_cast<int>(std::floor(v0)) - 2,
                        static_cast<int>(std::ceil(u1)) + 2, static_cast<int>(std::ceil(v1)) + 2};
        };
        const auto writeRect = [&](const gs_hires::Prim &p)
        {
            float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
            for (uint32_t k = 0; k < p.count; ++k)
            {
                x0 = std::min(x0, p.v[k].x);
                y0 = std::min(y0, p.v[k].y);
                x1 = std::max(x1, p.v[k].x);
                y1 = std::max(y1, p.v[k].y);
            }
            return Rect{static_cast<int>(std::floor(x0)) - 1, static_cast<int>(std::floor(y0)) - 1,
                        static_cast<int>(std::ceil(x1)) + 1, static_cast<int>(std::ceil(y1)) + 1};
        };
        const auto overlaps = [](const Rect &a, const Rect &b)
        {
            return a.x0 < b.x1 && b.x0 < a.x1 && a.y0 < b.y1 && b.y0 < a.y1;
        };
        std::vector<FeedbackRect> &written = r.feedbackWrites;
        static const bool s_feedbackStats = std::getenv("PS2X_HIRES_STATS") != nullptr;
        static const bool s_onePerPrim = []()
        {
            const char *text = std::getenv("PS2X_HIRES_FEEDBACK_GROUPS"); // 0: a copy per primitive (as before)
            return text && text[0] == '0';
        }();
        if (s_feedbackStats)
        {
            ++r.statFeedbackRuns;
            r.statFeedbackMaxRun = std::max<uint64_t>(r.statFeedbackMaxRun, last - first);
        }
        size_t i = first;
        while (i < last)
        {
            written.clear();
            Rect read{INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN};
            size_t j = i;
            for (; j < last; ++j)
            {
                const gs_hires::Prim &p = stream.prims[j];
                const Rect rr = readRect(p);
                bool conflict = false;
                for (const Rect &w : written)
                    if (overlaps(rr, w))
                    {
                        conflict = true;
                        break;
                    }
                if ((conflict || s_onePerPrim) && j > i)
                    break;
                written.push_back(writeRect(p));
                read = Rect{std::min(read.x0, rr.x0), std::min(read.y0, rr.y0), std::max(read.x1, rr.x1), std::max(read.y1, rr.y1)};
            }
            r.vertices.clear();
            for (size_t k = i; k < j; ++k)
                appendPrim(r.vertices, stream.prims[k], zScale);
            ++r.statFeedbackGroups;
            r.statFeedbackPrims += j - i;
            if (!r.vertices.empty())
            {
                if (snapshotHas(r, target, clampToSurface(target, read)))
                    ++r.statCopiesSkipped; // still as on the surface: no copy
                else
                    feedbackRefresh(r, target, read.x0, read.y0, read.x1, read.y1);
                bind();
                drawPasses();
                for (const Rect &w : written)
                    snapshotDrawn(r, target.fbo, w);
            }
            i = j;
        }
    }

    // PS2X_HIRES_PROBE=x,y,seconds[,count]: the GPU side of PS2X_PROBE. After
    // that many seconds, log the next count (default 60) draw runs with a
    // primitive over frame buffer pixel (x, y): the texture they use, the first
    // such primitive, and the scaled pixel before and after the run. Each
    // texture is saved once as hprobe_tex_<hash>_<w>x<h>.rgba (raw RGBA, alpha
    // as the GS keeps it) in the working directory. Diagnostic.
    void drawRun(Renderer &r, const gs_hires::Stream &stream, const gs_hires::State &st, size_t first, size_t last)
    {
        struct Probe
        {
            bool on = false;
            int x = 0, y = 0;
            double after = 0.0;
            unsigned count = 60u;
            int type = -1; // PS2X_HIRES_PROBE_TYPE=n: only runs of that primitive type
        };
        static const Probe s_probe = []()
        {
            Probe p;
            if (const char *text = std::getenv("PS2X_HIRES_PROBE"))
            {
                const int fields = std::sscanf(text, "%d,%d,%lf,%u", &p.x, &p.y, &p.after, &p.count);
                p.on = fields >= 3;
                if (fields < 4)
                    p.count = 60u;
            }
            if (const char *text = std::getenv("PS2X_HIRES_PROBE_TYPE"))
                p.type = std::atoi(text);
            return p;
        }();
        static unsigned s_probed = 0u;
        if (!s_probe.on || s_probed >= s_probe.count || ps2xHostSeconds() < s_probe.after ||
            (s_probe.type >= 0 && static_cast<int>(st.draw.prim.type) != s_probe.type))
        {
            drawRunInner(r, stream, st, first, last);
            return;
        }
        const float px = static_cast<float>(s_probe.x) + 0.5f, py = static_cast<float>(s_probe.y) + 0.5f;
        size_t hit = last;
        uint32_t hits = 0u;
        for (size_t i = first; i < last; ++i)
        {
            const gs_hires::Prim &p = stream.prims[i];
            bool covers = false;
            if (p.count >= 3u)
            {
                const auto edge = [&](const gs_hires::Vertex &a, const gs_hires::Vertex &b)
                { return (b.x - a.x) * (py - a.y) - (b.y - a.y) * (px - a.x); };
                const float e0 = edge(p.v[0], p.v[1]), e1 = edge(p.v[1], p.v[2]), e2 = edge(p.v[2], p.v[0]);
                covers = (e0 >= 0.0f && e1 >= 0.0f && e2 >= 0.0f) || (e0 <= 0.0f && e1 <= 0.0f && e2 <= 0.0f);
            }
            else if (p.count == 2u)
                covers = px >= std::min(p.v[0].x, p.v[1].x) && px <= std::max(p.v[0].x, p.v[1].x) &&
                         py >= std::min(p.v[0].y, p.v[1].y) && py <= std::max(p.v[0].y, p.v[1].y);
            if (covers)
            {
                if (hit == last)
                    hit = i;
                ++hits;
            }
        }
        if (hits == 0u)
        {
            drawRunInner(r, stream, st, first, last);
            return;
        }
        ++s_probed;
        const GSDrawState &d = st.draw;
        const GSContext &ctx = d.context;
        const auto readPixel = [&](uint8_t out[4])
        {
            out[0] = out[1] = out[2] = out[3] = 0u;
            auto it = r.surfaces.find(ctx.frame.fbp);
            if (it == r.surfaces.end() || it->second.fbo == 0)
                return;
            const Surface &s = it->second;
            GLint previous = 0;
            glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &previous);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s.fbo);
            glReadPixels(s_probe.x * s.scale + s.scale / 2, s_probe.y * s.scale + s.scale / 2, 1, 1, GL_RGBA,
                         GL_UNSIGNED_BYTE, out);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, static_cast<GLuint>(previous));
        };
        uint8_t before[4], after[4];
        readPixel(before);
        drawRunInner(r, stream, st, first, last);
        readPixel(after);
        const gs_hires::Texture *tex = st.texture.get();
        std::fprintf(stderr,
                     "[hprobe] t=%.2f type=%u tme=%u abe=%u fst=%u lin=%u fge=%u fb=%u/%02x msk=%08x z=%u/%02x/%s "
                     "tex=(tbp=%u tbw=%u psm=0x%x tw=%u th=%u tfx=%u tcc=%u cbp=%u) src=%d decoded=%s %ux%u hash=%016llx minA=%u "
                     "clamp=%llx alpha=%llx test=%llx prims=%zu covering=%u before=(%u,%u,%u,%u) after=(%u,%u,%u,%u)\n",
                     ps2xHostSeconds(), static_cast<unsigned>(d.prim.type), d.prim.tme ? 1u : 0u, d.prim.abe ? 1u : 0u,
                     d.prim.fst ? 1u : 0u, d.linearFilter ? 1u : 0u, d.prim.fge ? 1u : 0u, ctx.frame.fbp, ctx.frame.psm,
                     ctx.frame.fbmsk, ctx.zbuf.zbp, ctx.zbuf.psm, ctx.zbuf.zmask ? "ro" : "rw", ctx.tex0.tbp0, ctx.tex0.tbw,
                     ctx.tex0.psm, ctx.tex0.tw, ctx.tex0.th, ctx.tex0.tfx, ctx.tex0.tcc, ctx.tex0.cbp, st.sourceFbp,
                     tex ? "yes" : "no", tex ? tex->width : 0u, tex ? tex->height : 0u,
                     static_cast<unsigned long long>(tex ? tex->hash : 0u), tex ? tex->minAlpha : 0u,
                     static_cast<unsigned long long>(ctx.clamp), static_cast<unsigned long long>(ctx.alpha),
                     static_cast<unsigned long long>(ctx.test), last - first, hits, before[0], before[1], before[2], before[3],
                     after[0], after[1], after[2], after[3]);
        const gs_hires::Prim &p = stream.prims[hit];
        for (uint32_t k = 0; k < p.count && k < 3u; ++k)
            std::fprintf(stderr, "[hprobe]   v%u xy=(%.3f,%.3f) z=%.0f stq=(%.6g,%.6g,%.6g) rgba=(%u,%u,%u,%u) fog=%u\n", k,
                         p.v[k].x, p.v[k].y, p.v[k].z, p.v[k].s, p.v[k].t, p.v[k].q, p.v[k].r, p.v[k].g, p.v[k].b, p.v[k].a,
                         p.v[k].fog);
        static std::unordered_set<uint64_t> s_saved;
        if (tex && s_saved.size() < 32u && s_saved.insert(tex->hash).second)
        {
            char name[96];
            std::snprintf(name, sizeof(name), "hprobe_tex_%016llx_%ux%u.rgba", static_cast<unsigned long long>(tex->hash),
                          tex->width, tex->height);
            if (FILE *f = std::fopen(name, "wb"))
            {
                std::fwrite(tex->rgba.data(), sizeof(uint32_t), tex->rgba.size(), f);
                std::fclose(f);
            }
        }
    }

    void applyUpload(Renderer &r, const gs_hires::Upload &u)
    {
        Surface &target = surfaceFor(r, u.fbp, u.fbw);
        snapshotDrawn(r, target.fbo,
                      FeedbackRect{static_cast<int>(u.x), static_cast<int>(u.y), static_cast<int>(u.x + u.w), static_cast<int>(u.y + u.h)});
        std::vector<uint32_t> pixels(u.rgba.size());
        for (size_t i = 0; i < pixels.size(); ++i)
        {
            const uint32_t v = u.rgba[i];
            const uint32_t a = std::min<uint32_t>((v >> 24) * 2u, 255u); // stored as A/128
            pixels[i] = (v & 0x00FFFFFFu) | (a << 24);
        }
        glBindTexture(GL_TEXTURE_2D, r.uploadTexture);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, static_cast<GLsizei>(u.w), static_cast<GLsizei>(u.h), 0, GL_RGBA,
                     GL_UNSIGNED_BYTE, pixels.data());
        ++g_updateStats.frameUploads;
        g_updateStats.frameUploadBytes += static_cast<uint64_t>(u.w) * u.h * 4u;
        const GLint sc = target.scale;
        if (r.copyProgram != 0)
        {
            // Drawn, not blitted: on macOS a blit commits the command buffer and
            // waits for the GPU, which then sits idle while the rest of the frame
            // is built (the train yard uploads twice a frame). Each target pixel
            // takes the uploaded pixel it lies in (nearest, as the blit did); the
            // next draw run sets its own program, blending and depth state.
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            bindDraw(r, GL_FRAMEBUFFER, target.fbo);
            glViewport(0, 0, static_cast<GLsizei>(target.width * sc), static_cast<GLsizei>(target.height * sc));
            glEnable(GL_SCISSOR_TEST);
            glScissor(static_cast<GLint>(u.x) * sc, static_cast<GLint>(u.y) * sc, static_cast<GLsizei>(u.w) * sc,
                      static_cast<GLsizei>(u.h) * sc);
            glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
            glDisable(GL_BLEND);
            glDisable(GL_DEPTH_TEST);
            glUseProgram(r.copyProgram);
            glUniform1i(r.copySource, 0);
            glUniform2i(r.copyOffset, static_cast<GLint>(u.x) * sc, static_cast<GLint>(u.y) * sc);
            glUniform1i(r.copyDivide, sc);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D, r.uploadTexture);
            glBindVertexArray(r.copyVao);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            return;
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER, r.uploadFbo);
        glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, r.uploadTexture, 0);
        bindDraw(r, GL_DRAW_FRAMEBUFFER, target.fbo);
        glDisable(GL_SCISSOR_TEST);
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        const GLint s = target.scale;
        glBlitFramebuffer(0, 0, static_cast<GLint>(u.w), static_cast<GLint>(u.h),
                          static_cast<GLint>(u.x) * s, static_cast<GLint>(u.y) * s,
                          static_cast<GLint>(u.x + u.w) * s, static_cast<GLint>(u.y + u.h) * s,
                          GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        bindDraw(r, GL_DRAW_FRAMEBUFFER, 0);
    }
}

namespace
{
    // PS2X_HIRES_DUMP=seconds: once, after the redraw at that time, write every
    // scaled frame buffer and up to 8 decoded textures as PPM files
    // (hires_fbp<N>.ppm, hires_tex<id>.ppm) in the working directory.
    void writePpm(const char *name, const std::vector<uint8_t> &rgba, int w, int h, bool flip)
    {
        if (FILE *f = std::fopen(name, "wb"))
        {
            std::fprintf(f, "P6\n%d %d\n255\n", w, h);
            for (int y = 0; y < h; ++y)
            {
                const int row = flip ? h - 1 - y : y;
                for (int x = 0; x < w; ++x)
                    std::fwrite(&rgba[(static_cast<size_t>(row) * w + x) * 4u], 1, 3, f);
            }
            std::fclose(f);
        }
    }

    void dumpIfDue(Renderer &r, const gs_hires::Stream &stream)
    {
        static const double s_at = []()
        {
            const char *text = std::getenv("PS2X_HIRES_DUMP");
            return text ? std::strtod(text, nullptr) : -1.0;
        }();
        static bool s_done = false;
        if (s_at < 0.0 || s_done || ps2xHostSeconds() < s_at)
            return;
        s_done = true;
        for (auto &entry : r.surfaces)
        {
            const Surface &s = entry.second;
            const int w = static_cast<int>(s.width * s.scale), h = static_cast<int>(s.height * s.scale);
            std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 4u);
            glBindTexture(GL_TEXTURE_2D, s.color);
            glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, pixels.data());
            char name[64];
            std::snprintf(name, sizeof(name), "hires_fbp%u.ppm", entry.first);
            writePpm(name, pixels, w, h, false);
            std::fprintf(stderr, "[hires] wrote %s (%dx%d)\n", name, w, h);
        }
        int written = 0;
        for (const gs_hires::State &st : stream.states)
        {
            if (!st.texture || written >= 8)
                continue;
            const gs_hires::Texture &t = *st.texture;
            std::vector<uint8_t> pixels(t.rgba.size() * 4u);
            std::memcpy(pixels.data(), t.rgba.data(), pixels.size());
            char name[64];
            std::snprintf(name, sizeof(name), "hires_tex%llu.ppm", static_cast<unsigned long long>(t.id));
            writePpm(name, pixels, static_cast<int>(t.width), static_cast<int>(t.height), false);
            std::fprintf(stderr, "[hires] wrote %s (%ux%u, tbp %u psm 0x%x)\n", name, t.width, t.height,
                         st.draw.context.tex0.tbp0, st.draw.context.tex0.psm);
            ++written;
        }
        size_t textured = 0, fromFrames = 0;
        for (const gs_hires::State &st : stream.states)
        {
            textured += st.draw.prim.tme ? 1u : 0u;
            fromFrames += st.sourceFbp >= 0 ? 1u : 0u;
        }
        std::fprintf(stderr, "[hires] stream: %zu states (%zu textured, %zu from frame buffers), %zu prims, %zu uploads\n",
                     stream.states.size(), textured, fromFrames, stream.prims.size(), stream.uploads.size());
    }

    // Widescreen (ps2xWidescreenShown(): the game draws a 16:9 view into its
    // 4:3-sized frame buffer and the window shows it at 16:9, each PS2 pixel a
    // third wider). Flat 2D draws were laid out for 4:3 and would come out a
    // third too wide, so before a batch is drawn they are pulled in
    // horizontally by 3/4, which gives them back their shape:
    //  - the HUD, flat draws into a buffer the game displays: the draws are
    //    grouped into elements (boxes that touch: a text box with its letters
    //    and button icons, the radar with its blips); an element near the left
    //    or right edge keeps to that edge, a small one in the middle (a marker
    //    over someone) shrinks about its own centre, a larger one (text,
    //    subtitles) toward the middle of the screen;
    //  - textured flat draws into the 3D scene's buffer (light glows) shrink
    //    about their own centre.
    // Left alone: full-screen layers (copies, fades, the vignette), other
    // buffers (shadows, effect targets) and, in the scene's buffer, draws
    // without a picture of their own or that read a frame buffer. Manhunt
    // measures how much of each lamp is visible inside the scene's buffer:
    // a small untextured square over the lamp, a copy of the lamp's 16x16
    // pixels into a spare corner (x 486-502 or 10-26), halvings down to one
    // pixel, and that pixel stretched over the glow's box sets how bright the
    // glow is. Those all work in the buffer's own pixels; squeezed, they read
    // the wrong pixels and lamps hidden behind something glowed. A HUD draw
    // that reads its own buffer is squeezed only if it reads the pixels under
    // itself (then it reads the squeezed area); one that copies from
    // elsewhere in the buffer is left alone.
    constexpr float kWideSqueeze = 0.75f;

    bool isFlat2D(const gs_hires::State &st)
    {
        const uint32_t ztst = static_cast<uint32_t>((st.draw.context.test >> 17) & 3u);
        const bool zte = (st.draw.context.test >> 16) & 1u;
        return !zte || ztst == 1u; // depth test off or ALWAYS
    }

    // Where a draw that samples a frame buffer reads, in that buffer's pixels.
    bool sourceBox(const gs_hires::Prim &p, const gs_hires::State &st, float &u0, float &u1, float &v0, float &v1)
    {
        const int count = std::min<int>(p.count, 3);
        u0 = v0 = 1e9f;
        u1 = v1 = -1e9f;
        for (int k = 0; k < count; ++k)
        {
            const gs_hires::Vertex &v = p.v[k];
            float u = v.s, w = v.t;
            if (!st.draw.prim.fst)
            {
                if (v.q == 0.0f || st.draw.textureWidth == 0u || st.draw.textureHeight == 0u)
                    return false;
                u = v.s / v.q * static_cast<float>(st.draw.textureWidth);
                w = v.t / v.q * static_cast<float>(st.draw.textureHeight);
            }
            u0 = std::min(u0, u);
            u1 = std::max(u1, u);
            v0 = std::min(v0, w);
            v1 = std::max(v1, w);
        }
        return count > 0;
    }

    // Two triangles of one quad (a glow is a fan of two): the same state and a
    // shared edge (two corners at exactly the same place).
    bool sameQuad(const gs_hires::Prim &a, const gs_hires::Prim &b)
    {
        if (a.state != b.state || a.count < 3u || b.count < 3u)
            return false;
        int shared = 0;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                if (a.v[i].x == b.v[j].x && a.v[i].y == b.v[j].y)
                {
                    ++shared;
                    break;
                }
        return shared >= 2;
    }

    void squeezePrim(gs_hires::Stream &stream, size_t index, float anchor, bool readsUnderItself)
    {
        gs_hires::Prim &p = stream.prims[index];
        const gs_hires::State &st = stream.states[p.state];
        const int count = std::min<int>(p.count, 3);
        for (int k = 0; k < count; ++k)
        {
            gs_hires::Vertex &v = p.v[k];
            v.x = anchor + (v.x - anchor) * kWideSqueeze;
            if (!readsUnderItself)
                continue;
            if (st.draw.prim.fst)
                v.s = anchor + (v.s - anchor) * kWideSqueeze;
            else if (v.q != 0.0f && st.draw.textureWidth != 0u)
            {
                const float width = static_cast<float>(st.draw.textureWidth);
                const float u = v.s / v.q * width;
                v.s = (anchor + (u - anchor) * kWideSqueeze) / width * v.q;
            }
        }
    }

    // Frames in a row with a 2D layout and no 3D before the window shows 4:3
    // (PS2X_FLAT_SCREEN_FRAMES, default 4; 0: never).
    uint32_t flatScreenFrames()
    {
        static const uint32_t s_frames = []()
        {
            const char *text = std::getenv("PS2X_FLAT_SCREEN_FRAMES");
            return text ? static_cast<uint32_t>(std::max(0, std::atoi(text))) : 4u;
        }();
        return s_frames;
    }

    void widenFlatDraws(Renderer &r, gs_hires::Stream &stream)
    {
        for (const gs_hires::Display &d : stream.displays)
            if (std::find(r.displayedFbps.begin(), r.displayedFbps.end(), d.fbp) == r.displayedFbps.end())
                r.displayedFbps.push_back(d.fbp);
        const size_t n = stream.prims.size();
        // Per primitive: has its frame drawn 3D (depth-tested triangles) by then?
        // Manhunt draws the world first, the copy to the shown buffer and the HUD
        // after it; a frame's start may lie in an earlier pass.
        std::vector<uint8_t> in3DFrame(n, 0u);
        {
            size_t display = 0;
            for (size_t i = 0; i <= n; ++i)
            {
                while (display < stream.displays.size() && stream.displays[display].beforePrim <= i)
                {
                    if (display == 0 || stream.displays[display].beforePrim != stream.displays[display - 1].beforePrim)
                    {
                        // A frame ends. 3D: widescreen at once. A 2D layout (text,
                        // pictures: a menu, title card, loading screen) a few frames
                        // in a row: 4:3. Neither (TV static, grain, a black frame):
                        // keep the mode, so static inside a cutscene stays wide and
                        // after a title card stays 4:3.
                        if (r.frameHas3D)
                        {
                            r.flatMode = false;
                            r.layoutFrames = 0;
                        }
                        else if (r.frameHasLayout)
                        {
                            ++r.layoutFrames;
                            if (r.layoutFrames >= flatScreenFrames())
                                r.flatMode = true;
                        }
                        r.frameHas3D = false;
                        r.frameHasLayout = false;
                    }
                    ++display;
                }
                if (i == n)
                    break;
                const gs_hires::Prim &p = stream.prims[i];
                const gs_hires::State &st = stream.states[p.state];
                if (!isFlat2D(st) && p.count == 3u && p.type != GS_PRIM_SPRITE)
                {
                    r.sceneFbp = st.draw.context.frame.fbp; // depth-tested triangles: the 3D scene
                    r.frameHas3D = true;
                }
                else if (p.count >= 2u && isFlat2D(st))
                {
                    // A textured 2D piece smaller than the screen: part of a layout.
                    // A full-screen opaque one (a background, TV static, a clear)
                    // covers what the frame drew before it: subtitles under the
                    // static of a camcorder cut must not count.
                    float x0 = p.v[0].x, x1 = p.v[0].x, y0 = p.v[0].y, y1 = p.v[0].y;
                    for (uint32_t k = 1; k < std::min<uint32_t>(p.count, 3u); ++k)
                    {
                        x0 = std::min(x0, p.v[k].x);
                        x1 = std::max(x1, p.v[k].x);
                        y0 = std::min(y0, p.v[k].y);
                        y1 = std::max(y1, p.v[k].y);
                    }
                    const float width = static_cast<float>(std::max<uint32_t>(1u, st.draw.context.frame.fbw) * 64u);
                    const float height = static_cast<float>(ps2xShownHeight());
                    const bool fullScreen = x1 - x0 >= 0.9f * width && y1 - y0 >= 0.9f * height;
                    if (fullScreen && !st.draw.prim.abe)
                        r.frameHasLayout = false;
                    else if (!fullScreen && st.draw.prim.tme &&
                             static_cast<uint64_t>(st.draw.textureWidth) * st.draw.textureHeight > 32u * 32u)
                        r.frameHasLayout = true; // (a 32x32 texture or smaller: TV static, drawn as
                                                 // hundreds of small blended triangles, not a layout)
                }
                in3DFrame[i] = r.frameHas3D ? 1u : 0u;
            }
        }

        // The flat draws into a displayed buffer (the HUD) or the scene's buffer.
        struct Flat
        {
            size_t prim;
            size_t frame;     // display changes before it in this stream: elements group within a frame
            uint32_t fbp;
            bool hud;
            bool underItself; // reads the pixels under itself
            float width;      // of the frame buffer
            float x0, x1, y0, y1;
            size_t group;
        };
        std::vector<Flat> flats;
        size_t frame = 0;
        for (size_t i = 0; i < n; ++i)
        {
            while (frame < stream.displays.size() && stream.displays[frame].beforePrim <= i)
                ++frame;
            const gs_hires::Prim &p = stream.prims[i];
            if (p.count < 2u || p.type == GS_PRIM_POINT || !in3DFrame[i])
                continue; // (no 3D in its frame so far: a flat screen, left as the PS2 draws it)
            const gs_hires::State &st = stream.states[p.state];
            if (!isFlat2D(st))
                continue;
            const uint32_t fbp = st.draw.context.frame.fbp;
            const bool hud = std::find(r.displayedFbps.begin(), r.displayedFbps.end(), fbp) != r.displayedFbps.end();
            if (!hud && !(r.sceneFbp >= 0 && fbp == static_cast<uint32_t>(r.sceneFbp)))
                continue; // shadows, effect targets
            const float width = static_cast<float>(std::max<uint32_t>(1u, st.draw.context.frame.fbw) * 64u);
            if (!hud && (!st.draw.prim.tme || st.sourceFbp >= 0))
                continue; // the scene: only pictures (glows), not the lamps' visibility test
            float x0 = p.v[0].x, x1 = p.v[0].x, y0 = p.v[0].y, y1 = p.v[0].y;
            for (int k = 1; k < std::min<int>(p.count, 3); ++k)
            {
                x0 = std::min(x0, p.v[k].x);
                x1 = std::max(x1, p.v[k].x);
                y0 = std::min(y0, p.v[k].y);
                y1 = std::max(y1, p.v[k].y);
            }
            const float height = static_cast<float>(
                std::min<uint32_t>(st.draw.context.scissor.y1 - st.draw.context.scissor.y0 + 1u, ps2xShownHeight()));
            if (x1 - x0 >= 0.9f * width || y1 - y0 >= 0.9f * height || x1 < -0.25f * width || x0 > 1.25f * width)
                continue; // a full-screen layer or a piece of one (a clear in strips), or off the screen
            if (!hud && y1 - y0 <= 2.5f)
                continue; // the scene: lines (the camcorder's noise), stretched like the picture
            bool underItself = false;
            if (st.sourceFbp >= 0 && static_cast<uint32_t>(st.sourceFbp) == fbp)
            {
                float u0, u1, v0, v1;
                const float tolerance = std::max(2.0f, 0.05f * std::max(x1 - x0, y1 - y0));
                underItself = sourceBox(p, st, u0, u1, v0, v1) && std::fabs(u0 - x0) <= tolerance &&
                              std::fabs(u1 - x1) <= tolerance && std::fabs(v0 - y0) <= tolerance &&
                              std::fabs(v1 - y1) <= tolerance;
                if (!underItself)
                    continue; // a copy from elsewhere in the buffer
            }
            flats.push_back({i, frame, fbp, hud, underItself, width, x0, x1, y0, y1, flats.size()});
        }
        if (flats.empty())
            return;

        // Elements: draws of one frame into the same buffer whose boxes touch
        // (within a couple of pixels across, a few up and down: a slider's - and
        // + just above its bar, lines of a list) form one group (swept in x
        // order, frame by frame: a window pass behind by many frames compared
        // every frame's pieces with every other's, which grew with the square of
        // the backlog until the picture froze).
        const auto root = [&](size_t a)
        {
            while (flats[a].group != a)
                a = flats[a].group = flats[flats[a].group].group;
            return a;
        };
        constexpr float kTouch = 2.0f, kTouchY = 10.0f;
        const auto touch = [&](const Flat &A, const Flat &B)
        {
            return A.frame == B.frame && A.fbp == B.fbp && B.x0 - kTouch <= A.x1 && A.x0 - kTouch <= B.x1 &&
                   A.y0 - kTouchY <= B.y1 && B.y0 - kTouchY <= A.y1;
        };
        const auto join = [&](size_t a, size_t b)
        {
            const size_t ra = root(a), rb = root(b);
            if (ra != rb)
                flats[rb].group = ra;
        };
        r.statWideFlats += flats.size();
        // The scene: each glow on its own (its own visibility box), the two
        // triangles of a quad together, letters (the camcorder's text: small
        // pieces of one state) together. Those are drawn one after the other,
        // so only neighbours in drawing order are compared (linear, however
        // many glows or particles a frame has).
        size_t previousScene = SIZE_MAX;
        for (size_t a = 0; a < flats.size(); ++a)
        {
            if (flats[a].hud)
                continue;
            if (previousScene != SIZE_MAX)
            {
                ++r.statWideChecks;
                const Flat &A = flats[previousScene], &B = flats[a];
                if (touch(A, B) &&
                    (sameQuad(stream.prims[A.prim], stream.prims[B.prim]) ||
                     (stream.prims[A.prim].state == stream.prims[B.prim].state && A.x1 - A.x0 < 24.0f && B.x1 - B.x0 < 24.0f)))
                    join(previousScene, a);
            }
            previousScene = a;
        }
        // The HUD: every pair of a frame whose boxes touch, swept in x order.
        std::vector<size_t> order;
        for (size_t a = 0; a < flats.size(); ++a)
            if (flats[a].hud)
                order.push_back(a);
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b)
                  { return flats[a].frame != flats[b].frame ? flats[a].frame < flats[b].frame : flats[a].x0 < flats[b].x0; });
        for (size_t oa = 0; oa < order.size(); ++oa)
        {
            const Flat &A = flats[order[oa]];
            for (size_t ob = oa + 1; ob < order.size(); ++ob)
            {
                ++r.statWideChecks;
                const Flat &B = flats[order[ob]];
                if (B.frame != A.frame || B.x0 - kTouch > A.x1)
                    break; // sorted by frame, then x0: no later box reaches A
                if (touch(A, B))
                    join(order[oa], order[ob]);
            }
        }
        struct Box
        {
            float x0 = 1e9f, x1 = -1e9f;
        };
        std::unordered_map<size_t, Box> boxes;
        for (size_t a = 0; a < flats.size(); ++a)
        {
            Box &b = boxes[root(a)];
            b.x0 = std::min(b.x0, flats[a].x0);
            b.x1 = std::max(b.x1, flats[a].x1);
        }
        // PS2X_WIDE_TRACE="seconds,seconds,...": at each time describe the flat
        // draws of the next 3 batches.
        static std::vector<double> s_traceAt = []()
        {
            std::vector<double> at;
            const char *text = std::getenv("PS2X_WIDE_TRACE");
            while (text && *text)
            {
                char *end = nullptr;
                const double value = std::strtod(text, &end);
                if (end == text)
                    break;
                at.push_back(value);
                text = (*end == ',') ? end + 1 : end;
            }
            return at;
        }();
        static int s_traceLeft = 0;
        if (!s_traceAt.empty() && ps2xHostSeconds() >= s_traceAt.front())
        {
            s_traceAt.erase(s_traceAt.begin());
            s_traceLeft = 3;
        }
        const bool trace = s_traceLeft > 0;
        if (trace)
        {
            --s_traceLeft;
            std::fprintf(stderr, "[wide] t=%.2f\n", ps2xHostSeconds());
            std::fprintf(stderr, "[wide] batch: %zu prims, %zu flat, displayed", n, flats.size());
            for (uint32_t fbp : r.displayedFbps)
                std::fprintf(stderr, " %u", fbp);
            std::fprintf(stderr, ", scene %lld\n", static_cast<long long>(r.sceneFbp));
            for (size_t a = 0; a < flats.size(); ++a)
            {
                const Flat &f = flats[a];
                const Box &b = boxes[root(a)];
                const gs_hires::Prim &p = stream.prims[f.prim];
                const gs_hires::State &st = stream.states[p.state];
                std::fprintf(stderr,
                             "[wide] prim %zu st %u fb %u %s type %u tme %u tex %u/%02x src %d abe %u alpha %llx box %.1f-%.1f,%.1f-%.1f "
                             "rgba %u,%u,%u,%u group %zu %.1f-%.1f\n",
                             f.prim, p.state, f.fbp, f.hud ? "hud" : "scene", static_cast<unsigned>(p.type),
                             st.draw.prim.tme ? 1u : 0u, st.draw.context.tex0.tbp0, st.draw.context.tex0.psm, st.sourceFbp,
                             st.draw.prim.abe ? 1u : 0u, static_cast<unsigned long long>(st.draw.context.alpha), f.x0, f.x1,
                             f.y0, f.y1, p.v[0].r, p.v[0].g, p.v[0].b, p.v[0].a, root(a), b.x0, b.x1);
            }
        }
        for (size_t a = 0; a < flats.size(); ++a)
        {
            const Flat &f = flats[a];
            const Box &b = boxes[root(a)];
            if (b.x1 - b.x0 >= 0.9f * f.width)
                continue; // a full-screen layer drawn in pieces (a clear, a copy in strips)
            float anchor = 0.5f * (b.x0 + b.x1); // scene: about its own centre
            if (f.hud)
            {
                if (b.x1 <= 0.4f * f.width)
                    anchor = 0.0f; // keeps to the left edge
                else if (b.x0 >= 0.6f * f.width)
                    anchor = f.width; // keeps to the right edge
                else if (b.x1 - b.x0 >= 0.15f * f.width)
                    anchor = 0.5f * f.width; // text and the like: toward the middle
                // else a small marker in the middle: stays where it is
            }
            squeezePrim(stream, f.prim, anchor, f.underItself);
        }
    }
}

namespace gs_hires_gl
{
    bool update()
    {
        if (gs_hires::scale() == 0)
            return false;
        Renderer &r = renderer();
        r.hdBudget = 8 << 20;
        const double start = ps2xHostSeconds();
        g_updateStats = gs_hires_gl::UpdateStats{};
        if (!r.tried)
        {
            r.tried = true;
            r.ready = initRenderer(r);
            if (!r.ready)
                std::fprintf(stderr, "[hires] GPU redraw unavailable; showing the normal picture\n");
        }
        if (!r.ready)
            return false;
        ++r.updates;
        {
            // PS2X_HIRES_STATS=1: every 2 s, the self-reading draws (primitives
            // and the copies they needed).
            static const bool s_stats = std::getenv("PS2X_HIRES_STATS") != nullptr;
            static double s_last = 0.0;
            if (s_stats)
                if (const double now = ps2xHostSeconds(); now - s_last >= 2.0)
                {
                    s_last = now;
                    // (Scrapyard: ~20-60 runs a frame of 2-3 primitives, at most 8;
                    // ordering a run's primitives by dependency saves no copy.)
                    std::fprintf(stderr, "[hires] self-reading primitives %llu, groups %llu (copies skipped %llu) (%llu runs, longest %llu), copies %.1f ms (%s)\n",
                                 static_cast<unsigned long long>(r.statFeedbackPrims),
                                 static_cast<unsigned long long>(r.statFeedbackGroups),
                                 static_cast<unsigned long long>(r.statCopiesSkipped),
                                 static_cast<unsigned long long>(r.statFeedbackRuns),
                                 static_cast<unsigned long long>(r.statFeedbackMaxRun), r.statCopySeconds * 1000.0,
                                 r.copyProgram != 0 ? "drawn" : "blits");
                    std::fprintf(stderr, "[hires] widescreen: %.1f ms, %llu flat pieces, %llu pair checks\n", r.statWideSeconds * 1000.0,
                                 static_cast<unsigned long long>(r.statWideFlats), static_cast<unsigned long long>(r.statWideChecks));
                    std::fprintf(stderr, "[hires] redraw: %llu passes, %llu display changes (%llu at new primitives, %llu new buffers), %llu prims in %llu draws, %.1f ms (longest pass %.1f ms)\n",
                                 static_cast<unsigned long long>(r.statPasses), static_cast<unsigned long long>(r.statFrames),
                                 static_cast<unsigned long long>(r.statFlipGroups), static_cast<unsigned long long>(r.statBufferChanges),
                                 static_cast<unsigned long long>(r.statPrims), static_cast<unsigned long long>(r.statRuns),
                                 r.statPassSeconds * 1000.0, r.statPassMax * 1000.0);
                    std::fprintf(stderr, "[hires] gpu: %.1f ms over %llu timed passes (longest %.1f ms), %llu target switches\n",
                                 r.statGpuMs, static_cast<unsigned long long>(r.statGpuPasses), r.statGpuMaxMs,
                                 static_cast<unsigned long long>(r.statTargetSwitches));
                    if (gpuTargetsOn() && !r.targetGpu.empty())
                    {
                        std::vector<std::pair<uint64_t, std::pair<double, uint32_t>>> rows(r.targetGpu.begin(), r.targetGpu.end());
                        std::sort(rows.begin(), rows.end(), [](const auto &a, const auto &b) { return a.second.first > b.second.first; });
                        double total = 0.0;
                        for (const auto &row : rows)
                            total += row.second.first;
                        std::string text;
                        for (size_t k = 0; k < rows.size() && k < (gpuCategoriesOn() ? 14u : 8u); ++k)
                        {
                            const uint64_t key = rows[k].first;
                            const GLuint fbo = gpuCategoriesOn() ? static_cast<GLuint>(key >> 16) : static_cast<GLuint>(key);
                            std::string name = "fbo " + std::to_string(fbo);
                            for (const auto &[fbp, surface] : r.surfaces)
                                if (surface.fbo == fbo)
                                    name = "fbp " + std::to_string(fbp) + " " + std::to_string(surface.width * surface.scale) + "x" +
                                           std::to_string(surface.height * surface.scale);
                            if (gpuCategoriesOn())
                            {
                                const uint32_t bits = static_cast<uint32_t>(key & 0xFFFFu);
                                if (bits == 0xFFFFu)
                                    name += " [after a switch]";
                                else
                                    name += std::string(" [") + ((bits & 3u) == 0u ? "untextured" : (bits & 3u) == 1u ? "texture" : "frame read") +
                                            ((bits & 4u) ? " native" : "") + ((bits & 8u) ? " blend" : "") + ((bits & 16u) ? " mip" : "") +
                                            ((bits & 32u) ? " atest" : "") + ((bits & 64u) ? " pack" : "") + ((bits & 128u) ? " zwrite" : "") + "]";
                            }
                            char part[160];
                            std::snprintf(part, sizeof(part), "%s%s: %.0f ms in %u passes", k ? "; " : "", name.c_str(),
                                          rows[k].second.first, rows[k].second.second);
                            text += part;
                        }
                        std::fprintf(stderr, "[hires] gpu by target (%.0f ms in all): %s\n", total, text.c_str());
                        r.targetGpu.clear();
                    }
                    r.statTargetSwitches = 0;
                    r.statGpuMs = r.statGpuMaxMs = 0.0;
                    r.statGpuPasses = 0;
                    r.statPasses = r.statFrames = r.statPrims = r.statRuns = r.statFlipGroups = r.statBufferChanges = 0;
                    r.statPassSeconds = r.statPassMax = 0.0;
                    r.statCopySeconds = 0.0;
                    r.statCopiesSkipped = 0;
                    r.statWideSeconds = 0.0;
                    r.statWideFlats = r.statWideChecks = 0;
                    r.statFeedbackPrims = r.statFeedbackGroups = 0;
                    r.statFeedbackRuns = r.statFeedbackMaxRun = 0;
                }
        }
        // Pictures decoded ahead go on the GPU in what is left of ~8 ms from the start of this update.
        constexpr double kAheadSeconds = 0.008;
        std::unique_ptr<gs_hires::Stream> stream = gs_hires::recorder().take();
        if (!stream)
        {
            putPicturesAhead(r, start + kAheadSeconds);
            return true;
        }
        {
            static const double s_traceAt = []()
            {
                const char *text = std::getenv("PS2X_HIRES_PASS_TRACE");
                return text ? std::strtod(text, nullptr) : -1.0;
            }();
            static bool s_traced = false;
            r.tracePass = !s_traced && s_traceAt >= 0.0 && ps2xHostSeconds() >= s_traceAt && !stream->prims.empty();
            if (r.tracePass)
            {
                s_traced = true;
                r.passTrace.clear();
                r.lastDrawFbo = 0xFFFFFFFFu; // the first target counts too
            }
        }
        {
            // PS2X_HIRES_TEST_DELAY_MS=N (tests): N ms of extra redraw time per
            // frame in the pass, like a scene the GPU redraw cannot keep up with.
            static const int s_delayMs = []()
            {
                const char *text = std::getenv("PS2X_HIRES_TEST_DELAY_MS");
                return text ? std::max(0, std::atoi(text)) : 0;
            }();
            int frames = 0;
            for (size_t k = 0; k < stream->displays.size(); ++k)
                if (k == 0 || stream->displays[k].beforePrim != stream->displays[k - 1].beforePrim)
                    ++frames;
            if (s_delayMs > 0 && frames > 0)
                std::this_thread::sleep_for(std::chrono::milliseconds(s_delayMs * frames));
        }
        if (ps2xWidescreenShown())
        {
            const double wideStart = ps2xHostSeconds();
            const uint64_t piecesBefore = r.statWideFlats;
            widenFlatDraws(r, *stream);
            const double wideSeconds = ps2xHostSeconds() - wideStart;
            r.statWideSeconds += wideSeconds;
            g_updateStats.wideMs = wideSeconds * 1000.0;
            g_updateStats.widePieces = static_cast<uint32_t>(r.statWideFlats - piecesBefore);
        }

        // Keep the window's GL state as raylib left it.
        GLint viewport[4];
        glGetIntegerv(GL_VIEWPORT, viewport);
        GLint program = 0, vao = 0, texture = 0, activeTexture = 0, framebuffer = 0;
        glGetIntegerv(GL_CURRENT_PROGRAM, &program);
        glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vao);
        glGetIntegerv(GL_ACTIVE_TEXTURE, &activeTexture);
        glActiveTexture(GL_TEXTURE0);
        glGetIntegerv(GL_TEXTURE_BINDING_2D, &texture);
        glGetIntegerv(GL_FRAMEBUFFER_BINDING, &framebuffer);
        const GLboolean blend = glIsEnabled(GL_BLEND), depth = glIsEnabled(GL_DEPTH_TEST), scissor = glIsEnabled(GL_SCISSOR_TEST),
                        cull = glIsEnabled(GL_CULL_FACE), depthClamp = glIsEnabled(GL_DEPTH_CLAMP);
        glDisable(GL_CULL_FACE); // the GS draws both windings (raylib culls back faces)
        // Depths shifted for a 16-bit buffer (uZBias) may leave 0..1 at the far
        // end: clamp them there instead of clipping the primitive.
        glEnable(GL_DEPTH_CLAMP);
        GLint blendSrcRgb, blendDstRgb, blendSrcA, blendDstA, blendEqRgb, blendEqA;
        glGetIntegerv(GL_BLEND_SRC_RGB, &blendSrcRgb);
        glGetIntegerv(GL_BLEND_DST_RGB, &blendDstRgb);
        glGetIntegerv(GL_BLEND_SRC_ALPHA, &blendSrcA);
        glGetIntegerv(GL_BLEND_DST_ALPHA, &blendDstA);
        glGetIntegerv(GL_BLEND_EQUATION_RGB, &blendEqRgb);
        glGetIntegerv(GL_BLEND_EQUATION_ALPHA, &blendEqA);
        glProvokingVertex(GL_LAST_VERTEX_CONVENTION);

        static const bool s_gpuTimes = std::getenv("PS2X_HIRES_STATS") != nullptr && !gpuTargetsOn();
        if (gpuTargetsOn())
        {
            collectTargetQueries(r);
            if (r.lastDrawFbo != 0xFFFFFFFFu)
                beginTargetQuery(r, r.lastDrawFbo); // the target bound from the last update
        }
        int gpuQuery = -1;
        if (s_gpuTimes)
        {
            if (r.gpuQueries[0] == 0)
                glGenQueries(4, r.gpuQueries);
            for (int k = 0; k < 4; ++k)
            {
                // Collect finished results.
                if (!r.gpuQueryBusy[k])
                    continue;
                GLuint available = 0;
                glGetQueryObjectuiv(r.gpuQueries[k], GL_QUERY_RESULT_AVAILABLE, &available);
                if (!available)
                    continue;
                GLuint64 ns = 0;
                glGetQueryObjectui64v(r.gpuQueries[k], GL_QUERY_RESULT, &ns);
                r.gpuQueryBusy[k] = false;
                const double ms = static_cast<double>(ns) / 1e6;
                r.statGpuMs += ms;
                r.statGpuMaxMs = std::max(r.statGpuMaxMs, ms);
                ++r.statGpuPasses;
            }
            if (!r.gpuQueryBusy[r.gpuQueryNext])
            {
                gpuQuery = r.gpuQueryNext;
                r.gpuQueryNext = (r.gpuQueryNext + 1) % 4;
                glBeginQuery(GL_TIME_ELAPSED, r.gpuQueries[gpuQuery]);
            }
        }

        size_t upload = 0, display = 0;
        size_t i = 0;
        const size_t n = stream->prims.size();
        const auto nextEvent = [&]()
        {
            size_t next = n;
            if (upload < stream->uploads.size())
                next = std::min(next, stream->uploads[upload].beforePrim);
            if (display < stream->displays.size())
                next = std::min(next, stream->displays[display].beforePrim);
            return next;
        };
        for (;;)
        {
            while (upload < stream->uploads.size() && stream->uploads[upload].beforePrim <= i)
                applyUpload(r, stream->uploads[upload++]);
            while (display < stream->displays.size() && stream->displays[display].beforePrim <= i)
            {
                const gs_hires::Display &shown = stream->displays[display++];
                if (!r.haveDisplay || r.displayFbp != shown.fbp || r.displayX != shown.x || r.displayY != shown.y)
                    ++g_pictureGeneration;
                r.haveDisplay = true;
                r.displayFbp = shown.fbp;
                r.displayX = shown.x;
                r.displayY = shown.y;
            }
            if (i >= n)
                break;
            const uint32_t state = stream->prims[i].state;
            const size_t stop = std::max(nextEvent(), i + 1);
            size_t j = i + 1;
            while (j < n && j < stop && stream->prims[j].state == state)
                ++j;
            const gs_hires::State &st = stream->states[state];
            const uint8_t type = st.draw.prim.type;
            if (type != GS_PRIM_POINT)
            {
                drawRun(r, *stream, st, i, j);
                ++r.statRuns;
                ++g_updateStats.draws;
            }
            g_updateStats.prims += static_cast<uint32_t>(j - i);
            i = j;
        }

        if (gpuQuery >= 0)
        {
            glEndQuery(GL_TIME_ELAPSED);
            r.gpuQueryBusy[gpuQuery] = true;
        }
        if (gpuTargetsOn())
            endTargetQuery(r);
        dumpIfDue(r, *stream);
        {
            const double passSeconds = ps2xHostSeconds() - start;
            ++r.statPasses;
            r.statFrames += stream->displays.size();
            for (size_t k = 0; k < stream->displays.size(); ++k)
                if (k == 0 || stream->displays[k].beforePrim != stream->displays[k - 1].beforePrim)
                {
                    ++r.statFlipGroups;
                    ++g_updateStats.frames;
                }
            {
                // Display changes with the same buffer as the one before: not a flip.
                for (const gs_hires::Display &d : stream->displays)
                {
                    if (d.fbp != r.statLastFbp)
                        ++r.statBufferChanges;
                    r.statLastFbp = d.fbp;
                }
            }
            r.statPrims += n;
            r.statPassSeconds += passSeconds;
            r.statPassMax = std::max(r.statPassMax, passSeconds);
        }
        if (r.tracePass)
        {
            r.tracePass = false;
            std::fprintf(stderr, "[hires] pass trace at %.1f s: %zu targets in order (fbp WxH at the scale: runs/prims)\n",
                         ps2xHostSeconds(), r.passTrace.size());
            std::string line;
            for (const Renderer::TraceStep &step : r.passTrace)
            {
                char text[96];
                if (step.fbo == r.feedbackFbo)
                    std::snprintf(text, sizeof(text), " copy");
                else
                {
                    std::snprintf(text, sizeof(text), " fbo%u", step.fbo);
                    for (const auto &entry : r.surfaces)
                        if (entry.second.fbo == step.fbo)
                            std::snprintf(text, sizeof(text), " fbp%u %ux%u: %u/%u", entry.first,
                                          entry.second.width * entry.second.scale, entry.second.height * entry.second.scale,
                                          step.runs, step.prims);
                }
                line += text;
                if (line.size() > 160)
                {
                    std::fprintf(stderr, "[hires]  %s\n", line.c_str());
                    line.clear();
                }
            }
            if (!line.empty())
                std::fprintf(stderr, "[hires]  %s\n", line.c_str());
        }

        bindDraw(r, GL_FRAMEBUFFER, static_cast<GLuint>(framebuffer));
        glViewport(viewport[0], viewport[1], viewport[2], viewport[3]);
        glUseProgram(static_cast<GLuint>(program));
        glBindVertexArray(static_cast<GLuint>(vao));
        glBindTexture(GL_TEXTURE_2D, static_cast<GLuint>(texture));
        glActiveTexture(static_cast<GLenum>(activeTexture));
        if (blend) glEnable(GL_BLEND); else glDisable(GL_BLEND);
        if (depth) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST);
        if (scissor) glEnable(GL_SCISSOR_TEST); else glDisable(GL_SCISSOR_TEST);
        if (cull) glEnable(GL_CULL_FACE); else glDisable(GL_CULL_FACE);
        if (depthClamp) glEnable(GL_DEPTH_CLAMP); else glDisable(GL_DEPTH_CLAMP);
        glBlendFuncSeparate(static_cast<GLenum>(blendSrcRgb), static_cast<GLenum>(blendDstRgb),
                            static_cast<GLenum>(blendSrcA), static_cast<GLenum>(blendDstA));
        glBlendEquationSeparate(static_cast<GLenum>(blendEqRgb), static_cast<GLenum>(blendEqA));
        glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glDepthMask(GL_TRUE);
        glProvokingVertex(GL_LAST_VERTEX_CONVENTION);
        putPicturesAhead(r, start + kAheadSeconds);
        g_updateStats.ms = (ps2xHostSeconds() - start) * 1000.0;
        gs_hires::recorder().passDone();
        return true;
    }

    const UpdateStats &lastUpdate()
    {
        return g_updateStats;
    }

    uint64_t pictureGeneration()
    {
        return g_pictureGeneration;
    }

    PackCoverage packCoverage()
    {
        std::lock_guard<std::mutex> lock(g_packCoverageMutex);
        PackCoverage c;
        c.withPicture = g_packWith.size();
        c.waited = g_packWaited.size();
        c.others = g_packOthers.size();
        c.popped = g_packPopped;
        c.longestWaitMs = static_cast<uint32_t>(g_packLongestWait * 1000.0);
        size_t without = 0;
        for (const uint64_t h : g_packWithout)
            without += g_packWith.count(h) ? 0u : 1u; // a picture added later (Y) counts as found
        c.drawn = c.withPicture + without;
        for (const uint64_t h : g_packWithoutFirst)
            if (!g_packWith.count(h))
                c.without.push_back(h);
        return c;
    }

    bool flatScreen()
    {
        return flatScreenFrames() != 0u && renderer().flatMode;
    }

    bool shownTexture(uint32_t &glTexture, uint32_t &width, uint32_t &height, int &scale, uint32_t &originX, uint32_t &originY)
    {
        Renderer &r = renderer();
        if (!r.ready || !r.haveDisplay)
            return false;
        originX = r.displayX;
        originY = r.displayY;
        return frameTexture(r.displayFbp, glTexture, width, height, scale);
    }

    bool frameTexture(uint32_t fbp, uint32_t &glTexture, uint32_t &width, uint32_t &height, int &scale)
    {
        Renderer &r = renderer();
        if (!r.ready)
            return false;
        auto it = r.surfaces.find(fbp);
        if (it == r.surfaces.end() || it->second.fbo == 0)
            return false;
        glTexture = it->second.color;
        width = it->second.width;
        height = it->second.height;
        scale = it->second.scale;
        return true;
    }

    void shutdown()
    {
        Renderer &r = renderer();
        for (auto &entry : r.surfaces)
        {
            glDeleteFramebuffers(1, &entry.second.fbo);
            glDeleteTextures(1, &entry.second.color);
            glDeleteTextures(1, &entry.second.depth);
        }
        r.surfaces.clear();
        for (auto &entry : r.textures)
            glDeleteTextures(1, &entry.second.id);
        r.textures.clear();
        for (auto &entry : r.hd)
            if (entry.second.id)
                glDeleteTextures(1, &entry.second.id);
        r.hd.clear();
        r.ready = false;
    }
}
