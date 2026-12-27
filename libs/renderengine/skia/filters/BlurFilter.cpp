/*
 * Copyright 2021 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#define ATRACE_TAG ATRACE_TAG_GRAPHICS
#include "BlurFilter.h"
#include <SkBlendMode.h>
#include <cmath>
#include <SkM44.h>
#include <SkCanvas.h>
#include <SkPaint.h>
#include <SkRRect.h>
#include <SkRuntimeEffect.h>
#include <SkSize.h>
#include <SkString.h>
#include <SkSurface.h>
#include <SkTileMode.h>
#include <common/ThreadStateCrashLogger.h>
#include <common/trace.h>
#include <log/log.h>
#include <sys/system_properties.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "RuntimeEffectManager.h"

namespace android {
namespace renderengine {
namespace skia {

const SkString kEffectSource_BlurFilter_MixEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float mixFactor;

    half4 main(float2 xy) {
        return half4(mix(originalInput.eval(xy), blurredInput.eval(xy), mixFactor)).rgb1;
    }
)");

// Glass slab rim: flat across the middle, rolling off along a squircle h(x) = (1 - (1 - x)^4)^(1/4),
// x being the depth into the rim. Snell's law bends the view outwards along it.
// lens: x = rim depth, y = shift at the very edge, z = refractive index, w = the largest
// tan(incident - refracted), which scales the shift to y. lensHeight: rim height / rim depth.
// lensRim: x = width, y = strength of the light caught along the rim (dock material only).
#define LENS_SKSL                                                                   \
    "uniform float4 lens;\n"                                                       \
    "uniform float lensHeight;\n"                                                  \
    "uniform float2 lensRim;\n"                                                   \
    "float2 lensNormal(float2 rel, float2 h, float r) {\n"                         \
    "    float2 q = abs(rel) - (h - r);\n"                                         \
    "    float2 n = (q.x > 0.0 && q.y > 0.0) ? normalize(q)\n"                     \
    "             : (q.x > q.y ? float2(1.0, 0.0) : float2(0.0, 1.0));\n"          \
    "    return n * float2(rel.x < 0.0 ? -1.0 : 1.0, rel.y < 0.0 ? -1.0 : 1.0);\n" \
    "}\n"                                                                          \
    "float lensShift(float depth) {\n"                                             \
    "    float k = 1.0 - clamp(depth / lens.x, 0.0, 1.0);\n"                       \
    "    if (k <= 0.0 || lens.y <= 0.0) return 0.0;\n"                             \
    "    float k3 = k * k * k;\n"                                                  \
    "    float slope = lensHeight * k3 / pow(max(1.0 - k3 * k, 1e-4), 0.75);\n"    \
    "    float incident = atan(slope);\n"                                          \
    "    float refracted = asin(sin(incident) / lens.z);\n"                        \
    "    return lens.y * tan(incident - refracted) / lens.w;\n"                    \
    "}\n"

// PenguinOS Liquid Glass: the rim refracts, the colours behind are lifted and the rim catches light
const SkString kEffectSource_LiquidGlassEffect(LENS_SKSL R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float clarity;
    uniform float4 bounds;
    uniform float radius;
    uniform float band;
    uniform float rim;
    uniform float saturation;
    uniform float gain;
    uniform float lift;
    uniform float edgeClear;

    float roundRect(float2 p, float2 c, float2 h, float r) {
        float2 q = abs(p - c) - (h - r);
        return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
    }

    half4 main(float2 xy) {
        float2 c = (bounds.xy + bounds.zw) * 0.5;
        float2 h = (bounds.zw - bounds.xy) * 0.5;
        float r = min(radius, min(h.x, h.y));
        float d = roundRect(xy, c, h, r);
        // The outward normal straight from the distance field's own terms, rather than by four
        // more evaluations of it per pixel.
        float2 n = lensNormal(xy - c, h, r);

        // 0 across the flat middle, 1 at the very edge.
        float t = clamp(1.0 + d / band, 0.0, 1.0);
        float2 src = xy + n * lensShift(-d);
        // Frosted across the middle so what sits on the glass stays legible, clearer towards the
        // rim, where the bent picture of what's behind shows through.
        float clear = clarity + (1.0 - clarity) * edgeClear * t * t;
        half3 rgb = blurredInput.eval(src).rgb;
        // Most of a slab is its flat middle, where nothing of the sharp backdrop shows.
        if (clear > 0.002) {
            rgb = mix(rgb, originalInput.eval(src).rgb, half(clear));
        }

        half l = dot(rgb, half3(0.2126, 0.7152, 0.0722));
        rgb = mix(half3(l), rgb, half(saturation));
        rgb = rgb * half(gain) + half(lift);

        float facing = dot(n, normalize(float2(-0.6, -1.0)));
        float edge = pow(t, 6.0);
        rgb += half(rim * edge * (0.55 + 0.45 * facing));
        rgb += half(rim * 0.35 * edge * max(-facing, 0.0));
        return half4(clamp(rgb, 0.0, 1.0), 1.0);
    }
)");

const SkString kEffectSource_CornerFadeEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float2 origin;
    uniform float2 extent;
    uniform float2 inner;
    uniform float anchorRight;
    uniform float mixFactor;
    uniform half saturation;
    uniform half gain;
    uniform half lift;
    uniform half dim;

    half4 main(float2 p) {
        float2 q = p - origin;
        if (anchorRight > 0.5) q.x = extent.x - q.x;
        // Full inside the inner reach, easing out to nothing at the region's outer edges.
        float2 d = max((q - inner) / max(extent - inner, float2(1.0)), float2(0.0));
        float t = clamp(length(d), 0.0, 1.0);
        half mask = half(1.0 - t * t * (3.0 - 2.0 * t));
        if (mask <= 0.0) return half4(0.0);
        half4 b = blurredInput.eval(p);
        half y = dot(b.rgb, half3(0.2126, 0.7152, 0.0722));
        b.rgb = clamp(mix(half3(y), b.rgb, saturation) * gain + lift * b.a, half3(0.0), half3(b.a));
        if (mixFactor < 1.0) b = mix(originalInput.eval(p), b, half(mixFactor));
        b.rgb *= 1.0 - dim;
        return b * mask;
    }
)");

const SkString kEffectSource_CosGlassEffect(LENS_SKSL R"(
    uniform shader blurredInput;
    uniform half4 modes;
    uniform half4 color0;
    uniform half4 color1;
    uniform half4 color2;
    uniform half4 color3;
    uniform half4 lift;
    uniform float4 bounds;
    uniform float radius;
    uniform float edge[16];
    uniform float glow[9];
    uniform float axRim[20];
    uniform half4 axRimColor;
    uniform half4 axTint;

    float rbox(float2 p, float2 b, float r) {
        float2 q = abs(p) - b + r;
        return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - r;
    }
    float getDis(float2 pos, float2 halfSize) {
        float2 rect = abs(pos - halfSize);
        return rect.x + rect.y;
    }
    float random(float2 st) {
        return fract(sin(dot(st, float2(12.9898, 78.233))) * 43758.5453);
    }
    float softLight(float s, float d) {
        return s <= 0.5 ? d - (1.0 - 2.0 * s) * d * (1.0 - d) : d + (2.0 * s - 1.0) * (sqrt(d) - d);
    }
    half3 innerGlow(float2 xy, float2 pos, float2 halfSize, float corner, float d, half3 color) {
        float gray = clamp((dot(float3(0.2126, 0.7152, 0.0722), color) - 0.6) * 1.6, 0.0, 1.0);
        float2 fade = float2(glow[0], glow[1]) * (1.0 - gray) * (1.0 - gray);
        if (fade.x < 1e-4 && fade.y < 1e-4) {
            return color;
        }
        float fadeLine = -glow[2];
        float2 halfFade = halfSize * float2(glow[5], glow[6]);
        float fadeCorner = min(min(halfFade.x, halfFade.y), max(glow[2] * 1.2, corner));
        float fadeSdf = rbox(pos - float2(glow[3], glow[4]), halfFade, fadeCorner);
        float alpha = smoothstep(fadeLine, 0.0, fadeSdf) * smoothstep(fadeLine, 0.0, d);
        if (glow[8] > 1e-4) {
            alpha = pow(alpha, glow[7]) * glow[8] + (1.0 - glow[8]) * alpha;
        }
        alpha = alpha * (fade.x - fade.y) + fade.y;
        float n = clamp((random(xy * 0.013) - 0.5) * 0.008 + 0.5, 0.0, 1.0);
        alpha = clamp(softLight(n, alpha), 0.0, 1.0);
        return saturate(mix(color, color + 1.0, alpha));
    }
    half3 rimLight(float2 pos, float2 halfSize, float d, half3 color, half3 raw) {
        float2 lineNear = float2(edge[3], edge[4]);
        float2 lineFar = float2(edge[5], edge[6]);
        if (d < -max(lineNear.y, lineFar.y)) {
            return color;
        }
        float distanceAll = (halfSize.x + halfSize.y) * 2.0;
        float ratio = mod(edge[13] + halfSize.x / distanceAll * 0.5 + 0.5, 1.0);
        float2 dirAbs = abs(normalize(pos));
        float2 posN = min(float2(dirAbs.xy * halfSize.yx / max(float2(0.001), dirAbs.yx)), halfSize)
                * sign(pos);
        float flag = mix(-1.0, 1.0, step(ratio, 0.5)) * dot(float2(-halfSize.y, halfSize.x), posN);
        float disPoint = distanceAll * min(ratio, 1.0 - ratio) * 2.0;
        float disPos = getDis(posN, halfSize);
        float near = mix(disPoint + disPos, abs(disPoint - disPos), step(0.0, flag));
        near = min(2.0 * distanceAll - near, near);
        float nearAlpha = edge[7] * smoothstep(edge[10] * distanceAll, edge[9] * distanceAll, near);
        float farAlpha =
                edge[8] * smoothstep(edge[12] * distanceAll, edge[11] * distanceAll, distanceAll - near);
        float nearSdf = smoothstep(-lineNear.y, -lineNear.x, d);
        float farSdf = smoothstep(-lineFar.y, -lineFar.x, d);
        if (edge[15] > 1e-4) {
            nearSdf = pow(nearSdf, edge[14]) * edge[15] + (1.0 - edge[15]) * nearSdf;
            farSdf = pow(farSdf, edge[14]) * edge[15] + (1.0 - edge[15]) * farSdf;
        }
        float lineAlpha = clamp(nearAlpha * nearSdf + farAlpha * farSdf, 0.0, 1.0);
        float gray = clamp(dot(float3(0.2126, 0.7152, 0.0722), raw) * 1.2, 0.0, 1.0);
        float improve = (1.0 - gray) * (1.0 - gray);
        improve = improve * improve * 0.1;
        half3 lit = saturate(raw + improve);
        half3 lineColor = half3(edge[0], edge[1], edge[2]);
        lit = mix(2.0 * lit * lineColor, 1.0 - 2.0 * (1.0 - lit) * (1.0 - lineColor),
                  step(lineColor, half3(0.5)));
        return mix(color, saturate(lit), lineAlpha);
    }

    half overlay(half s, half d) {
        return (d < 0.5) ? 2.0 * s * d : 1.0 - 2.0 * (1.0 - s) * (1.0 - d);
    }
    half3 overlay(half3 s, half3 d) {
        return half3(overlay(s.x, d.x), overlay(s.y, d.y), overlay(s.z, d.z));
    }
    half colorDodge(half s, half d) { return d / (1.0 - s); }
    half3 colorDodge(half3 s, half3 d) {
        return half3(colorDodge(s.x, d.x), colorDodge(s.y, d.y), colorDodge(s.z, d.z));
    }
    half3 luminosity(half3 s, half3 d) {
        half dLum = dot(d, half3(0.3, 0.59, 0.11));
        half sLum = dot(s, half3(0.3, 0.59, 0.11));
        half3 c = d + (sLum - dLum);
        half minC = min(min(c.x, c.y), c.z);
        half maxC = max(max(c.x, c.y), c.z);
        if (minC < 0.0) {
            return sLum + ((c - sLum) * sLum) / (sLum - minC);
        } else if (maxC > 1.0) {
            return sLum + ((c - sLum) * (1.0 - sLum)) / (maxC - sLum);
        }
        return c;
    }
    // Penguin Laboratory's edge highlight (Settings.Global ax_blur_rim_*), as the client painter
    // draws it: axRim[0] 1 frosted, 2 directional; see BlurFilter::drawBlurRegion.
    float axEdgeProfile(float x) {
        if (x <= 0.0 || x >= 1.0) return 0.0;
        if (x < 0.2) return x / 0.2 * 0.7;
        if (x < 0.5) return mix(0.7, 1.0, (x - 0.2) / 0.3);
        if (x < 0.8) return mix(1.0, 0.5, (x - 0.5) / 0.3);
        return mix(0.5, 0.0, (x - 0.8) / 0.2);
    }
    float axGlowProfile(float x) {
        if (x <= 0.0 || x >= 1.0) return 0.0;
        if (x < 0.08) return x / 0.08;
        if (x < 0.2) return mix(1.0, 0.72, (x - 0.08) / 0.12);
        if (x < 0.4) return mix(0.72, 0.38, (x - 0.2) / 0.2);
        if (x < 0.65) return mix(0.38, 0.12, (x - 0.4) / 0.25);
        return mix(0.12, 0.0, (x - 0.65) / 0.35);
    }
    float axCurve(float x, float k) {
        if (x >= 0.85) return 1.0;
        float t = clamp(mix(0.5, 1.0, pow(clamp(x, 0.0, 1.0), 0.5)), 0.0, 1.0);
        t = t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
        return 1.0 - pow(1.0 - (t - 0.5) * 2.0, k);
    }
    float axCurved(float2 p, float2 b, float r, float e, float k) {
        float d = rbox(p, b, r);
        if (d < -e) return -e;
        if (d < 0.0) return -axCurve(-d / e, k) * e;
        return d;
    }
    float axLight(float3 n, float3 l, float intensity) {
        float dp = dot(n, normalize(l));
        float f = 1.0 - acos(clamp(dp, -1.0, 1.0)) / (3.1415926 * max(0.05, axRim[6]));
        return max(dp, 0.0) * max(intensity * f, 0.0);
    }
    half3 axRimLight(float2 pos, float2 halfSize, float corner, float d, half3 color) {
        if (d >= 0.0) return color;
        half3 rimColor = axRimColor.rgb;
        if (axRim[0] > 1.5) {
            float e = clamp(axRim[7], 1.0, min(halfSize.x, halfSize.y));
            if (d <= -e) return color;
            float k = max(axRim[8], 0.5);
            float s = -axCurved(pos, halfSize, corner, e, k) / e;
            if (s <= 0.0 || 1.0 - s <= 0.0001) return color;
            float2 g = float2(axCurved(pos + float2(1.0, 0.0), halfSize, corner, e, k) -
                                      axCurved(pos - float2(1.0, 0.0), halfSize, corner, e, k),
                              axCurved(pos + float2(0.0, 1.0), halfSize, corner, e, k) -
                                      axCurved(pos - float2(0.0, 1.0), halfSize, corner, e, k)) *
                    0.5;
            float3 n = normalize(float3(g, 1.0));
            float3 ln = float3(n.x, -n.y, sqrt(max(0.0, 1.0 - dot(n.xy, n.xy))));
            float3 l = float3(axRim[2], axRim[3], -0.05);
            float c = max(axLight(ln, l, axRim[4]) +
                                  axLight(ln, l * float3(-1.0, -1.0, 1.0), axRim[5]),
                          0.0);
            float raw = pow(c * 0.5, 0.85);
            float a = raw / (raw + 0.85) * smoothstep(0.0, 1.2, -d) * axRim[1];
            return mix(color, rimColor, half(clamp(a, 0.0, 1.0)));
        }
        // Frosted: a thin edge line over a soft inner glow, brighter along the bottom.
        float2 q = abs(pos) - halfSize + corner;
        bool arc = q.x > 0.0 && q.y > 0.0;
        float2 nIn = arc ? -normalize(q) * sign(pos)
                         : (q.x > q.y ? float2(-sign(pos.x), 0.0) : float2(0.0, -sign(pos.y)));
        float taper = arc ? pow(clamp(2.0 * abs(nIn.x * nIn.y), 0.0, 1.0), axRim[17]) : 0.0;
        float widthScale = 1.0 - taper * (1.0 - axRim[15]);
        float alphaScale = 1.0 - taper * (1.0 - axRim[16]);
        float side = axRim[11];
        float edgeAlpha = side + abs(nIn.y) * ((nIn.y >= 0.0 ? axRim[9] : axRim[10]) - side);
        float peak = axRim[1] * edgeAlpha * alphaScale;
        float limit = min(min(halfSize.x, halfSize.y) * 0.9, arc ? corner * 0.95 : 1e6);
        float glowW = min(axRim[13], limit) * widthScale;
        float edgeW = min(axRim[12], limit) * widthScale;
        if (glowW > 0.0) {
            color = mix(color, rimColor,
                        half(clamp(peak * axRim[14] * axGlowProfile(-d / glowW), 0.0, 1.0)));
        }
        if (edgeW > 0.0) {
            color = mix(color, rimColor, half(clamp(peak * axEdgeProfile(-d / edgeW), 0.0, 1.0)));
        }
        return color;
    }

    half3 layer(half3 col, half mode, half4 c) {
        if (mode == 1) {
            col = mix(col, c.rgb, c.a);
        } else if (mode == 2) {
            col = mix(col, overlay(c.rgb, col), c.a);
        } else if (mode == 3) {
            col = mix(col, colorDodge(c.rgb, col), c.a);
        } else if (mode == 4) {
            col = mix(col, luminosity(c.rgb, col), c.a);
            col = mix(col, overlay(c.rgb, col), c.a);
        } else if (mode == 5) {
            col = mix(col, luminosity(c.rgb, col), c.a);
            col = mix(col, colorDodge(c.rgb, col), c.a);
        } else if (mode == 6) {
            // Neutral glass retains dark/saturated content instead of washing it with grey.
            half luminance = dot(col, half3(0.2126, 0.7152, 0.0722));
            col *= mix(half3(1), c.rgb, c.a * smoothstep(0.2, 1.0, luminance));
        }
        return col;
    }
    half4 main(float2 xy) {
        float2 halfSize = (bounds.zw - bounds.xy) * 0.5;
        float2 pos = xy - (bounds.xy + halfSize);
        float corner = min(radius, min(halfSize.x, halfSize.y));
        float d = rbox(pos, halfSize, corner);
        float2 src = xy;
        float2 n = float2(0.0);
        // The dock's material, in the iOS style, refracts what lies beyond its rim.
        if (lens.y > 0.0 || lensRim.y > 0.0) {
            n = lensNormal(pos, halfSize, corner);
            src += n * lensShift(-d);
        }
        half4 col = blurredInput.eval(src);
        half3 rgb = layer(col.rgb, modes.x, color0);
        rgb = layer(rgb, modes.y, color1);
        rgb = layer(rgb, modes.z, color2);
        rgb = layer(rgb, modes.w, color3);
        rgb = rgb * lift.x + lift.y;
        half luma = dot(rgb, half3(0.2126, 0.7152, 0.0722));
        // Level off below lift.w, so white text stays readable.
        if (lift.w > 0.3 && luma > 0.3) {
            half room = lift.w - 0.3;
            half level = 0.3 + room * (1.0 - exp((0.3 - luma) / room));
            rgb *= level / luma;
            luma = level;
        }
        rgb = saturate(mix(half3(luma), rgb, lift.z));
        rgb = mix(rgb, axTint.rgb, axTint.a);
        if (edge[7] + edge[8] > 0.0 || glow[0] > 0.0) {
            rgb = innerGlow(xy, pos, halfSize, corner, d, rgb);
            rgb = rimLight(pos, halfSize, d, rgb, col.rgb);
        }
        if (axRim[0] > 0.0) {
            rgb = axRimLight(pos, halfSize, corner, d, rgb);
        }
        if (lensRim.y > 0.0) {
            // Light from the top left catches the rim where it faces it and bounces faintly off
            // the far side; the edges turned across it stay dim.
            float e = 1.0 - smoothstep(0.0, lensRim.x, -d);
            float facing = dot(n, float2(-0.5145, -0.8575));
            float spec = pow(max(facing, 0.0), 2.0) + 0.45 * pow(max(-facing, 0.0), 2.0);
            rgb = saturate(rgb + half(lensRim.y * e * (0.15 + 0.85 * spec)));
        }
        return half4(rgb, 1.0);
    }
)");

static constexpr const char* kLiquidGlassProperty = "persist.sys.penguin.liquid_glass";
// The names of the screens running a DeX desktop, separated by '|', which have Liquid Glass even
// with the system switch off.
static constexpr const char* kDexGlassProperty = "sys.penguin.liquid_glass.dex";
static constexpr const char* kLiquidGlassStyleProperty = "persist.sys.penguin.liquid_glass_style";

// A system property's value, re-read only when it changes.
class CachedProperty {
public:
    explicit CachedProperty(const char* name) : mName(name) {}

    const std::string& get() {
        if (mInfo == nullptr) {
            const uint32_t area = __system_property_area_serial();
            if (area == mAreaSerial) return mValue;
            mAreaSerial = area;
            mInfo = __system_property_find(mName);
            if (mInfo == nullptr) return mValue;
        }
        const uint32_t serial = __system_property_serial(mInfo);
        if (serial != mSerial) {
            mSerial = serial;
            __system_property_read_callback(
                    mInfo,
                    [](void* cookie, const char*, const char* value, uint32_t) {
                        *static_cast<std::string*>(cookie) = value;
                    },
                    &mValue);
        }
        return mValue;
    }

private:
    const char* mName;
    const prop_info* mInfo = nullptr;
    uint32_t mAreaSerial = UINT32_MAX;
    uint32_t mSerial = UINT32_MAX;
    std::string mValue;
};

static bool cosGlassStyle() {
    static CachedProperty style(kLiquidGlassStyleProperty);
    return style.get() == "cos";
}

// Whether Penguin Laboratory's Liquid Glass is on, or the display is one of DeX's desktops, where
// it always is. namePlusId is "<display name> (<id>)", after "ScreenCapture, " for screenshots.
static bool liquidGlassEnabledFor(const std::string& namePlusId) {
    static CachedProperty global(kLiquidGlassProperty);
    static CachedProperty dex(kDexGlassProperty);
    const std::string& on = global.get();
    if (on == "1" || on == "true") return true;
    const std::string& names = dex.get();
    size_t start = 0;
    while (start < names.size()) {
        size_t end = names.find('|', start);
        if (end == std::string::npos) end = names.size();
        if (end > start) {
            // Compositing names the display alone; screenshots put "ScreenCapture, " first.
            const std::string name = names.substr(start, end - start) + " (";
            if (namePlusId.compare(0, name.size(), name) == 0 ||
                namePlusId.find(", " + name) != std::string::npos) {
                return true;
            }
        }
        start = end + 1;
    }
    return false;
}

// A Liquid Glass value overridden live from debug.lg.sf.<name>, for matching the material by eye.
static float tune(const char* name, float fallback) {
    static std::mutex lock;
    static std::map<std::string, std::unique_ptr<CachedProperty>> props;
    std::lock_guard<std::mutex> guard(lock);
    auto& prop = props[name];
    if (prop == nullptr) {
        prop = std::make_unique<CachedProperty>(
                strdup((std::string("debug.lg.sf.") + name).c_str()));
    }
    const std::string& value = prop->get();
    if (value.empty()) return fallback;
    char* end = nullptr;
    const float parsed = strtof(value.c_str(), &end);
    return end != value.c_str() ? parsed : fallback;
}

// "depth,bend,chroma,frost" in percent, set by the window manager; empty when off.
struct LensLook {
    bool on = false;
    float bevelDp = 0.0f;
    float refractionDp = 0.0f;
    float chromatic = 0.0f;
    float frost = 0.0f;
};

static const LensLook& lensLook() {
    static CachedProperty prop("persist.sys.penguin.liquid_glass_lens");
    static std::string parsed = "\x01";
    static LensLook look;
    const std::string& value = prop.get();
    if (value == parsed) return look;
    parsed = value;
    look = LensLook();
    int pct[4] = {50, 60, 12, 0};
    if (!value.empty() && value != "0") {
        look.on = true;
        size_t start = 0;
        for (int i = 0; i < 4 && start <= value.size(); i++) {
            const size_t end = value.find(',', start);
            const std::string part =
                    value.substr(start, end == std::string::npos ? std::string::npos : end - start);
            if (!part.empty()) pct[i] = std::clamp(std::atoi(part.c_str()), 0, 100);
            if (end == std::string::npos) break;
            start = end + 1;
        }
    }
    look.bevelDp = 3.0f + pct[0] * 0.13f;       // 3-16 dp deep rim
    look.refractionDp = pct[1] * 0.32f;         // up to 32 dp shift at the edge
    look.chromatic = pct[2] * 0.012f;           // up to 1.2
    look.frost = pct[3] / 100.0f;
    return look;
}

static float lensDensity() {
    static float density = 0.0f;
    if (density <= 0.0f) {
        char value[PROP_VALUE_MAX];
        const int dpi =
                __system_property_get("ro.sf.lcd_density", value) > 0 ? std::atoi(value) : 0;
        density = dpi > 0 ? dpi / 160.0f : 3.0f;
    }
    return density;
}

bool BlurFilter::lensActive() {
    return lensLook().on;
}

void BlurFilter::setDisplay(const std::string& namePlusId) {
    mLiquidGlass = mLiquidGlassEffect != nullptr && liquidGlassEnabledFor(namePlusId);
}

// The rim lens of a glass slab (see LENS_SKSL), in the region's own coordinates. A zero shift
// leaves what's behind the glass where it is.
struct GlassLens {
    float depth = 1.0f;
    float shift = 0.0f;
    float ior = 1.5f;
    float scale = 1.0f;
    float height = 1.0f;
    float rimWidth = 0.0f;
    float rimStrength = 0.0f;
};

// How far glass rims refract, from Penguin Laboratory's Refraction slider: 0-100% of the
// strongest bend, 60% by default.
static float refractionStrength() {
    static CachedProperty percent("persist.sys.penguin.liquid_glass_refraction");
    const std::string& value = percent.get();
    const int amount = std::clamp(value.empty() ? 60 : std::atoi(value.c_str()), 0, 100);
    return std::max(tune("lens", amount * 0.015f), 0.0f);
}

// Penguin Laboratory's appearance sliders, in percent, set by the window manager.
static int lookPercent(CachedProperty& prop, int fallback, int lo, int hi) {
    const std::string& value = prop.get();
    return std::clamp(value.empty() ? fallback : std::atoi(value.c_str()), lo, hi);
}

static float glassBlurScale() {
    static CachedProperty prop("persist.sys.penguin.liquid_glass_blur");
    return lookPercent(prop, 100, 0, 200) / 100.0f;
}

// -1 darkest to 1 lightest.
static float glassTint() {
    static CachedProperty prop("persist.sys.penguin.liquid_glass_tint");
    return lookPercent(prop, 0, -100, 100) / 100.0f;
}

static float glassHighlight() {
    static CachedProperty prop("persist.sys.penguin.liquid_glass_highlight");
    return lookPercent(prop, 100, 0, 200) / 100.0f;
}

// Darkens by scaling the gain down, lightens by lifting towards white.
static void applyGlassTint(float& gain, float& lift) {
    const float tint = glassTint();
    if (tint < 0.0f) {
        gain *= 1.0f + 0.45f * tint;
    } else {
        lift += 0.2f * tint;
    }
}

// Penguin Laboratory's edge highlight, mirrored by the window manager from Settings.Global
// ax_blur_rim_*: style (0 frosted, 1 directional), strength %, light angle, light %, opposite %,
// angle range %, glass edge (0.1 dp), glass edge power (0.1), top %, bottom %, side %,
// edge (0.1 dp), glow depth (0.1 dp), glow %, corner width %, corner alpha %, corner taper (0.1),
// colour (hex ARGB). Empty when off.
struct AxRim {
    bool on = false;
    float u[20] = {};
    SkV4 color{1, 1, 1, 1};
};

static float densityScale();

static const AxRim& axRim() {
    static CachedProperty prop("persist.sys.penguin.liquid_glass_rim");
    static std::string parsed("\x01");
    static AxRim rim;
    const std::string& value = prop.get();
    if (value == parsed) return rim;
    parsed = value;
    rim = AxRim();
    std::vector<std::string> fields;
    size_t start = 0;
    while (start <= value.size()) {
        size_t end = value.find(',', start);
        if (end == std::string::npos) end = value.size();
        fields.push_back(value.substr(start, end - start));
        start = end + 1;
    }
    if (fields.size() < 18) return rim;
    float v[17];
    for (int i = 0; i < 17; i++) v[i] = std::atoi(fields[i].c_str());
    const uint32_t argb = static_cast<uint32_t>(std::strtoul(fields[17].c_str(), nullptr, 16));
    const float dp = densityScale();
    const float angle = v[2] * static_cast<float>(M_PI) / 180.0f;
    const float alpha = (argb >> 24) / 255.0f;
    const float u[18] = {v[0] == 1 ? 2.0f : 1.0f,
                         std::clamp(v[1] / 100.0f, 0.0f, 1.0f) * alpha,
                         std::cos(angle), std::sin(angle),
                         std::max(v[3] / 100.0f, 0.0f), std::max(v[4] / 100.0f, 0.0f),
                         std::max(v[5] / 100.0f, 0.05f),
                         std::max(v[6] / 10.0f * dp, 1.0f), std::max(v[7] / 10.0f, 0.5f),
                         v[8] / 100.0f, v[9] / 100.0f, v[10] / 100.0f,
                         std::max(v[11] / 10.0f * dp, 0.0f), std::max(v[12] / 10.0f * dp, 0.0f),
                         v[13] / 100.0f, v[14] / 100.0f, v[15] / 100.0f,
                         std::max(v[16] / 10.0f, 0.1f)};
    std::copy(std::begin(u), std::end(u), rim.u);
    rim.color = SkV4{((argb >> 16) & 0xff) / 255.0f, ((argb >> 8) & 0xff) / 255.0f,
                     (argb & 0xff) / 255.0f, 1.0f};
    rim.on = rim.u[1] > 0.0f;
    return rim;
}

// Penguin Laboratory's blur tint (Settings.Global ax_blur_tint_override_*), resolved to hex ARGB
// by the window manager. Empty when off.
static SkV4 axTint() {
    static CachedProperty prop("persist.sys.penguin.liquid_glass_ax_tint");
    static std::string parsed("\x01");
    static SkV4 tint{0, 0, 0, 0};
    const std::string& value = prop.get();
    if (value == parsed) return tint;
    parsed = value;
    const uint32_t argb =
            value.empty() ? 0 : static_cast<uint32_t>(std::strtoul(value.c_str(), nullptr, 16));
    tint = SkV4{((argb >> 16) & 0xff) / 255.0f, ((argb >> 8) & 0xff) / 255.0f,
                (argb & 0xff) / 255.0f, (argb >> 24) / 255.0f};
    return tint;
}

bool BlurFilter::shadeGlass() {
    static CachedProperty prop("persist.sys.penguin.liquid_glass_shade");
    return lookPercent(prop, 1, 0, 1) != 0;
}

uint32_t BlurFilter::glassBlurRadius(uint32_t radius) const {
    if (!mLiquidGlass || radius == 0) return radius;
    return std::max<uint32_t>(1, static_cast<uint32_t>(std::lround(radius * glassBlurScale())));
}

// One dp in pixels, for the rim's width.
static float densityScale() {
    static const float scale = [] {
        char value[PROP_VALUE_MAX] = {};
        const int density =
                __system_property_get("ro.sf.lcd_density", value) > 0 ? std::atoi(value) : 0;
        return density > 0 ? density / 160.0f : 3.0f;
    }();
    return scale;
}

// Penguin Laboratory's navigator glass: a light frost with a refracting rim. The taskbar dock asks
// for it by name.
static constexpr int32_t kNavigatorMaterial = 12;

// In the iOS style, the dock's material (11) is glass like iPadOS's dock and Search field, and
// so is every other rounded slab outside COS's own materials. ColorOS's glass is frosted only.
static bool iosGlass(const SkRRect& region, int32_t material, bool liquidGlass) {
    if (region.isRect()) return false;
    if (material == kNavigatorMaterial) return true;
    if (!liquidGlass || cosGlassStyle()) return false;
    return material == 11 || material == 0;
}

static GlassLens glassLens(const SkRRect& region, int32_t material, bool liquidGlass) {
    GlassLens lens;
    if (!iosGlass(region, material, liquidGlass)) return lens;
    const SkRect& rect = region.rect();
    const float corner = region.radii(SkRRect::kUpperLeft_Corner).fX;
    const float half = std::min(rect.width(), rect.height()) * 0.5f;
    if (half < 1.0f) return lens;
    // The rim curves away over the corner's depth, never past the middle of the slab.
    lens.depth = std::clamp(corner * tune("lens_band", 1.0f), std::min(6.0f, half), half);
    lens.shift = lens.depth * refractionStrength();
    lens.ior = std::max(tune("lens_ior", 1.5f), 1.01f);
    lens.height = std::max(tune("lens_height", 1.0f), 0.01f);
    // At the very edge the surface stands upright: tan(90deg - critical angle).
    lens.scale = std::tan(static_cast<float>(M_PI_2) - std::asin(1.0f / lens.ior));
    if (material == 11) {
        lens.rimWidth = tune("lens_rim_dp", 1.5f) * densityScale();
        lens.rimStrength = std::max(tune("lens_rim", 0.35f), 0.0f) * glassHighlight();
    }
    return lens;
}

static void setLensUniforms(SkRuntimeShaderBuilder& builder, const GlassLens& lens) {
    builder.uniform("lens") = SkV4{lens.depth, lens.shift, lens.ior, lens.scale};
    builder.uniform("lensHeight") = lens.height;
    builder.uniform("lensRim") = SkV2{std::max(lens.rimWidth, 0.5f), lens.rimStrength};
}

float BlurFilter::lensReach(const SkRRect& region, int32_t material) const {
    if (material >= 0 && !isCornerFade(material) && !region.isRect() &&
        mLensGlassEffect != nullptr && lensActive()) {
        return 0.0f;
    }
    return glassLens(region, material, mLiquidGlass).shift;
}

struct CosGlassLayers {
    SkV4 modes;
    SkV4 colors[4];
};

static SkV4 argb(uint32_t c) {
    return SkV4{((c >> 16) & 0xff) / 255.0f, ((c >> 8) & 0xff) / 255.0f, (c & 0xff) / 255.0f,
                (c >> 24) / 255.0f};
}

static const CosGlassLayers& cosGlassLayers(int32_t material) {
    static const CosGlassLayers inactive{SkV4{5, 2, 5, 3},
                                         {argb(0xA6000000), argb(0x33999999), argb(0x40404040),
                                          argb(0x667B7B7B)}};
    static const CosGlassLayers active{SkV4{5, 2, 5, 3},
                                       {argb(0xA6000000), argb(0x33999999), argb(0x7DE6E6E6),
                                        argb(0x40CCCCCC)}};
    static const CosGlassLayers lightInactive{SkV4{5, 2, 5, 3},
                                              {argb(0x92000000), argb(0x66999999),
                                               argb(0x19404040), argb(0x4D737373)}};
    static const CosGlassLayers lightActive{SkV4{5, 2, 5, 3},
                                            {argb(0x92000000), argb(0x66999999), argb(0x73E6E6E6),
                                             argb(0x40CCCCCC)}};
    static const CosGlassLayers panel{SkV4{5, 2, 0, 0},
                                      {argb(0xA6000000), argb(0x33999999), argb(0),
                                       argb(0)}};
    static const CosGlassLayers lightPanel{SkV4{5, 2, 0, 0},
                                           {argb(0x92000000), argb(0x66999999), argb(0),
                                            argb(0)}};
    static const CosGlassLayers card{SkV4{5, 3, 0, 0},
                                     {argb(0x59404040), argb(0x66737373), argb(0), argb(0)}};
    static const CosGlassLayers lightCard{SkV4{5, 3, 0, 0},
                                          {argb(0x19404040), argb(0x4D737373), argb(0),
                                           argb(0)}};
    // A card's region blurs the bare screen, so it takes the panel's layers first.
    static const CosGlassLayers panelCard{SkV4{5, 2, 5, 3},
                                          {argb(0xA6000000), argb(0x33999999), argb(0x59404040),
                                           argb(0x66737373)}};
    static const CosGlassLayers lightPanelCard{SkV4{5, 2, 5, 3},
                                               {argb(0x92000000), argb(0x66999999),
                                                argb(0x59404040), argb(0x66737373)}};
    static const CosGlassLayers headsUp{SkV4{5, 3, 0, 0},
                                        {argb(0x8C595959), argb(0xFF333333), argb(0), argb(0)}};
    static const CosGlassLayers lightHeadsUp{SkV4{5, 3, 0, 0},
                                             {argb(0x80BFBFBF), argb(0xCC333333), argb(0),
                                              argb(0)}};
    // Explicit opt-in dock material. Keep the regular COS materials and shade unchanged.
    static const CosGlassLayers dock{SkV4{6, 0, 0, 0},
                                     {argb(0xFFD4D4D4), argb(0), argb(0), argb(0)}};
    switch (material) {
        case 11:
            return dock;
        case 2:
            return active;
        case 7:
            return cosGlassStyle() ? panelCard : card;
        case 8:
            // ColorOS's glass keeps the smoky card in the light theme.
            return cosGlassStyle() ? lightPanelCard : lightCard;
        case 9:
            return headsUp;
        case 10:
            return lightHeadsUp;
        case 5:
            return panel;
        case 6:
            return lightPanel;
        case 3:
            return lightInactive;
        case 4:
            return lightActive;
        default:
            return inactive;
    }
}

struct CosRimTemplate {
    float nearWidth;
    float farWidth;
    float alphaNear;
    float alphaFar;
    float fade[4];
    float glowAlpha;
    float glowOffset;
};

static const CosRimTemplate& cosRimTemplate(int32_t material) {
    static const CosRimTemplate inactiveDark{7, 4, 0.35f, 0.4f, {0.25f, 0.6f, 0.15f, 0.5f}, 0.07f,
                                             25};
    static const CosRimTemplate inactiveLight{7, 4, 0.25f, 0.6f, {0.25f, 0.6f, 0.15f, 0.5f},
                                              0.15f, 36};
    static const CosRimTemplate active{8, 2, 0.5f, 0.5f, {0.3f, 0.6f, 0.3f, 0.6f}, 0.15f, 36};
    static const CosRimTemplate headsUp{7, 4, 0.4f, 0.4f, {0.2f, 0.5f, 0.2f, 0.5f}, 0.07f, 25};
    static const CosRimTemplate lightHeadsUp{7, 4, 0.8f, 0.8f, {0.2f, 0.5f, 0.2f, 0.5f}, 0.15f,
                                             36};
    switch (material) {
        case 2:
        case 4:
            return active;
        case 9:
            return headsUp;
        case 10:
            return lightHeadsUp;
        case 3:
        case 8:
            return inactiveLight;
        default:
            return inactiveDark;
    }
}

static float cosRimRatio(float w, float h, float radius) {
    if (w <= 0 || h <= 0) return 0.5f;
    const float shortSide = std::min(w, h);
    const float corner = std::min(radius, shortSide / 2);
    const float side = (w * h - shortSide * shortSide) / (2 * shortSide);
    float pos = w >= h ? side + h / 2 : h / 2 - side;
    // A circle skips the corner offset. Ease it in as the shape stretches instead of applying it
    // whole a pixel off square, or a moving circle's flare jumps as its bounds round.
    const float longSide = std::max(w, h);
    const float stretch = radius >= shortSide / 2
            ? std::clamp((longSide - shortSide) / (shortSide * 0.25f), 0.0f, 1.0f)
            : 1.0f;
    pos -= corner / 2 * stretch;
    return pos * 0.5f / (w + h) + 0.5f;
}

// bevel: rim depth; refraction: shift at the edge, in px; edgePow: roll-off; frost: blurred share.
const SkString kEffectSource_LensGlassEffect(R"(
    uniform shader blurredInput;
    uniform shader originalInput;
    uniform float4 rect;
    uniform float4 cornerRadii;
    uniform float bevel;
    uniform float refraction;
    uniform float chromatic;
    uniform float edgePow;
    uniform float frost;
    uniform float vibrancy;
    uniform float gain;
    uniform float lift;
    uniform float rim;

    half3 backdrop(float2 uv) {
        if (frost <= 0.001) return originalInput.eval(uv).rgb;
        if (frost >= 0.999) return blurredInput.eval(uv).rgb;
        return mix(originalInput.eval(uv).rgb, blurredInput.eval(uv).rgb, half(frost));
    }

    half3 disperse(float2 at, float2 split) {
        half3 p0 = backdrop(at + split);
        half3 p1 = backdrop(at + split * 0.6667);
        half3 p2 = backdrop(at + split * 0.3333);
        half3 p3 = backdrop(at);
        half3 p4 = backdrop(at - split * 0.3333);
        half3 p5 = backdrop(at - split * 0.6667);
        half3 p6 = backdrop(at - split);
        return half3((p0.r + p1.r + p2.r) / 3.5 + p6.r / 7.0,
                     p1.g / 7.0 + (p2.g + p3.g + p4.g) / 3.5,
                     (p4.b + p5.b + p6.b) / 3.0);
    }

    half4 main(float2 xy) {
        float2 hs = (rect.zw - rect.xy) * 0.5;
        float2 c = xy - rect.xy - hs;
        float minHalf = max(min(hs.x, hs.y), 0.0);
        float r = c.y < 0.0 ? (c.x < 0.0 ? cornerRadii.x : cornerRadii.y)
                            : (c.x < 0.0 ? cornerRadii.w : cornerRadii.z);
        r = clamp(r, 0.0, minHalf);
        float2 k = abs(c) - hs + r;
        float sd = length(max(k, 0.0)) + min(max(k.x, k.y), 0.0) - r;
        float h = min(bevel, minHalf * 0.5);
        half3 color;
        float x = 0.0;
        float facing = 0.0;
        if (h < 1.0 || -sd >= h) {
            color = backdrop(xy);
        } else {
            x = clamp(1.0 + min(sd, 0.0) / h, 0.0, 1.0);
            float bend = 1.0 - pow(max(1.0 - pow(x, edgePow), 0.0), 1.0 / edgePow);
            float2 q = abs(c) - hs + min(r * 1.5, minHalf);
            float2 n = (q.x >= 0.0 || q.y >= 0.0)
                ? normalize(max(q, 0.0) + 0.0001)
                : (q.x >= q.y ? float2(1.0, 0.0) : float2(0.0, 1.0));
            n *= float2(c.x < 0.0 ? -1.0 : 1.0, c.y < 0.0 ? -1.0 : 1.0);
            float2 dir = normalize(n + c / max(length(c), 0.001));
            facing = dot(n, normalize(float2(-0.6, -1.0)));
            float disp = min(bend * refraction * h / bevel, minHalf + min(sd, 0.0));
            float2 at = xy - dir * disp;
            float spread = bend * chromatic * 0.3 * h;
            color = spread > 0.5 ? disperse(at, dir * spread) : backdrop(at);
        }
        half luma = dot(color, half3(0.2126, 0.7152, 0.0722));
        color = mix(half3(luma), color, half(vibrancy));
        color = color * half(gain) + half(lift);
        float edge = pow(x, 4.0);
        color += half(rim * edge * (0.55 + 0.45 * facing));
        color += half(rim * 0.35 * edge * max(-facing, 0.0));
        return half4(clamp(color, half3(0.0), half3(1.0)), 1.0);
    }
)");

static SkMatrix getShaderTransform(const SkCanvas* canvas, const SkRect& blurRect,
                                   const float scale, const float zoomScale) {
    // 1. Apply the blur shader matrix, which scales up the blurred surface to its real size
    auto matrix = SkMatrix::Scale(scale, scale);
    // 2. Since the blurred surface has the size of the layer, we align it with the
    // top left corner of the layer position.
    matrix.postConcat(SkMatrix::Translate(blurRect.fLeft, blurRect.fTop));
    // 3. Apply the "zoom" effect as an extra scale + translate around the center of the blur.
    if (zoomScale != 1.0f) {
        matrix.postScale(zoomScale, zoomScale);
        matrix.postTranslate(
                blurRect.width() * (1 - zoomScale) / 2.0f,
                blurRect.height() * (1 - zoomScale) / 2.0f);
    }
    // 4. Finally, apply the inverse canvas matrix. The snapshot made in the BlurFilter is in the
    // original surface orientation. The inverse matrix has to be applied to align the blur
    // surface with the current orientation/position of the canvas.
    SkMatrix drawInverse;
    if (canvas != nullptr && canvas->getTotalMatrix().invert(&drawInverse)) {
        matrix.postConcat(drawInverse);
    }
    return matrix;
}

BlurFilter::BlurFilter(RuntimeEffectManager& effectManager, const float maxCrossFadeRadius)
      : mMaxCrossFadeRadius(maxCrossFadeRadius),
        mMixEffect(effectManager.mKnownEffects[kBlurFilter_MixEffect]),
        mLiquidGlassEffect(effectManager.mKnownEffects[kLiquidGlassEffect]),
        mCosGlassEffect(effectManager.mKnownEffects[kCosGlassEffect]),
        mCornerFadeEffect(effectManager.mKnownEffects[kCornerFadeEffect]),
        mLensGlassEffect(effectManager.mKnownEffects[kLensGlassEffect]) {}

float BlurFilter::getMaxCrossFadeRadius() const {
    return mMaxCrossFadeRadius;
}

void BlurFilter::drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha,
                                const SkRect& blurRect, sk_sp<SkImage> blurredImage,
                                sk_sp<SkImage> input, int32_t material, float minFrost) {
    SFTRACE_CALL();

    SkPaint paint;
    paint.setAlphaf(blurAlpha);

    auto blurMatrix = getShaderTransform(canvas, blurRect, kInverseInputScale, zoomScale);

    SkSamplingOptions linearSampling(SkFilterMode::kLinear, SkMipmapMode::kNone);
    const auto blurShader = blurredImage->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                                     linearSampling, &blurMatrix);

    if (isCornerFade(material) && mCornerFadeEffect != nullptr) {
        const SkRect& rect = effectRegion.rect();
        SkRuntimeShaderBuilder fade(mCornerFadeEffect);
        fade.child("blurredInput") = blurShader;
        float mix = 1.0f;
        if (input != nullptr && blurRadius < mMaxCrossFadeRadius) {
            SkMatrix inputMatrix;
            if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
                ALOGE("matrix was unable to be inverted");
            }
            fade.child("originalInput") = input->makeShader(SkTileMode::kMirror,
                                                            SkTileMode::kMirror, linearSampling,
                                                            inputMatrix);
            mix = blurRadius / mMaxCrossFadeRadius;
        } else {
            fade.child("originalInput") = blurShader;
        }
        const float fracX = ((material >> 8) & 0xff) / 255.0f;
        const float fracY = (material & 0xff) / 255.0f;
        fade.uniform("origin") = SkV2{rect.fLeft, rect.fTop};
        fade.uniform("extent") = SkV2{rect.width(), rect.height()};
        fade.uniform("inner") = SkV2{rect.width() * fracX, rect.height() * fracY};
        fade.uniform("anchorRight") = static_cast<float>((material >> 16) & 1);
        fade.uniform("mixFactor") = mix;
        float gain = 1.0f;
        float lift = 0.0f;
        if (mLiquidGlass) applyGlassTint(gain, lift);
        fade.uniform("saturation") = mLiquidGlass ? tune("corner_sat", 1.15f) : 1.0f;
        fade.uniform("gain") = gain;
        fade.uniform("lift") = lift;
        fade.uniform("dim") = ((material >> 17) & 0x1f) / 50.0f;
        paint.setShader(fade.makeShader());
        // Outside the mask the shader is transparent, so it must blend over what is behind.
        paint.setBlendMode(SkBlendMode::kSrcOver);
        canvas->drawRect(rect, paint);
        return;
    }

    if (material >= 0 && !isCornerFade(material) && !effectRegion.isRect() &&
        mLensGlassEffect != nullptr && lensActive()) {
        const LensLook& look = lensLook();
        const float density = lensDensity();
        SkMatrix inputMatrix;
        if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
            ALOGE("matrix was unable to be inverted");
        }
        if (zoomScale != 1.0f) {
            inputMatrix.preTranslate(blurRect.width() * (1 - zoomScale) / 2.0f,
                                     blurRect.height() * (1 - zoomScale) / 2.0f);
            inputMatrix.preScale(zoomScale, zoomScale);
        }
        SkRuntimeShaderBuilder lens(mLensGlassEffect);
        lens.child("blurredInput") = blurShader;
        lens.child("originalInput") =
                input != nullptr ? input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                                     linearSampling, inputMatrix)
                                 : blurShader;
        const SkRect& r = effectRegion.rect();
        const auto corner = [&](SkRRect::Corner c) {
            return (effectRegion.radii(c).fX + effectRegion.radii(c).fY) * 0.5f;
        };
        const float fade = std::clamp(blurAlpha, 0.0f, 1.0f);
        const float bevel = std::max(tune("lens_bevel", look.bevelDp) * density, 1.0f);
        // Square at the top, the card is tucked under the one in front: no rim along the cut.
        const bool tucked = corner(SkRRect::kUpperLeft_Corner) <= 0.0f &&
                corner(SkRRect::kUpperRight_Corner) <= 0.0f &&
                corner(SkRRect::kLowerLeft_Corner) > 0.0f;
        const float top = tucked
                ? r.fTop - 2.0f * std::max(bevel, corner(SkRRect::kLowerLeft_Corner)) : r.fTop;
        lens.uniform("rect") = SkV4{r.fLeft, top, r.fRight, r.fBottom};
        lens.uniform("cornerRadii") =
                SkV4{corner(SkRRect::kUpperLeft_Corner), corner(SkRRect::kUpperRight_Corner),
                     corner(SkRRect::kLowerRight_Corner), corner(SkRRect::kLowerLeft_Corner)};
        lens.uniform("bevel") = bevel;
        lens.uniform("refraction") = tune("lens_refraction", look.refractionDp) * density * fade;
        lens.uniform("chromatic") = tune("lens_chroma", look.chromatic) * fade;
        lens.uniform("edgePow") = std::clamp(tune("lens_edge_pow", 2.0f), 1.0f, 8.0f);
        lens.uniform("frost") =
                std::clamp(std::max(tune("lens_frost", look.frost), minFrost), 0.0f, 1.0f);
        lens.uniform("vibrancy") = tune("lens_vibrancy", 1.0f + 0.5f * fade);
        float gain = 1.0f;
        float lift = 0.0f;
        applyGlassTint(gain, lift);
        lens.uniform("gain") = gain;
        lens.uniform("lift") = lift;
        lens.uniform("rim") = tune("lens_rim", 0.12f) * glassHighlight();
        paint.setShader(lens.makeShader());
        paint.setAntiAlias(true);
        canvas->drawRRect(effectRegion, paint);
        return;
    }

    if (material == 0 && mLiquidGlass && mCosGlassEffect != nullptr && cosGlassStyle()) {
        material = effectRegion.isRect() ? 5 : 1;
    }

    const bool navigator = material == kNavigatorMaterial && mLiquidGlassEffect != nullptr &&
            !effectRegion.isRect();
    if (material > 0 && !navigator && mCosGlassEffect != nullptr) {
        SkRuntimeShaderBuilder glass(mCosGlassEffect);
        glass.child("blurredInput") = blurShader;
        const CosGlassLayers& layers = cosGlassLayers(material);
        glass.uniform("modes") = layers.modes;
        glass.uniform("color0") = layers.colors[0];
        glass.uniform("color1") = layers.colors[1];
        glass.uniform("color2") = layers.colors[2];
        glass.uniform("color3") = layers.colors[3];
        // With Liquid Glass, the dark notification card is a denser frost so white text stays
        // readable. ColorOS's layers are used as they are.
        const bool smoky = cosGlassStyle();
        SkV4 lift = material == 11 ? SkV4{1.0f, 0.0f, 1.0f, 0.0f}
                : (material == 7 || (material == 8 && smoky)) && mLiquidGlass
                ? SkV4{tune("card_gain", smoky ? 1.0f : 0.6f), tune("card_add", 0.0f),
                       tune("card_sat", smoky ? 1.0f : 1.5f), 0.0f}
                : SkV4{tune("cos_gain", 1.0f), tune("cos_add", 0.0f),
                       tune("cos_sat", 1.0f), 0.0f};
        if (mLiquidGlass) applyGlassTint(lift.x, lift.y);
        if (mLiquidGlass && smoky && material >= 7 && material <= 9) {
            lift.w = tune("card_cap", 0.46f);
        }
        glass.uniform("lift") = lift;
        const float highlight = mLiquidGlass ? glassHighlight() : 1.0f;
        const SkRect& rect = effectRegion.rect();
        const float corner = effectRegion.radii(SkRRect::kUpperLeft_Corner).fX;
        float edge[16] = {};
        float glow[9] = {};
        // The cards' materials take Penguin Laboratory's edge highlight and tint in place of
        // their own rim.
        const bool card = (material >= 1 && material <= 4) || (material >= 7 && material <= 10);
        const AxRim& ax = axRim();
        static const float kNoRim[20] = {};
        float axValues[20];
        std::copy(std::begin(ax.u), std::end(ax.u), axValues);
        // ColorOS's edge line and the glow inside it are stronger in the light theme.
        if (material == 8 && smoky) {
            const float line = tune("card_line_light", 1.5f);
            axValues[9] *= line;
            axValues[10] *= line;
            axValues[14] *= tune("card_glow_light", 1.2f);
        }
        glass.uniform("axRim").set(card && ax.on ? axValues : kNoRim, 20);
        glass.uniform("axRimColor") = ax.color;
        glass.uniform("axTint") = card ? axTint() : SkV4{0, 0, 0, 0};
        if (card && !ax.on) {
            const CosRimTemplate& rim = cosRimTemplate(material);
            const float px = tune("cos_rim_px", 0.875f);
            const float strength = tune("cos_rim", 1.0f) * highlight;
            const float edgeValues[16] = {1, 1, 1,
                                          rim.nearWidth * px, rim.nearWidth * px * 2,
                                          rim.farWidth * px, rim.farWidth * px * 2,
                                          rim.alphaNear * strength, rim.alphaFar * strength,
                                          rim.fade[0], rim.fade[1], rim.fade[2], rim.fade[3],
                                          cosRimRatio(rect.width(), rect.height(), corner), 10,
                                          0.5f};
            std::copy(std::begin(edgeValues), std::end(edgeValues), edge);
            const float glowValues[9] = {rim.glowAlpha * tune("cos_glow", 1.0f) * highlight, 0,
                                         40 * px, 0,
                                         rim.glowOffset * px, 1.3f, 1.3f, 20, 0.5f};
            std::copy(std::begin(glowValues), std::end(glowValues), glow);
        }
        glass.uniform("bounds") = SkV4{rect.fLeft, rect.fTop, rect.fRight, rect.fBottom};
        glass.uniform("radius") = corner;
        glass.uniform("edge").set(edge, 16);
        glass.uniform("glow").set(glow, 9);
        setLensUniforms(glass, glassLens(effectRegion, material, mLiquidGlass));
        paint.setShader(glass.makeShader());
        paint.setAntiAlias(true);
        canvas->drawRRect(effectRegion, paint);
        return;
    }

    // Liquid Glass: rounded regions become glass slabs; whole-window blurs, such as the shade's,
    // keep the colours behind them vivid instead of greying them out, as iOS's materials do.
    if (navigator ||
        (mLiquidGlass && material >= 0 &&
         (!effectRegion.isRect() || blurRadius >= mMaxCrossFadeRadius))) {
        const bool slab = !effectRegion.isRect();
        const SkRect& rect = effectRegion.rect();
        const float radius = slab ? effectRegion.radii(SkRRect::kUpperLeft_Corner).fX : 0.0f;
        const float shortSide = std::min(rect.width(), rect.height());
        // The curved rim is as deep as the corner, but never past the middle of the glass.
        const float band =
                slab ? std::clamp(radius * tune("band", 0.6f), 6.0f, shortSide * 0.5f) : 1.0f;
        SkRuntimeShaderBuilder glass(mLiquidGlassEffect);
        glass.child("blurredInput") = blurShader;
        SkMatrix inputMatrix;
        if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
            ALOGE("matrix was unable to be inverted");
        }
        glass.child("originalInput") =
                input != nullptr
                        ? input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror,
                                            linearSampling, inputMatrix)
                        : blurShader;
        glass.uniform("clarity") = tune("clarity", 0.0f);
        glass.uniform("bounds") = SkV4{rect.fLeft, rect.fTop, rect.fRight, rect.fBottom};
        glass.uniform("radius") = radius;
        glass.uniform("band") = band;
        setLensUniforms(glass, glassLens(effectRegion, material, mLiquidGlass));
        glass.uniform("rim") =
                slab && !navigator ? tune("rim", 0.0f) * glassHighlight() : 0.0f;
        float gain;
        float lift;
        if (navigator) {
            // As the Lab's bar: the backdrop's own colours and brightness, only softened.
            glass.uniform("saturation") = tune("nav_sat", 1.0f);
            gain = tune("nav_gain", 1.0f);
            lift = 0.0f;
            glass.uniform("edgeClear") = tune("nav_edge_clear", 0.0f);
        } else {
            // A whole window's backdrop, such as the shade's, gets iOS's vivid blur.
            glass.uniform("saturation") = slab ? tune("slab_sat", 1.1f) : tune("window_sat", 0.5f);
            gain = slab ? tune("slab_gain", 0.9f) : tune("window_gain", 1.04f);
            lift = slab ? tune("slab_lift", 0.0f) : tune("window_lift", 0.02f);
            glass.uniform("edgeClear") = tune("edge_clear", 0.08f);
        }
        applyGlassTint(gain, lift);
        glass.uniform("gain") = gain;
        glass.uniform("lift") = lift;
        paint.setShader(glass.makeShader());
        if (slab) {
            paint.setAntiAlias(true);
            canvas->drawRRect(effectRegion, paint);
        } else {
            if (blurAlpha == 1.0f) {
                paint.setBlendMode(SkBlendMode::kSrc);
            }
            canvas->drawRect(rect, paint);
        }
        return;
    }

    if (blurRadius < mMaxCrossFadeRadius) {
        LOG_THREAD_STATE_AND_CRASH_IF(!input);

        // For sampling Skia's API expects the inverse of what logically seems appropriate. In this
        // case you might expect the matrix to simply be the canvas matrix.
        SkMatrix inputMatrix;
        if (!canvas->getTotalMatrix().invert(&inputMatrix)) {
            ALOGE("matrix was unable to be inverted");
        }
        if (zoomScale != 1.0f) {
            inputMatrix.preTranslate(
                    blurRect.width() * (1 - zoomScale) / 2.0f,
                    blurRect.height() * (1 - zoomScale) / 2.0f);
            inputMatrix.preScale(zoomScale, zoomScale);
        }

        SkRuntimeShaderBuilder blurBuilder(mMixEffect);
        blurBuilder.child("blurredInput") = blurShader;
        blurBuilder.child("originalInput") =
                input->makeShader(SkTileMode::kMirror, SkTileMode::kMirror, linearSampling,
                                  inputMatrix);

        blurBuilder.uniform("mixFactor") = blurRadius / mMaxCrossFadeRadius;

        paint.setShader(blurBuilder.makeShader());
    } else {
        paint.setShader(blurShader);
    }

    if (effectRegion.isRect()) {
        // Plain window blurs can be partly transparent at the edges, so blend them instead of using
        // kSrc.
        if (blurAlpha == 1.0f && material >= 0) {
            paint.setBlendMode(SkBlendMode::kSrc);
        }
        canvas->drawRect(effectRegion.rect(), paint);
    } else {
        paint.setAntiAlias(true);
        canvas->drawRRect(effectRegion, paint);
    }
}

} // namespace skia
} // namespace renderengine
} // namespace android
