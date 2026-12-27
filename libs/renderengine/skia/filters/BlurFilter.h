/*
 * Copyright 2020 The Android Open Source Project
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

#pragma once

#include <ui/BlurRegion.h>

#include <SkCanvas.h>
#include <SkImage.h>
#include <SkRuntimeEffect.h>
#include <SkSurface.h>

#include <string>

#include "../compat/SkiaGpuContext.h"
#include "RuntimeEffectManager.h"

using namespace std;

namespace android {
namespace renderengine {
namespace skia {

class BlurFilter {
public:
    // Downsample FBO to improve performance
    static constexpr float kInputScale = 0.25f;
    // Downsample scale factor used to improve performance
    static constexpr float kInverseInputScale = 1.0f / kInputScale;

    explicit BlurFilter(RuntimeEffectManager& effectManager, float maxCrossFadeRadius = 10.0f);
    virtual ~BlurFilter(){}

    // Execute blur, saving it to a TEMPORARY texture. WARNING: the returned SkImage is only
    // guaranteed to be valid until the next call to generateTemporaryImage on this BlurFilter. This
    // limitation is to avoid unnecessary allocations.
    virtual sk_sp<SkImage> generateTemporaryImage(SkiaGpuContext* context,
                                                  const DisplaySettings& display,
                                                  const uint32_t radius,
                                                  const sk_sp<SkImage> blurInput,
                                                  const SkRect& blurRect) const = 0;

    /**
     * Draw the blurred content (from the generate method) into the canvas.
     * @param canvas is the destination/output for the blur
     * @param effectRegion the RoundRect in canvas coordinates that determines the blur coverage
     * @param blurRadius radius of the blur used to determine the intensity of the crossfade effect
     * @param blurAlpha alpha value applied to the effectRegion when the blur is drawn
     * @param blurRect bounds of the blurredImage translated into canvas coordinates
     * @param blurredImage down-sampled blurred content that was produced by the generate() method
     * @param input original unblurred input that is used to crossfade with the blurredImage
     */
    void drawBlurRegion(SkCanvas* canvas, const SkRRect& effectRegion,
                                const uint32_t blurRadius, const float zoomScale,
                                const float blurAlpha, const SkRect& blurRect,
                                sk_sp<SkImage> blurredImage, sk_sp<SkImage> input,
                                int32_t material = 0, float minFrost = 0.0f);

    float getMaxCrossFadeRadius() const;

    // A corner fade region (see CornerGlassBackdrop in SystemUI): the material carries the
    // anchor side, the fully covered reach and the dim. Kept below 2^24, as it travels as a float.
    static constexpr int32_t kCornerFadeMaterial = 0x400000;
    static bool isCornerFade(int32_t material) {
        return material >= kCornerFadeMaterial && material < 2 * kCornerFadeMaterial;
    }

    // How far beyond the region its glass rim refracts from, in the region coordinates, so
    // the blurred backdrop can be made to cover it. 0 for glass that does not refract.
    float lensReach(const SkRRect& region, int32_t material) const;

    // The blur radius scaled by Penguin Laboratory's Blur slider while Liquid Glass is on.
    uint32_t glassBlurRadius(uint32_t radius) const;

    // Whether the shade (Quick Settings and notifications) uses Liquid Glass; when off it keeps
    // the plain blur while the rest of the system stays glass.
    static bool shadeGlass();

    static bool lensActive();

    static bool usesLens(const BlurRegion& region) {
        return lensActive() && region.material >= 0 && !isCornerFade(region.material) &&
                (region.cornerRadiusTLX > 0.0f || region.cornerRadiusTRX > 0.0f ||
                 region.cornerRadiusBLX > 0.0f || region.cornerRadiusBRX > 0.0f);
    }

    // Picks Liquid Glass or plain blur for the display about to be drawn.
    void setDisplay(const std::string& namePlusId);

    virtual void preallocateBuffers(SkiaGpuContext* context, ui::Size size) {}
    virtual bool areBuffersPreallocated(const SkiaGpuContext* context, ui::Size displaySize) const {
        return true;
    }

private:
    // To avoid downscaling artifacts, we interpolate the blurred fbo with the full composited
    // image, up to this radius.
    const float mMaxCrossFadeRadius;

    // Optional blend used for crossfade only if mMaxCrossFadeRadius > 0
    const sk_sp<SkRuntimeEffect> mMixEffect;

    // PenguinOS Liquid Glass: rounded blur regions drawn as a lens with a lit rim
    const sk_sp<SkRuntimeEffect> mLiquidGlassEffect;
    const sk_sp<SkRuntimeEffect> mCosGlassEffect;
    // The large-screen shade's backdrop: one region blurred and dimmed fully behind the panel,
    // fading out past it.
    const sk_sp<SkRuntimeEffect> mCornerFadeEffect;
    const sk_sp<SkRuntimeEffect> mLensGlassEffect;
    bool mLiquidGlass = false;
};

} // namespace skia
} // namespace renderengine
} // namespace android
