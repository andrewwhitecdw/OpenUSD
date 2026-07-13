//
// Copyright 2025 Pixar
//
// Licensed under the terms set forth in the LICENSE.txt file available at
// https://openusd.org/license.
//
#include "pxr/imaging/plugin/hdEmbree/delegate/light.h"
#include "pxr/imaging/plugin/hdEmbree/renderer/lights/lightSamplers.h"

#include "pxr/base/arch/fileSystem.h"
#include "pxr/base/gf/colorSpace.h"
#include "pxr/base/gf/matrix3f.h"
#include "pxr/base/gf/matrix4f.h"
#include "pxr/base/gf/vec2f.h"
#include "pxr/base/gf/vec3d.h"
#include "pxr/imaging/hd/material.h"
#include "pxr/imaging/hd/sceneDelegate.h"
#include "pxr/imaging/hd/tokens.h"
#include "pxr/imaging/hio/image.h"
#include "pxr/usd/sdf/assetPath.h"

#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

PXR_NAMESPACE_USING_DIRECTIVE

namespace {

int _totalTests = 0;
int _failedTests = 0;

struct _TestEntry {
    std::string name;
    std::function<bool()> fn;
};

std::vector<_TestEntry>&
_Tests()
{
    static std::vector<_TestEntry> tests;
    return tests;
}

void
_Register(const char* name, std::function<bool()> fn)
{
    _Tests().push_back({name, std::move(fn)});
}

bool
_IsClose(float a, float b, float eps = 1e-5f)
{
    const float scale = std::fmax(1.0f, std::fmax(std::fabs(a), std::fabs(b)));
    return std::fabs(a - b) <= eps * scale;
}

bool
_IsClose(const GfVec3f& a, const GfVec3f& b, float eps = 1e-5f)
{
    return _IsClose(a[0], b[0], eps) &&
           _IsClose(a[1], b[1], eps) &&
           _IsClose(a[2], b[2], eps);
}

GfVec3f
_LatLongUvToDirection(float s, float t)
{
    const float theta = static_cast<float>(M_PI) * t;
    const float sinTheta = std::sin(theta);
    const float phi = 2.0f * static_cast<float>(M_PI) * (0.5f - s);
    return GfVec3f(
        sinTheta * std::sin(phi),
        std::cos(theta),
        sinTheta * std::cos(phi));
}

HdEmbree_LightData
_MakeDomeLight(const std::vector<GfVec3f>& pixels, int width, int height)
{
    HdEmbree_LightData light;
    light.xformLightToWorld = GfMatrix4f(1.0f);
    light.xformWorldToLight = GfMatrix4f(1.0f);
    light.normalXformLightToWorld = GfMatrix3f(1.0f);
    light.color = GfVec3f(1.0f);
    light.texture.pixels = pixels;
    light.texture.width = width;
    light.texture.height = height;
    light.texture.colorSpaceName = GfColorSpaceNames->LinearRec709;
    light.lightVariant = HdEmbree_Dome{};
    HdEmbreeBuildDomeLightSamplingDistribution(&light.texture);
    return light;
}

HdEmbree_LightData
_MakeSphereLight(const GfVec3f& center, float radius)
{
    HdEmbree_LightData light;
    light.xformLightToWorld = GfMatrix4f(1.0f);
    light.xformLightToWorld.SetTranslate(center);
    light.xformWorldToLight = light.xformLightToWorld.GetInverse();
    light.normalXformLightToWorld = GfMatrix3f(1.0f);
    light.color = GfVec3f(1.0f);
    light.lightVariant = HdEmbree_Sphere{radius};
    return light;
}

HdEmbree_LightData
_MakeRectLight(const GfVec3f& center, float width, float height)
{
    HdEmbree_LightData light;
    light.xformLightToWorld = GfMatrix4f(1.0f);
    light.xformLightToWorld.SetTranslate(center);
    light.xformWorldToLight = light.xformLightToWorld.GetInverse();
    light.normalXformLightToWorld = GfMatrix3f(1.0f);
    light.color = GfVec3f(1.0f);
    light.lightVariant = HdEmbree_Rect{width, height};
    return light;
}

HdEmbree_LightData
_MakeDiskLight(const GfVec3f& center, float radius)
{
    HdEmbree_LightData light;
    light.xformLightToWorld = GfMatrix4f(1.0f);
    light.xformLightToWorld.SetTranslate(center);
    light.xformWorldToLight = light.xformLightToWorld.GetInverse();
    light.normalXformLightToWorld = GfMatrix3f(1.0f);
    light.color = GfVec3f(1.0f);
    light.lightVariant = HdEmbree_Disk{radius};
    return light;
}

HdEmbree_LightData
_MakeDistantLight(float angle)
{
    HdEmbree_LightData light;
    light.xformLightToWorld = GfMatrix4f(1.0f);
    light.xformWorldToLight = GfMatrix4f(1.0f);
    light.normalXformLightToWorld = GfMatrix3f(1.0f);
    light.color = GfVec3f(1.0f);
    light.intensity = 1.0f;
    light.diffuse = 1.0f;
    light.lightVariant = HdEmbree_Distant{angle};
    return light;
}

bool
TestDomeDistributionBuildsCdfs()
{
    const HdEmbree_LightData light = _MakeDomeLight(
        {
            GfVec3f(1.0f), GfVec3f(4.0f), GfVec3f(1.0f), GfVec3f(1.0f),
            GfVec3f(1.0f), GfVec3f(1.0f), GfVec3f(1.0f), GfVec3f(1.0f)
        },
        4,
        2);

    const HdEmbree_LightTexture& texture = light.texture;
    if (texture.weightSum <= 0.0f) {
        std::printf("    expected positive weight sum\n");
        return false;
    }
    if (texture.conditionalCdf.size() != 10 || texture.marginalCdf.size() != 3) {
        std::printf("    unexpected CDF sizes: conditional=%zu marginal=%zu\n",
                    texture.conditionalCdf.size(), texture.marginalCdf.size());
        return false;
    }
    if (!_IsClose(texture.marginalCdf.back(), 1.0f, 1e-6f)) {
        std::printf("    marginal CDF not normalized: %f\n",
                    texture.marginalCdf.back());
        return false;
    }
    for (int y = 0; y < texture.height; ++y) {
        const float end =
            texture.conditionalCdf[static_cast<size_t>(y) *
                                   static_cast<size_t>(texture.width + 1) +
                                   texture.width];
        if (!_IsClose(end, 1.0f, 1e-6f)) {
            std::printf("    row %d conditional CDF not normalized: %f\n", y, end);
            return false;
        }
    }
    return true;
}


const SdfPath _physicalLightPath("/PhysicalLight");

class _PhysicalLightTestDelegate final : public HdSceneDelegate
{
public:
    _PhysicalLightTestDelegate()
        : HdSceneDelegate(nullptr, SdfPath::AbsoluteRootPath())
    {
    }

    void Set(TfToken const& key, VtValue value)
    {
        _values[key] = std::move(value);
    }

    void SetTransform(GfMatrix4d const& transform)
    {
        _transform = transform;
    }

    void SetMaterialResource(VtValue value)
    {
        _materialResource = std::move(value);
        _materialResourceId = _physicalLightPath;
    }

    void SetMaterialResource(SdfPath const& id, VtValue value)
    {
        _materialResource = std::move(value);
        _materialResourceId = id;
    }

    VtValue GetLightParamValue(
        SdfPath const& id, TfToken const& paramName) override
    {
        const auto it = _values.find(paramName);
        return it == _values.end() ? VtValue() : it->second;
    }

    GfMatrix4d GetTransform(SdfPath const& id) override
    {
        return _transform;
    }

    VtValue GetMaterialResource(SdfPath const& materialId) override
    {
        return materialId == _materialResourceId ? _materialResource : VtValue();
    }

private:
    std::unordered_map<TfToken, VtValue, TfToken::HashFunctor> _values;
    GfMatrix4d _transform = GfMatrix4d(1.0);
    SdfPath _materialResourceId;
    VtValue _materialResource;
};

void
_SetUnitEmission(_PhysicalLightTestDelegate* delegate)
{
    delegate->Set(HdLightTokens->color, VtValue(GfVec3f(1.0f)));
    delegate->Set(HdLightTokens->intensity, VtValue(1.0f));
    delegate->Set(HdLightTokens->diffuse, VtValue(1.0f));
    delegate->Set(HdLightTokens->exposure, VtValue(0.0f));
    delegate->Set(HdLightTokens->enableColorTemperature, VtValue(false));
}

float
_PhysicalScale(_PhysicalLightTestDelegate* delegate, TfToken const& lightType)
{
    return HdLight::ComputePhysicalScalingFactor(
        delegate, _physicalLightPath, lightType);
}

bool
_WriteTextFile(std::string const& path, std::string const& contents)
{
    std::ofstream out(path, std::ios::out | std::ios::trunc);
    out << contents;
    return out.good();
}

std::string
_TestIesProfile()
{
    return std::string(
        "IESNA:LM-63-1995\n"
        "TILT=NONE\n"
        "1 1000 1 2 2 1 1 0 0 0 1 1 0\n"
        "0 90\n"
        "0 360\n"
        "2 2 2 2\n");
}

std::string
_MakeTempPath(std::string const& suffix)
{
    const std::string dir = ArchMakeTmpSubdir(
        ArchGetTmpDir(), "testHdEmbreeLightSamplersPhysicalLighting_");
    return dir.empty() ? std::string() : dir + "/resource" + suffix;
}

void
_RemoveTempPath(std::string const& path)
{
    if (path.empty()) {
        return;
    }
    std::remove(path.c_str());

    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) {
        const std::string dir = path.substr(0, slash);
        ArchRmDir(dir.c_str());
    }
}

bool
_WriteDomeTexture(std::string const& path)
{
    std::vector<GfVec3f> pixels = {
        GfVec3f(2.0f), GfVec3f(4.0f),
        GfVec3f(100.0f), GfVec3f(100.0f),
    };

    HioImage::StorageSpec storage;
    storage.width = 2;
    storage.height = 2;
    storage.depth = 1;
    storage.format = HioFormatFloat32Vec3;
    storage.data = pixels.data();

    HioImageSharedPtr image = HioImage::OpenForWriting(path);
    return image && image->Write(storage);
}

bool
TestPhysicalScalingDefaultsToOne()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->width, VtValue(2.0f));
    delegate.Set(HdLightTokens->height, VtValue(3.0f));

    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->rectLight);
    if (!_IsClose(scale, 1.0f, 1e-6f)) {
        std::printf("    expected default physical scale 1, got %f\n", scale);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaPowerRectMatchesRtxFormula()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->width, VtValue(2.0f));
    delegate.Set(HdLightTokens->height, VtValue(3.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(600.0f));

    const float expected = 600.0f / (static_cast<float>(M_PI) * 6.0f);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->rectLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected rect power scale %f, got %f\n", expected, scale);
        return false;
    }

    delegate.Set(HdLightTokens->normalize, VtValue(true));
    const float normalizedExpected = 600.0f / static_cast<float>(M_PI);
    const float normalizedScale = _PhysicalScale(
        &delegate, HdSprimTypeTokens->rectLight);
    if (!_IsClose(normalizedScale, normalizedExpected, 1e-5f)) {
        std::printf("    expected normalized rect power scale %f, got %f\n",
                    normalizedExpected, normalizedScale);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaPowerDiskMatchesRtxFormula()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->radius, VtValue(2.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(1000.0f));

    const float expected =
        1000.0f / (static_cast<float>(M_PI) * 4.0f * static_cast<float>(M_PI));
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->diskLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected disk power scale %f, got %f\n", expected, scale);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaPowerSphereMatchesRtxFormula()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->radius, VtValue(1.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(400.0f));

    const float expected = 400.0f /
        (4.0f * static_cast<float>(M_PI) * static_cast<float>(M_PI));
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->sphereLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected sphere power scale %f, got %f\n",
                    expected, scale);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaPowerCylinderMatchesRtxFormula()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->radius, VtValue(1.0f));
    delegate.Set(HdLightTokens->length, VtValue(2.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(800.0f));

    const float expected = 800.0f /
        (4.0f * static_cast<float>(M_PI) * static_cast<float>(M_PI));
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->cylinderLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected cylinder power scale %f, got %f\n",
                    expected, scale);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaPowerUsesMetersPerUnit()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->width, VtValue(2.0f));
    delegate.Set(HdLightTokens->height, VtValue(3.0f));
    delegate.Set(HdLightTokens->metersPerUnit, VtValue(0.01));
    delegate.Set(HdLightTokens->photometricPower, VtValue(600.0f));

    const float expected = 600.0f /
        (static_cast<float>(M_PI) * 6.0f * 0.0001f);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->rectLight);
    if (!_IsClose(scale, expected, 1e-1f)) {
        std::printf("    expected metersPerUnit rect scale %f, got %f\n",
                    expected, scale);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaPowerUsesTransformScale()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->width, VtValue(2.0f));
    delegate.Set(HdLightTokens->height, VtValue(3.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(3600.0f));
    GfMatrix4d transform(1.0);
    transform.SetScale(GfVec3d(2.0, 3.0, 1.0));
    delegate.SetTransform(transform);

    const float expected = 100.0f / static_cast<float>(M_PI);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->rectLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected transform-scaled rect power scale %f, got %f\n",
                    expected, scale);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaPowerUsesEmissionLuminance()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->width, VtValue(2.0f));
    delegate.Set(HdLightTokens->height, VtValue(3.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(600.0f));
    delegate.Set(HdLightTokens->intensity, VtValue(2.0f));

    const float expected = 600.0f /
        (static_cast<float>(M_PI) * 6.0f * 2.0f);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->rectLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected luminance-normalized rect scale %f, got %f\n",
                    expected, scale);
        return false;
    }

    delegate.Set(HdLightTokens->intensity, VtValue(0.0f));
    const float zeroScale = _PhysicalScale(&delegate, HdSprimTypeTokens->rectLight);
    if (!_IsClose(zeroScale, 0.0f, 1e-6f)) {
        std::printf("    expected zero emission luminance to black out scale, got %f\n",
                    zeroScale);
        return false;
    }
    return true;
}

bool
TestPhysicalRectTextureUsesCombinedEmissionLuminance()
{
    const std::string path = _MakeTempPath(".exr");
    std::vector<GfVec3f> pixels = {
        GfVec3f(1.0f, 0.0f, 0.0f),
        GfVec3f(0.0f, 1.0f, 0.0f),
    };
    HioImage::StorageSpec storage;
    storage.width = 2;
    storage.height = 1;
    storage.depth = 1;
    storage.format = HioFormatFloat32Vec3;
    storage.data = pixels.data();
    HioImageSharedPtr image = HioImage::OpenForWriting(path);
    if (!image || !image->Write(storage)) {
        std::printf("    could not write colored rect texture %s\n", path.c_str());
        _RemoveTempPath(path);
        return false;
    }

    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->width, VtValue(2.0f));
    delegate.Set(HdLightTokens->height, VtValue(3.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(600.0f));
    delegate.Set(HdLightTokens->color, VtValue(GfVec3f(1.0f, 0.25f, 0.0f)));
    delegate.Set(HdLightTokens->textureFile,
        VtValue(SdfAssetPath(path, path)));

    const GfVec3f meanTextureColor(0.5f, 0.5f, 0.0f);
    const GfVec3f emission(1.0f, 0.25f, 0.0f);
    const GfVec3f texturedEmission = GfCompMult(emission, meanTextureColor);
    const float texturedLuminance =
        0.2126f * texturedEmission[0] +
        0.7152f * texturedEmission[1] +
        0.0722f * texturedEmission[2];
    const float expected = 600.0f /
        (static_cast<float>(M_PI) * 6.0f * texturedLuminance);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->rectLight);
    _RemoveTempPath(path);

    if (!_IsClose(scale, expected, 1e-4f)) {
        std::printf(
            "    expected combined emission/texture scale %f, got %f\n",
            expected, scale);
        return false;
    }
    return true;
}

bool
TestLightTextureConvertsToRenderingColorSpace()
{
    HdEmbree_LightTexture texture;
    texture.width = 1;
    texture.height = 1;
    texture.pixels = {GfVec3f(0.5f)};
    texture.colorSpaceName = GfColorSpaceNames->G22Rec709;

    HdEmbreeConvertLightTextureToRenderingColorSpace(&texture);

    const float expected = std::pow(0.5f, 2.2f);
    if (texture.colorSpaceName != GfColorSpaceNames->LinearRec709 ||
        texture.pixels.size() != 1 ||
        !_IsClose(texture.pixels[0], GfVec3f(expected), 1e-4f)) {
        std::printf(
            "    expected G22 texel to convert to linear Rec.709 %f, got "
            "(%f, %f, %f) in %s\n",
            expected,
            texture.pixels.empty() ? 0.0f : texture.pixels[0][0],
            texture.pixels.empty() ? 0.0f : texture.pixels[0][1],
            texture.pixels.empty() ? 0.0f : texture.pixels[0][2],
            texture.colorSpaceName.GetText());
        return false;
    }
    return true;
}

bool
TestPhysicalAreaPowerIesFactorReadsProfile()
{
    const std::string path = _MakeTempPath(".ies");
    if (!_WriteTextFile(path, _TestIesProfile())) {
        std::printf("    could not write test IES profile %s\n", path.c_str());
        _RemoveTempPath(path);
        return false;
    }

    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->width, VtValue(2.0f));
    delegate.Set(HdLightTokens->height, VtValue(3.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(600.0f));
    delegate.Set(HdLightTokens->shapingIesFile,
        VtValue(SdfAssetPath(path, path)));

    const float iesExpected = std::sqrt(2.0f) / static_cast<float>(M_PI);
    const float iesFactor = HdLight::IesPowerFactor(&delegate, _physicalLightPath);
    if (!_IsClose(iesFactor, iesExpected, 1e-5f)) {
        std::printf("    expected IES power factor %f, got %f\n",
                    iesExpected, iesFactor);
        _RemoveTempPath(path);
        return false;
    }

    const float baseExpected = 600.0f / (static_cast<float>(M_PI) * 6.0f);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->rectLight);
    if (!_IsClose(scale, baseExpected * iesExpected, 1e-5f)) {
        std::printf("    expected IES-compensated rect scale %f, got %f\n",
                    baseExpected * iesExpected, scale);
        _RemoveTempPath(path);
        return false;
    }

    delegate.Set(HdLightTokens->shapingIesNormalize, VtValue(true));
    const float normalizedIesFactor = HdLight::IesPowerFactor(
        &delegate, _physicalLightPath);
    const float normalizedScale = _PhysicalScale(
        &delegate, HdSprimTypeTokens->rectLight);
    _RemoveTempPath(path);
    if (!_IsClose(normalizedIesFactor, 1.0f, 1e-6f) ||
        !_IsClose(normalizedScale, baseExpected, 1e-5f)) {
        std::printf("    expected normalized IES factor 1 and scale %f, got %f/%f\n",
                    baseExpected, normalizedIesFactor, normalizedScale);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaIlluminanceWinsOverPower()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->radius, VtValue(1.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(1.0f));
    delegate.Set(HdLightTokens->photometricIlluminance, VtValue(100.0f));
    delegate.Set(HdLightTokens->photometricIlluminanceDistance, VtValue(2.0f));

    const float expected = 500.0f / static_cast<float>(M_PI);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->diskLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected disk illuminance scale %f, got %f\n",
                    expected, scale);
        return false;
    }

    delegate.Set(HdLightTokens->normalize, VtValue(true));
    const float normalizedExpected = 500.0f;
    const float normalizedScale = _PhysicalScale(
        &delegate, HdSprimTypeTokens->diskLight);
    if (!_IsClose(normalizedScale, normalizedExpected, 1e-5f)) {
        std::printf("    expected normalized disk illuminance scale %f, got %f\n",
                    normalizedExpected, normalizedScale);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaIlluminanceNormalizePreservesFinalRadiance()
{
    constexpr float width = 2.0f;
    constexpr float height = 2.0f;
    constexpr float distance = 4.0f;

    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->width, VtValue(width));
    delegate.Set(HdLightTokens->height, VtValue(height));
    delegate.Set(HdLightTokens->photometricIlluminance, VtValue(100.0f));
    delegate.Set(HdLightTokens->photometricIlluminanceDistance,
        VtValue(distance));

    const float nonNormalizedScale = _PhysicalScale(
        &delegate, HdSprimTypeTokens->rectLight);
    delegate.Set(HdLightTokens->normalize, VtValue(true));
    const float normalizedScale = _PhysicalScale(
        &delegate, HdSprimTypeTokens->rectLight);

    const float area = width * height;
    if (!_IsClose(normalizedScale, nonNormalizedScale * area, 1e-4f)) {
        std::printf(
            "    expected normalized rect illuminance scale %f, got %f\n",
            nonNormalizedScale * area,
            normalizedScale);
        return false;
    }

    HdEmbree_LightData light = _MakeRectLight(
        GfVec3f(0.0f, 0.0f, distance), width, height);
    const GfVec3f position(0.0f);
    const GfVec3f direction = GfVec3f::ZAxis();

    light.physicalScale = nonNormalizedScale;
    const auto nonNormalized = HdEmbreeLightSampler::EvaluateLightDirection(
        light, position, direction);

    light.normalize = true;
    light.physicalScale = normalizedScale;
    const auto normalized = HdEmbreeLightSampler::EvaluateLightDirection(
        light, position, direction);

    if (!nonNormalized.valid || !normalized.valid ||
        !_IsClose(nonNormalized.Li, normalized.Li, 1e-5f)) {
        std::printf(
            "    expected normalized/non-normalized rect Li match, got "
            "(%f, %f, %f) vs (%f, %f, %f)\n",
            nonNormalized.Li[0],
            nonNormalized.Li[1],
            nonNormalized.Li[2],
            normalized.Li[0],
            normalized.Li[1],
            normalized.Li[2]);
        return false;
    }
    return true;
}

bool
TestPhysicalAreaIlluminanceZeroDistanceFallsBackToPower()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->radius, VtValue(1.0f));
    delegate.Set(HdLightTokens->photometricPower, VtValue(1000.0f));
    delegate.Set(HdLightTokens->photometricIlluminance, VtValue(100.0f));
    delegate.Set(HdLightTokens->photometricIlluminanceDistance, VtValue(0.0f));

    const float expected = 1000.0f /
        (static_cast<float>(M_PI) * static_cast<float>(M_PI));
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->diskLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected disk power fallback scale %f, got %f\n",
                    expected, scale);
        return false;
    }
    return true;
}

bool
TestPhysicalDistantIlluminanceMatchesRtxFormula()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->angle, VtValue(60.0f));
    delegate.Set(HdLightTokens->photometricIlluminance, VtValue(100.0f));

    const float expected = 400.0f / static_cast<float>(M_PI);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->distantLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected distant scale %f, got %f\n", expected, scale);
        return false;
    }

    delegate.Set(HdLightTokens->normalize, VtValue(true));
    const float normalizedScale = _PhysicalScale(
        &delegate, HdSprimTypeTokens->distantLight);
    if (!_IsClose(normalizedScale, 100.0f, 1e-5f)) {
        std::printf("    expected normalized distant pre-scale 100, got %f\n",
                    normalizedScale);
        return false;
    }
    return true;
}

bool
TestPhysicalDistantIlluminanceClampsPastHemisphere()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->angle, VtValue(240.0f));
    delegate.Set(HdLightTokens->photometricIlluminance, VtValue(100.0f));

    const float expected = 100.0f / static_cast<float>(M_PI);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->distantLight);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected wide distant scale %f, got %f\n", expected, scale);
        return false;
    }
    return true;
}

bool
TestPhysicalDomeTexturelessIlluminanceMatchesRtxFormula()
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->photometricIlluminance, VtValue(10000.0f));

    const float expected = 10000.0f / static_cast<float>(M_PI);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->domeLight);
    if (!_IsClose(scale, expected, 1e-4f)) {
        std::printf("    expected dome textureless scale %f, got %f\n",
                    expected, scale);
        return false;
    }
    return true;
}

bool
TestPhysicalDomeTexturedIlluminanceReadsTextureIntegral()
{
    const std::string path = _MakeTempPath(".hdr");
    if (!_WriteDomeTexture(path)) {
        std::printf("    could not write test dome texture %s\n", path.c_str());
        _RemoveTempPath(path);
        return false;
    }

    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->photometricIlluminance, VtValue(300.0f));
    delegate.Set(HdLightTokens->textureFile, VtValue(SdfAssetPath(path, path)));

    const float expectedTextureFactor =
        1.0f / (3.0f * static_cast<float>(M_PI));
    const float textureFactor = HdLight::DomeTextureIlluminanceFactor(
        &delegate, _physicalLightPath);
    if (!_IsClose(textureFactor, expectedTextureFactor, 1e-5f)) {
        std::printf("    expected texture illuminance factor %f, got %f\n",
                    expectedTextureFactor, textureFactor);
        _RemoveTempPath(path);
        return false;
    }

    const float expected = 100.0f / static_cast<float>(M_PI);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->domeLight);
    _RemoveTempPath(path);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected textured dome illuminance scale %f, got %f\n",
                    expected, scale);
        return false;
    }
    return true;
}

HdMaterialNetwork2
_MakeTextureMaterialNetwork2(std::string const& path)
{
    HdMaterialNetwork2 network;
    const SdfPath nodePath("/TextureNode");
    HdMaterialNode2 textureNode;
    textureNode.parameters[HdLightTokens->textureFile] =
        VtValue(SdfAssetPath(path, path));
    network.nodes[nodePath] = textureNode;
    network.terminals[HdMaterialTerminalTokens->light].upstreamNode = nodePath;
    return network;
}

HdMaterialNetworkMap
_MakeTextureMaterialNetworkMap(std::string const& path)
{
    HdMaterialNetworkMap networkMap;
    HdMaterialNetwork network;
    HdMaterialNode textureNode;
    textureNode.path = SdfPath("/TextureNode");
    textureNode.parameters[HdLightTokens->textureFile] =
        VtValue(SdfAssetPath(path, path));
    network.nodes.push_back(textureNode);
    networkMap.map[HdMaterialTerminalTokens->light] = network;
    return networkMap;
}

bool
_CheckDomeMaterialResourceTexture(
    std::string const& path,
    VtValue materialResource)
{
    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->photometricIlluminance, VtValue(300.0f));
    delegate.SetMaterialResource(std::move(materialResource));

    const float expectedTextureFactor =
        1.0f / (3.0f * static_cast<float>(M_PI));
    const float textureFactor = HdLight::DomeTextureIlluminanceFactor(
        &delegate, _physicalLightPath);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->domeLight);
    _RemoveTempPath(path);

    if (!_IsClose(textureFactor, expectedTextureFactor, 1e-5f)) {
        std::printf("    expected material texture factor %f, got %f\n",
                    expectedTextureFactor, textureFactor);
        return false;
    }
    const float expected = 100.0f / static_cast<float>(M_PI);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected material textured dome scale %f, got %f\n",
                    expected, scale);
        return false;
    }
    return true;
}

bool
TestPhysicalDomeTexturedIlluminanceReadsMaterialResource2()
{
    const std::string path = _MakeTempPath(".hdr");
    if (!_WriteDomeTexture(path)) {
        std::printf("    could not write test dome texture %s\n", path.c_str());
        _RemoveTempPath(path);
        return false;
    }

    return _CheckDomeMaterialResourceTexture(
        path, VtValue(_MakeTextureMaterialNetwork2(path)));
}

bool
TestPhysicalDomeTexturedIlluminanceReadsMaterialResourceMap()
{
    const std::string path = _MakeTempPath(".hdr");
    if (!_WriteDomeTexture(path)) {
        std::printf("    could not write test dome texture %s\n", path.c_str());
        _RemoveTempPath(path);
        return false;
    }

    return _CheckDomeMaterialResourceTexture(
        path, VtValue(_MakeTextureMaterialNetworkMap(path)));
}

bool
TestPhysicalDomeTexturedIlluminanceUsesLightIdForMaterialResource()
{
    const std::string path = _MakeTempPath(".hdr");
    if (!_WriteDomeTexture(path)) {
        std::printf("    could not write test dome texture %s\n", path.c_str());
        _RemoveTempPath(path);
        return false;
    }

    _PhysicalLightTestDelegate delegate;
    _SetUnitEmission(&delegate);
    delegate.Set(HdLightTokens->photometricIlluminance, VtValue(300.0f));
    delegate.SetMaterialResource(
        SdfPath("/OtherLight"),
        VtValue(_MakeTextureMaterialNetwork2(path)));

    const float textureFactor = HdLight::DomeTextureIlluminanceFactor(
        &delegate, _physicalLightPath);
    const float scale = _PhysicalScale(&delegate, HdSprimTypeTokens->domeLight);
    _RemoveTempPath(path);

    const float texturelessFactor = 1.0f / static_cast<float>(M_PI);
    if (!_IsClose(textureFactor, texturelessFactor, 1e-5f)) {
        std::printf("    expected material lookup miss to use textureless factor %f, got %f\n",
                    texturelessFactor, textureFactor);
        return false;
    }
    const float expected = 300.0f / static_cast<float>(M_PI);
    if (!_IsClose(scale, expected, 1e-5f)) {
        std::printf("    expected material lookup miss dome scale %f, got %f\n",
                    expected, scale);
        return false;
    }
    return true;
}

bool
TestDomeDistributionComputesPhysicalIlluminanceIntegral()
{
    HdEmbree_LightTexture texture;
    texture.pixels = {
        GfVec3f(1.0f), GfVec3f(1.0f),
        GfVec3f(5.0f), GfVec3f(5.0f),
    };
    texture.width = 2;
    texture.height = 2;
    texture.colorSpaceName = GfColorSpaceNames->LinearRec709;

    HdEmbreeBuildDomeLightSamplingDistribution(&texture);

    const float expected = static_cast<float>(M_PI);
    if (!_IsClose(texture.upperHemisphereIlluminance, expected, 1e-5f)) {
        std::printf("    expected upper hemisphere illuminance %f, got %f\n",
                    expected, texture.upperHemisphereIlluminance);
        return false;
    }
    return true;
}

bool
TestDomeDistributionComputesNonFallbackPhysicalIlluminanceIntegral()
{
    HdEmbree_LightTexture texture;
    texture.pixels = {
        GfVec3f(2.0f), GfVec3f(4.0f),
        GfVec3f(100.0f), GfVec3f(100.0f),
    };
    texture.width = 2;
    texture.height = 2;
    texture.colorSpaceName = GfColorSpaceNames->LinearRec709;

    HdEmbreeBuildDomeLightSamplingDistribution(&texture);

    const float expected = 3.0f * static_cast<float>(M_PI);
    if (!_IsClose(texture.upperHemisphereIlluminance, expected, 1e-5f)) {
        std::printf("    expected non-fallback upper hemisphere illuminance %f, got %f\n",
                    expected, texture.upperHemisphereIlluminance);
        return false;
    }
    return true;
}

bool
TestDomeDistributionRespectsTextureColorSpace()
{
    HdEmbree_LightTexture texture;
    texture.pixels = {GfVec3f(0.5f)};
    texture.width = 1;
    texture.height = 1;
    texture.colorSpaceName = GfColorSpaceNames->G22Rec709;

    HdEmbreeBuildDomeLightSamplingDistribution(&texture);

    const float expectedLuminance = std::pow(0.5f, 2.2f);
    const float measuredLuminance = texture.weightSum * 0.5f;
    if (!_IsClose(measuredLuminance, expectedLuminance, 1e-3f)) {
        std::printf(
            "    expected gamma-aware luminance %f, got %f\n",
            expectedLuminance,
            measuredLuminance);
        return false;
    }

    return true;
}

bool
TestDomeDirectionalPdfPrefersBrightTexel()
{
    const HdEmbree_LightData light = _MakeDomeLight(
        {
            GfVec3f(1.0f), GfVec3f(40.0f), GfVec3f(1.0f), GfVec3f(1.0f),
            GfVec3f(1.0f), GfVec3f(1.0f),  GfVec3f(1.0f), GfVec3f(1.0f)
        },
        4,
        2);

    const GfVec3f brightDir =
        _LatLongUvToDirection((1.0f + 0.5f) / 4.0f, (0.0f + 0.5f) / 2.0f);
    const GfVec3f darkDir =
        _LatLongUvToDirection((2.0f + 0.5f) / 4.0f, (0.0f + 0.5f) / 2.0f);

    const auto bright =
        HdEmbreeLightSampler::EvaluateDomeLightDirection(light, brightDir);
    const auto dark =
        HdEmbreeLightSampler::EvaluateDomeLightDirection(light, darkDir);

    const float brightPdf = (bright.invPdfW > 0.0f) ? (1.0f / bright.invPdfW) : 0.0f;
    const float darkPdf = (dark.invPdfW > 0.0f) ? (1.0f / dark.invPdfW) : 0.0f;
    if (!(brightPdf > darkPdf * 10.0f)) {
        std::printf("    expected bright texel PDF to dominate: bright=%f dark=%f\n",
                    brightPdf, darkPdf);
        return false;
    }

    return true;
}

bool
TestDomeSampleMatchesDirectionalEvaluation()
{
    const HdEmbree_LightData light = _MakeDomeLight(
        {
            GfVec3f(1.0f), GfVec3f(8.0f), GfVec3f(2.0f), GfVec3f(1.0f),
            GfVec3f(1.0f), GfVec3f(3.0f), GfVec3f(1.0f), GfVec3f(6.0f)
        },
        4,
        2);

    const std::vector<GfVec2f> samples = {
        GfVec2f(0.1f, 0.2f),
        GfVec2f(0.8f, 0.3f),
        GfVec2f(0.4f, 0.7f),
        GfVec2f(0.95f, 0.95f),
    };

    for (const GfVec2f& u : samples) {
        const auto sampled = HdEmbreeLightSampler::GetLightSample(
            light, GfVec3f(0.0f), GfVec3f::YAxis(), u[0], u[1]);
        const auto evaluated = HdEmbreeLightSampler::EvaluateDomeLightDirection(
            light, sampled.wI);

        if (!_IsClose(sampled.Li, evaluated.Li, 1e-5f)) {
            std::printf("    sampled/evaluated Li mismatch\n");
            return false;
        }
        if (!_IsClose(sampled.invPdfW, evaluated.invPdfW, 1e-4f)) {
            std::printf("    sampled/evaluated invPdf mismatch: %f vs %f\n",
                        sampled.invPdfW, evaluated.invPdfW);
            return false;
        }
    }

    return true;
}

bool
TestDomeReflectionHemisphereSampleUsesHemispherePdf()
{
    const HdEmbree_LightData light = _MakeDomeLight({}, 0, 0);
    const GfVec3f normal = GfVec3f::YAxis();
    const auto sampled = HdEmbreeLightSampler::GetLightSample(
        light,
        GfVec3f(0.0f),
        normal,
        0.25f,
        0.5f,
        HdEmbreeLightSampler::SamplingMode::ReflectionHemisphere);

    if (!sampled.valid) {
        std::printf("    expected valid hemisphere sample\n");
        return false;
    }
    if (!(GfDot(sampled.wI, normal) > 0.0f)) {
        std::printf("    sample was outside the reflection hemisphere\n");
        return false;
    }

    const float pdfW =
        (sampled.invPdfW > 0.0f) ? (1.0f / sampled.invPdfW) : 0.0f;
    const float expectedPdf = 1.0f / (2.0f * static_cast<float>(M_PI));
    if (!_IsClose(pdfW, expectedPdf, 1e-6f)) {
        std::printf("    expected hemisphere pdf %f, got %f\n",
                    expectedPdf, pdfW);
        return false;
    }

    return true;
}

bool
TestDomeReflectionHemisphereDirectionalPdf()
{
    const HdEmbree_LightData light = _MakeDomeLight({}, 0, 0);
    const GfVec3f normal = GfVec3f::YAxis();
    const auto above = HdEmbreeLightSampler::EvaluateDomeLightDirection(
        light,
        GfVec3f::YAxis(),
        normal,
        HdEmbreeLightSampler::SamplingMode::ReflectionHemisphere);
    const auto below = HdEmbreeLightSampler::EvaluateDomeLightDirection(
        light,
        -GfVec3f::YAxis(),
        normal,
        HdEmbreeLightSampler::SamplingMode::ReflectionHemisphere);

    if (!above.valid) {
        std::printf("    expected direction above the surface to be valid\n");
        return false;
    }
    const float abovePdf =
        (above.invPdfW > 0.0f) ? (1.0f / above.invPdfW) : 0.0f;
    const float expectedPdf = 1.0f / (2.0f * static_cast<float>(M_PI));
    if (!_IsClose(abovePdf, expectedPdf, 1e-6f)) {
        std::printf("    expected hemisphere directional pdf %f, got %f\n",
                    expectedPdf, abovePdf);
        return false;
    }
    if (below.valid || below.invPdfW != 0.0f) {
        std::printf("    expected direction below the surface to have zero pdf\n");
        return false;
    }

    return true;
}

bool
TestDomeReflectionHemisphereSampleMatchesDirectionalEvaluation()
{
    const HdEmbree_LightData light = _MakeDomeLight(
        {
            GfVec3f(1.0f), GfVec3f(8.0f), GfVec3f(2.0f), GfVec3f(1.0f),
            GfVec3f(1.0f), GfVec3f(3.0f), GfVec3f(1.0f), GfVec3f(6.0f)
        },
        4,
        2);
    const GfVec3f normal = GfVec3f::YAxis();
    const std::vector<GfVec2f> samples = {
        GfVec2f(0.1f, 0.2f),
        GfVec2f(0.8f, 0.3f),
        GfVec2f(0.4f, 0.7f),
        GfVec2f(0.95f, 0.95f),
    };

    for (const GfVec2f& u : samples) {
        const auto sampled = HdEmbreeLightSampler::GetLightSample(
            light,
            GfVec3f(0.0f),
            normal,
            u[0],
            u[1],
            HdEmbreeLightSampler::SamplingMode::ReflectionHemisphere);
        const auto evaluated = HdEmbreeLightSampler::EvaluateDomeLightDirection(
            light,
            sampled.wI,
            normal,
            HdEmbreeLightSampler::SamplingMode::ReflectionHemisphere);

        if (!sampled.valid || !(GfDot(sampled.wI, normal) > 0.0f)) {
            std::printf("    expected valid hemisphere sample\n");
            return false;
        }
        if (!_IsClose(sampled.Li, evaluated.Li, 1e-5f)) {
            std::printf("    sampled/evaluated hemisphere Li mismatch\n");
            return false;
        }
        if (!_IsClose(sampled.invPdfW, evaluated.invPdfW, 1e-4f)) {
            std::printf(
                "    sampled/evaluated hemisphere invPdf mismatch: %f vs %f\n",
                sampled.invPdfW,
                evaluated.invPdfW);
            return false;
        }
    }

    return true;
}

bool
TestSphereSampleMatchesDirectionalEvaluation()
{
    const HdEmbree_LightData light =
        _MakeSphereLight(GfVec3f(0.0f, 0.0f, 4.0f), 1.0f);
    const GfVec3f position(0.0f);
    const GfVec3f normal = GfVec3f::ZAxis();
    const std::vector<GfVec2f> samples = {
        GfVec2f(0.1f, 0.2f),
        GfVec2f(0.4f, 0.7f),
        GfVec2f(0.9f, 0.95f),
    };

    const float cosThetaMax = std::sqrt(1.0f - 1.0f / 16.0f);
    const float expectedInvPdfW =
        2.0f * static_cast<float>(M_PI) * (1.0f - cosThetaMax);

    for (const GfVec2f& u : samples) {
        const auto sampled = HdEmbreeLightSampler::GetLightSample(
            light, position, normal, u[0], u[1]);
        const auto evaluated = HdEmbreeLightSampler::EvaluateLightDirection(
            light, position, sampled.wI);

        if (!sampled.valid || !evaluated.valid) {
            std::printf("    expected valid sphere light samples\n");
            return false;
        }
        if (!_IsClose(sampled.Li, evaluated.Li, 1e-5f)) {
            std::printf("    sampled/evaluated sphere Li mismatch\n");
            return false;
        }
        if (!_IsClose(sampled.invPdfW, expectedInvPdfW, 1e-5f) ||
            !_IsClose(evaluated.invPdfW, expectedInvPdfW, 1e-5f)) {
            std::printf(
                "    sphere invPdf mismatch: sampled=%f evaluated=%f expected=%f\n",
                sampled.invPdfW,
                evaluated.invPdfW,
                expectedInvPdfW);
            return false;
        }
    }

    return true;
}

bool
TestDirectionalShapingDistributionPdfNormalizes()
{
    HdEmbree_Shaping shaping;
    shaping.coneAngle = 35.0f;
    shaping.coneSoftness = 0.25f;
    shaping.focus = 3.0f;
    HdEmbreeBuildDirectionalShapingDistribution(&shaping);

    if (!shaping.directionalDistribution.IsValid()) {
        std::printf("    expected valid directional shaping distribution\n");
        return false;
    }

    const HdEmbree_DirectionalShapingDistribution& distribution =
        shaping.directionalDistribution;
    constexpr int numPhi = HdEmbree_DirectionalShapingDistribution::NumPhi;
    float integral = 0.0f;
    for (int v = 0; v < distribution.NumRows(); ++v) {
        const float cellSolidAngle =
            2.0f * static_cast<float>(M_PI) *
            (distribution.rowCosThetaBounds[v] -
             distribution.rowCosThetaBounds[v + 1]) /
            static_cast<float>(numPhi);
        for (int h = 0; h < numPhi; ++h) {
            integral +=
                distribution.cellPdfW[v * numPhi + h] * cellSolidAngle;
        }
    }
    if (!_IsClose(integral, 1.0f, 1e-4f)) {
        std::printf("    directional shaping PDF integral mismatch: %f\n",
                    integral);
        return false;
    }

    if (shaping.directionalDistribution.principalDirection[2] <= 0.8f) {
        std::printf("    expected principal direction near local +Z\n");
        return false;
    }

    return true;
}

bool
TestIesDirectionalDistributionBuildsAndSamples()
{
    static const char* const iesText =
        "IESNA:LM-63-1995\n"
        "TILT=NONE\n"
        "1 1000 1 3 1 1 1 1 1 1 1 1 1\n"
        "0 45 90\n"
        "0\n"
        "100 50 10\n";

    HdEmbree_Shaping shaping;
    if (!shaping.ies.iesFile.load(iesText)) {
        std::printf("    could not load synthetic IES profile\n");
        return false;
    }
    HdEmbreeBuildDirectionalShapingDistribution(&shaping);
    if (!shaping.directionalDistribution.IsValid()) {
        std::printf("    expected valid IES directional distribution\n");
        return false;
    }
    if (shaping.directionalDistribution.peakWeight <=
        shaping.directionalDistribution.averageWeight) {
        std::printf("    expected IES peak to exceed average weight\n");
        return false;
    }

    const HdEmbree_DirectionalShapingSample sample =
        HdEmbreeSampleDirectionalShaping(shaping, 0.25f, 0.75f);
    if (!sample.valid || sample.pdfW <= 0.0f) {
        std::printf("    expected valid IES directional sample\n");
        return false;
    }

    const float evaluatedPdf =
        HdEmbreeDirectionalShapingPdf(shaping, sample.localDirection);
    if (!_IsClose(sample.pdfW, evaluatedPdf, 1e-5f)) {
        std::printf("    sampled/evaluated IES pdf mismatch: %f vs %f\n",
                    sample.pdfW,
                    evaluatedPdf);
        return false;
    }

    return true;
}

bool
TestRectPhotometricIesDividesByProjectedArea()
{
    static const char* const iesText =
        "IESNA:LM-63-1995\n"
        "TILT=NONE\n"
        "1 1000 1 3 1 1 1 1 1 1 1 1 1\n"
        "0 45 90\n"
        "0\n"
        "100 50 10\n";

    HdEmbree_LightData light =
        _MakeRectLight(GfVec3f(0.0f, 0.0f, 4.0f), 2.0f, 2.0f);
    light.physicalScale = 3.0f;
    light.shaping.ies.convertCandelaToLuminance = true;
    light.shaping.ies.physicalArea = 4.0f;
    if (!light.shaping.ies.iesFile.load(iesText)) {
        std::printf("    could not load synthetic IES profile\n");
        return false;
    }

    const GfVec3f position(0.0f);
    GfVec3f direction(0.5f, 0.0f, 4.0f);
    direction.Normalize();

    const auto evaluated = HdEmbreeLightSampler::EvaluateLightDirection(
        light, position, direction);
    if (!evaluated.valid) {
        std::printf("    expected rect IES direction to evaluate\n");
        return false;
    }

    const float pi = static_cast<float>(M_PI);
    const float cosTheta = direction[2];
    const float profileIntegral = light.shaping.ies.iesFile.power() *
        2.0f * pi;
    const float iesValue = light.shaping.ies.iesFile.eval(
        std::acos(cosTheta), 0.0f, 0.0f);
    const float expected = 3.0f * iesValue /
        (profileIntegral * light.shaping.ies.physicalArea * cosTheta);

    if (!_IsClose(evaluated.Li, GfVec3f(expected), 1e-5f)) {
        std::printf(
            "    expected projected-area IES Li %f, got (%f, %f, %f)\n",
            expected,
            evaluated.Li[0],
            evaluated.Li[1],
            evaluated.Li[2]);
        return false;
    }

    return true;
}

// Checks that every stratified directional sample is valid, lies within
// the z range [zMin, zMax] (with slack), and that the sampled PDF matches
// the PDF lookup for the sampled direction.
bool
_CheckDirectionalSamplesConfined(
    const HdEmbree_Shaping& shaping,
    float zMin,
    float zMax,
    const char* label)
{
    constexpr int numU1 = 16;
    constexpr int numU2 = 16;
    for (int i = 0; i < numU1; ++i) {
        for (int j = 0; j < numU2; ++j) {
            const float u1 = (i + 0.5f) / numU1;
            const float u2 = (j + 0.5f) / numU2;
            const HdEmbree_DirectionalShapingSample sample =
                HdEmbreeSampleDirectionalShaping(shaping, u1, u2);
            if (!sample.valid || sample.pdfW <= 0.0f) {
                std::printf("    %s: expected valid sample at u1=%f u2=%f\n",
                            label, u1, u2);
                return false;
            }
            const float z = sample.localDirection[2];
            if (z < zMin - 1e-4f || z > zMax + 1e-4f) {
                std::printf("    %s: sample outside support: z=%f\n",
                            label, z);
                return false;
            }
            const float evaluatedPdf = HdEmbreeDirectionalShapingPdf(
                shaping, sample.localDirection);
            if (!_IsClose(sample.pdfW, evaluatedPdf,
                          1e-4f * sample.pdfW)) {
                std::printf("    %s: sampled/evaluated pdf mismatch: "
                            "%f vs %f\n",
                            label, sample.pdfW, evaluatedPdf);
                return false;
            }
        }
    }
    return true;
}

// Integrates the public PDF lookup over the sphere with a Riemann sum on
// an independent grid; the result must be ~1 for any valid distribution.
bool
_CheckDirectionalPdfIntegratesToOne(
    const HdEmbree_Shaping& shaping,
    const char* label)
{
    constexpr int numZ = 20000;
    constexpr int numPhi = 16;
    const float pi = static_cast<float>(M_PI);
    double integral = 0.0;
    for (int i = 0; i < numZ; ++i) {
        const float z = 1.0f - 2.0f * (i + 0.5f) / numZ;
        const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        for (int j = 0; j < numPhi; ++j) {
            const float phi = 2.0f * pi * (j + 0.5f) / numPhi;
            const GfVec3f direction(
                r * std::cos(phi), r * std::sin(phi), z);
            integral += HdEmbreeDirectionalShapingPdf(shaping, direction);
        }
    }
    integral *= 4.0 * pi / (static_cast<double>(numZ) * numPhi);
    if (std::fabs(integral - 1.0) > 0.02) {
        std::printf("    %s: pdf integral mismatch: %f\n", label,
                    static_cast<float>(integral));
        return false;
    }
    return true;
}

bool
TestNarrowConeDirectionalDistributionSamplesWithinCone()
{
    // A hard 10 degree cone is narrower than a base distribution cell, so
    // the build must not lose it to discretization (weightSum == 0) and
    // every directional sample must land inside the cone.
    HdEmbree_Shaping shaping;
    shaping.coneAngle = 10.0f;
    shaping.coneSoftness = 0.0f;
    HdEmbreeBuildDirectionalShapingDistribution(&shaping);

    if (!shaping.directionalDistribution.IsValid()) {
        std::printf("    expected valid distribution for 10 degree cone\n");
        return false;
    }

    const float pi = static_cast<float>(M_PI);
    const float cosCone = std::cos(10.0f * pi / 180.0f);
    if (!_CheckDirectionalSamplesConfined(
            shaping, cosCone, 1.0f, "hard cone")) {
        return false;
    }

    // The PDF must be exactly zero outside the cone.
    const float thetaOutside = 12.0f * pi / 180.0f;
    const GfVec3f outsideDirection(
        std::sin(thetaOutside), 0.0f, std::cos(thetaOutside));
    const float outsidePdf =
        HdEmbreeDirectionalShapingPdf(shaping, outsideDirection);
    if (outsidePdf != 0.0f) {
        std::printf("    expected zero pdf outside cone, got %f\n",
                    outsidePdf);
        return false;
    }

    if (!_CheckDirectionalPdfIntegratesToOne(shaping, "hard cone")) {
        return false;
    }

    // A soft narrow cone must behave the same way; softness only narrows
    // the full-intensity core, so the support stays within the cone angle.
    HdEmbree_Shaping softShaping;
    softShaping.coneAngle = 10.0f;
    softShaping.coneSoftness = 0.8f;
    HdEmbreeBuildDirectionalShapingDistribution(&softShaping);
    if (!softShaping.directionalDistribution.IsValid()) {
        std::printf("    expected valid distribution for soft cone\n");
        return false;
    }
    if (!_CheckDirectionalSamplesConfined(
            softShaping, cosCone, 1.0f, "soft cone")) {
        return false;
    }

    // A degenerate zero-angle cone has no sampleable support; the build
    // must fall back to an invalid distribution rather than produce NaNs.
    HdEmbree_Shaping degenerateShaping;
    degenerateShaping.coneAngle = 0.0f;
    degenerateShaping.coneSoftness = 0.0f;
    HdEmbreeBuildDirectionalShapingDistribution(&degenerateShaping);
    if (degenerateShaping.directionalDistribution.IsValid()) {
        std::printf("    expected invalid distribution for zero cone\n");
        return false;
    }

    return true;
}

bool
TestNarrowIesBeamDirectionalDistributionIsValid()
{
    // A 1 degree IES beam is far narrower than a base distribution cell
    // and lies below the first quadrature sub-sample of the first base
    // row, so only the profile-declared row boundaries can preserve it.
    static const char* const iesText =
        "IESNA:LM-63-1995\n"
        "TILT=NONE\n"
        "1 1000 1 3 1 1 1 1 1 1 1 1 1\n"
        "0 1 180\n"
        "0\n"
        "1000 0 0\n";

    HdEmbree_Shaping shaping;
    if (!shaping.ies.iesFile.load(iesText)) {
        std::printf("    could not load synthetic IES profile\n");
        return false;
    }
    HdEmbreeBuildDirectionalShapingDistribution(&shaping);

    if (!shaping.directionalDistribution.IsValid()) {
        std::printf("    expected valid distribution for 1 degree beam\n");
        return false;
    }

    const float pi = static_cast<float>(M_PI);
    const float cosBeam = std::cos(1.0f * pi / 180.0f);
    if (!_CheckDirectionalSamplesConfined(
            shaping, cosBeam, 1.0f, "1 degree beam")) {
        return false;
    }

    const float thetaOutside = 3.0f * pi / 180.0f;
    const GfVec3f outsideDirection(
        std::sin(thetaOutside), 0.0f, std::cos(thetaOutside));
    const float outsidePdf =
        HdEmbreeDirectionalShapingPdf(shaping, outsideDirection);
    if (outsidePdf != 0.0f) {
        std::printf("    expected zero pdf outside beam, got %f\n",
                    outsidePdf);
        return false;
    }

    return true;
}

bool
TestIesAngleScaleCompressesBeamKnots()
{
    // angleScale > 0 rescales the profile toward theta == 0; a wide
    // profile compressed to a sub-degree beam is only sampleable if the
    // profile knots are remapped through the same transform the eval
    // uses. The 40 degree edge maps to 0.8 degrees with angleScale 0.02,
    // below the first quadrature sub-sample of the first base row.
    static const char* const iesText =
        "IESNA:LM-63-1995\n"
        "TILT=NONE\n"
        "1 1000 1 3 1 1 1 1 1 1 1 1 1\n"
        "0 40 180\n"
        "0\n"
        "1000 0 0\n";

    HdEmbree_Shaping shaping;
    if (!shaping.ies.iesFile.load(iesText)) {
        std::printf("    could not load synthetic IES profile\n");
        return false;
    }
    shaping.ies.angleScale = 0.02f;
    HdEmbreeBuildDirectionalShapingDistribution(&shaping);

    if (!shaping.directionalDistribution.IsValid()) {
        std::printf("    expected valid distribution for scaled beam\n");
        return false;
    }

    const float pi = static_cast<float>(M_PI);
    const float cosBeam = std::cos(0.8f * pi / 180.0f);
    return _CheckDirectionalSamplesConfined(
        shaping, cosBeam, 1.0f, "scaled beam");
}

bool
TestIesNegativeAngleScaleAnchorsBeamAtTop()
{
    // angleScale < 0 rescales the profile anchored at theta == pi; the
    // 0..40 degree profile beam lands in [179.1, 179.3] degrees with
    // angleScale -0.005, between the last quadrature sub-sample of the
    // bottom base row and the pole, so it again requires remapped knots.
    static const char* const iesText =
        "IESNA:LM-63-1995\n"
        "TILT=NONE\n"
        "1 1000 1 3 1 1 1 1 1 1 1 1 1\n"
        "0 40 180\n"
        "0\n"
        "1000 0 0\n";

    HdEmbree_Shaping shaping;
    if (!shaping.ies.iesFile.load(iesText)) {
        std::printf("    could not load synthetic IES profile\n");
        return false;
    }
    shaping.ies.angleScale = -0.005f;
    HdEmbreeBuildDirectionalShapingDistribution(&shaping);

    if (!shaping.directionalDistribution.IsValid()) {
        std::printf(
            "    expected valid distribution for negative-scale beam\n");
        return false;
    }

    const float pi = static_cast<float>(M_PI);
    const float zBeamMax = std::cos(179.1f * pi / 180.0f);
    return _CheckDirectionalSamplesConfined(
        shaping, -1.0f, zBeamMax, "negative-scale beam");
}

bool
TestRectShapingAwareSampleMatchesDirectionalEvaluation()
{
    HdEmbree_LightData light =
        _MakeRectLight(GfVec3f(0.0f, 0.0f, 4.0f), 100.0f, 100.0f);
    light.shaping.coneAngle = 25.0f;
    light.shaping.coneSoftness = 0.1f;
    HdEmbreeBuildDirectionalShapingDistribution(&light.shaping);

    const GfVec3f position(0.0f);
    const GfVec3f normal = GfVec3f::ZAxis();
    const std::vector<GfVec2f> samples = {
        GfVec2f(0.25f, 0.35f), // finite area strategy
        GfVec2f(0.75f, 0.65f), // directional shaping strategy
    };

    for (const GfVec2f& u : samples) {
        const auto sampled = HdEmbreeLightSampler::GetLightSample(
            light, position, normal, u[0], u[1]);
        if (!sampled.valid) {
            std::printf("    expected valid rect light sample\n");
            return false;
        }

        const auto evaluated = HdEmbreeLightSampler::EvaluateLightDirection(
            light, position, sampled.wI);
        if (!evaluated.valid) {
            std::printf("    expected rect sample direction to evaluate\n");
            return false;
        }
        if (!_IsClose(sampled.Li, evaluated.Li, 1e-5f)) {
            std::printf("    sampled/evaluated rect Li mismatch\n");
            return false;
        }
        if (!_IsClose(sampled.invPdfW, evaluated.invPdfW, 1e-4f)) {
            std::printf(
                "    sampled/evaluated rect invPdf mismatch: %f vs %f\n",
                sampled.invPdfW,
                evaluated.invPdfW);
            return false;
        }
    }

    return true;
}

bool
TestRectTextureOriginUsesLocalPositiveXY()
{
    HdEmbree_LightData light =
        _MakeRectLight(GfVec3f(0.0f, 0.0f, 4.0f), 2.0f, 2.0f);
    light.texture.width = 2;
    light.texture.height = 2;
    light.texture.pixels = {
        GfVec3f(1.0f, 0.0f, 0.0f),
        GfVec3f(0.0f, 1.0f, 0.0f),
        GfVec3f(0.0f, 0.0f, 1.0f),
        GfVec3f(1.0f, 1.0f, 0.0f),
    };

    const GfVec3f position(0.0f);
    const GfVec3f normal = GfVec3f::ZAxis();
    const struct {
        GfVec3f hitPoint;
        GfVec2f sampleUv;
        GfVec3f expectedLi;
    } cases[] = {
        {GfVec3f(0.5f, 0.5f, 4.0f),
         GfVec2f(0.75f, 0.75f),
         GfVec3f(1.0f, 0.0f, 0.0f)},
        {GfVec3f(-0.5f, 0.5f, 4.0f),
         GfVec2f(0.25f, 0.75f),
         GfVec3f(0.0f, 1.0f, 0.0f)},
        {GfVec3f(0.5f, -0.5f, 4.0f),
         GfVec2f(0.75f, 0.25f),
         GfVec3f(0.0f, 0.0f, 1.0f)},
        {GfVec3f(-0.5f, -0.5f, 4.0f),
         GfVec2f(0.25f, 0.25f),
         GfVec3f(1.0f, 1.0f, 0.0f)},
    };

    for (const auto& testCase : cases) {
        const GfVec3f direction =
            (testCase.hitPoint - position).GetNormalized();
        const auto evaluated = HdEmbreeLightSampler::EvaluateLightDirection(
            light, position, direction);
        if (!evaluated.valid) {
            std::printf("    expected textured rect direction to evaluate\n");
            return false;
        }
        if (!_IsClose(evaluated.Li, testCase.expectedLi, 1e-5f)) {
            std::printf(
                "    expected evaluated Li (%f, %f, %f), got (%f, %f, %f)\n",
                testCase.expectedLi[0],
                testCase.expectedLi[1],
                testCase.expectedLi[2],
                evaluated.Li[0],
                evaluated.Li[1],
                evaluated.Li[2]);
            return false;
        }

        const auto sampled = HdEmbreeLightSampler::GetLightSample(
            light, position, normal, testCase.sampleUv[0], testCase.sampleUv[1]);
        if (!sampled.valid) {
            std::printf("    expected textured rect sample to be valid\n");
            return false;
        }
        if (!_IsClose(sampled.Li, testCase.expectedLi, 1e-5f)) {
            std::printf(
                "    expected sampled Li (%f, %f, %f), got (%f, %f, %f)\n",
                testCase.expectedLi[0],
                testCase.expectedLi[1],
                testCase.expectedLi[2],
                sampled.Li[0],
                sampled.Li[1],
                sampled.Li[2]);
            return false;
        }
    }

    return true;
}

bool
TestRectFocusDirectionalSampleFoldsToEmissionHemisphere()
{
    HdEmbree_LightData light =
        _MakeRectLight(GfVec3f(0.0f, 0.0f, 4.0f), 100.0f, 100.0f);
    light.shaping.focus = 4.0f;
    HdEmbreeBuildDirectionalShapingDistribution(&light.shaping);

    float samplerU1 = 0.0f;
    bool foundBackHemisphereProposal = false;
    for (float shapingU1 : {0.55f, 0.65f, 0.75f, 0.85f, 0.95f}) {
        const HdEmbree_DirectionalShapingSample proposal =
            HdEmbreeSampleDirectionalShaping(light.shaping, shapingU1, 0.37f);
        if (proposal.valid && proposal.localDirection[2] < 0.0f) {
            samplerU1 = 0.5f + 0.5f * shapingU1;
            foundBackHemisphereProposal = true;
            break;
        }
    }

    if (!foundBackHemisphereProposal) {
        std::printf("    expected to find a focus proposal behind local +Z\n");
        return false;
    }

    const GfVec3f position(0.0f);
    const auto sampled = HdEmbreeLightSampler::GetLightSample(
        light, position, GfVec3f::ZAxis(), samplerU1, 0.37f);
    if (!sampled.valid || sampled.wI[2] <= 0.0f) {
        std::printf("    expected folded rect focus sample to hit +Z side\n");
        return false;
    }

    const auto evaluated = HdEmbreeLightSampler::EvaluateLightDirection(
        light, position, sampled.wI);
    if (!evaluated.valid) {
        std::printf("    expected folded rect focus direction to evaluate\n");
        return false;
    }
    if (!_IsClose(sampled.Li, evaluated.Li, 1e-5f)) {
        std::printf("    sampled/evaluated folded rect Li mismatch\n");
        return false;
    }
    if (!_IsClose(sampled.invPdfW, evaluated.invPdfW, 1e-4f)) {
        std::printf(
            "    sampled/evaluated folded rect invPdf mismatch: %f vs %f\n",
            sampled.invPdfW,
            evaluated.invPdfW);
        return false;
    }

    return true;
}

bool
TestDiskShapingAwareSampleMatchesDirectionalEvaluation()
{
    HdEmbree_LightData light =
        _MakeDiskLight(GfVec3f(0.0f, 0.0f, 4.0f), 50.0f);
    light.shaping.coneAngle = 25.0f;
    light.shaping.coneSoftness = 0.1f;
    HdEmbreeBuildDirectionalShapingDistribution(&light.shaping);

    const GfVec3f position(0.0f);
    const GfVec3f normal = GfVec3f::ZAxis();
    const std::vector<GfVec2f> samples = {
        GfVec2f(0.25f, 0.35f),
        GfVec2f(0.75f, 0.65f),
    };

    for (const GfVec2f& u : samples) {
        const auto sampled = HdEmbreeLightSampler::GetLightSample(
            light, position, normal, u[0], u[1]);
        if (!sampled.valid) {
            std::printf("    expected valid disk light sample\n");
            return false;
        }

        const auto evaluated = HdEmbreeLightSampler::EvaluateLightDirection(
            light, position, sampled.wI);
        if (!evaluated.valid) {
            std::printf("    expected disk sample direction to evaluate\n");
            return false;
        }
        if (!_IsClose(sampled.Li, evaluated.Li, 1e-5f)) {
            std::printf("    sampled/evaluated disk Li mismatch\n");
            return false;
        }
        if (!_IsClose(sampled.invPdfW, evaluated.invPdfW, 1e-4f)) {
            std::printf(
                "    sampled/evaluated disk invPdf mismatch: %f vs %f\n",
                sampled.invPdfW,
                evaluated.invPdfW);
            return false;
        }
    }

    return true;
}

bool
TestDistantDeltaSamplesLocalPositiveZ()
{
    const HdEmbree_LightData light = _MakeDistantLight(0.0f);

    const auto sampled = HdEmbreeLightSampler::GetLightSample(
        light,
        GfVec3f(0.0f),
        GfVec3f::ZAxis(),
        0.37f,
        0.91f);
    if (!sampled.valid || !sampled.delta) {
        std::printf("    expected valid delta distant light sample\n");
        return false;
    }
    if (!_IsClose(sampled.wI, GfVec3f::ZAxis(), 1e-6f)) {
        std::printf("    expected local +Z sample direction, got (%f, %f, %f)\n",
                    sampled.wI[0], sampled.wI[1], sampled.wI[2]);
        return false;
    }
    if (!_IsClose(sampled.invPdfW, 1.0f, 1e-6f)) {
        std::printf("    expected unit delta inverse pdf, got %f\n",
                    sampled.invPdfW);
        return false;
    }

    const auto evaluated = HdEmbreeLightSampler::EvaluateLightDirection(
        light, GfVec3f(0.0f), GfVec3f::ZAxis());
    const auto opposite = HdEmbreeLightSampler::EvaluateLightDirection(
        light, GfVec3f(0.0f), -GfVec3f::ZAxis());
    if (!evaluated.valid || !evaluated.delta || opposite.valid) {
        std::printf("    expected only the +Z delta direction to evaluate\n");
        return false;
    }

    return true;
}

bool
TestDistantConeSampleMatchesDirectionalEvaluation()
{
    const HdEmbree_LightData light = _MakeDistantLight(60.0f);
    const float thetaMax = 0.5f * 60.0f *
        static_cast<float>(M_PI) / 180.0f;
    const float expectedInvPdfW =
        2.0f * static_cast<float>(M_PI) * (1.0f - std::cos(thetaMax));

    const std::vector<GfVec2f> samples = {
        GfVec2f(0.0f, 0.0f),
        GfVec2f(0.25f, 0.5f),
        GfVec2f(0.8f, 0.9f),
    };

    for (const GfVec2f& u : samples) {
        const auto sampled = HdEmbreeLightSampler::GetLightSample(
            light, GfVec3f(0.0f), GfVec3f::ZAxis(), u[0], u[1]);
        const auto evaluated = HdEmbreeLightSampler::EvaluateLightDirection(
            light, GfVec3f(0.0f), sampled.wI);

        if (!sampled.valid || sampled.delta || !evaluated.valid ||
            evaluated.delta) {
            std::printf("    expected valid non-delta distant cone samples\n");
            return false;
        }
        if (!_IsClose(sampled.Li, evaluated.Li, 1e-5f)) {
            std::printf("    sampled/evaluated distant Li mismatch\n");
            return false;
        }
        if (!_IsClose(sampled.invPdfW, expectedInvPdfW, 1e-5f) ||
            !_IsClose(evaluated.invPdfW, expectedInvPdfW, 1e-5f)) {
            std::printf(
                "    distant invPdf mismatch: sampled=%f evaluated=%f expected=%f\n",
                sampled.invPdfW,
                evaluated.invPdfW,
                expectedInvPdfW);
            return false;
        }
    }

    return true;
}


bool
TestDistantPhotometricNormalizeClampsPastHemisphere()
{
    HdEmbree_LightData light = _MakeDistantLight(240.0f);
    light.normalize = true;
    light.physicalScale = 100.0f;
    light.positivePhotometricIlluminance = true;

    const auto sampled = HdEmbreeLightSampler::GetLightSample(
        light, GfVec3f(0.0f), GfVec3f::ZAxis(), 0.5f, 0.25f);

    const GfVec3f expected(100.0f / static_cast<float>(M_PI));
    if (!sampled.valid || !_IsClose(sampled.Li, expected, 1e-5f)) {
        std::printf(
            "    expected photometric normalized distant Li %f, got (%f, %f, %f)\n",
            expected[0],
            sampled.Li[0],
            sampled.Li[1],
            sampled.Li[2]);
        return false;
    }
    return true;
}

bool
TestDistantNormalizeDoesNotClampNonPhotometricWideAngle()
{
    HdEmbree_LightData light = _MakeDistantLight(240.0f);
    light.normalize = true;
    light.intensity = 10.0f;

    const auto sampled = HdEmbreeLightSampler::GetLightSample(
        light, GfVec3f(0.0f), GfVec3f::ZAxis(), 0.5f, 0.25f);

    const float thetaMax = 0.5f * 240.0f *
        static_cast<float>(M_PI) / 180.0f;
    const float sinTheta = std::sin(thetaMax);
    const float sizeFactor =
        (2.0f - sinTheta * sinTheta) * static_cast<float>(M_PI);
    const GfVec3f expected(10.0f / sizeFactor);
    if (!sampled.valid || !_IsClose(sampled.Li, expected, 1e-5f)) {
        std::printf(
            "    expected non-photometric wide distant Li %f, got (%f, %f, %f)\n",
            expected[0],
            sampled.Li[0],
            sampled.Li[1],
            sampled.Li[2]);
        return false;
    }

    return true;
}

bool
TestDistantNormalizeUsesUsdLuxSizeFactor()
{
    HdEmbree_LightData light = _MakeDistantLight(60.0f);
    light.normalize = true;
    light.intensity = 10.0f;

    const auto sampled = HdEmbreeLightSampler::GetLightSample(
        light, GfVec3f(0.0f), GfVec3f::ZAxis(), 0.5f, 0.25f);

    const float thetaMax = 0.5f * 60.0f *
        static_cast<float>(M_PI) / 180.0f;
    const float sinTheta = std::sin(thetaMax);
    const float sizeFactor =
        sinTheta * sinTheta * static_cast<float>(M_PI);
    const GfVec3f expected(10.0f / sizeFactor);
    if (!sampled.valid || !_IsClose(sampled.Li, expected, 1e-5f)) {
        std::printf(
            "    expected normalized distant Li %f, got (%f, %f, %f)\n",
            expected[0],
            sampled.Li[0],
            sampled.Li[1],
            sampled.Li[2]);
        return false;
    }

    return true;
}

bool
TestDomePdfApproximatelyNormalizes()
{
    const HdEmbree_LightData light = _MakeDomeLight(
        {
            GfVec3f(1.0f), GfVec3f(8.0f), GfVec3f(2.0f), GfVec3f(1.0f),
            GfVec3f(1.0f), GfVec3f(3.0f), GfVec3f(1.0f), GfVec3f(6.0f)
        },
        4,
        2);

    constexpr int nu = 256;
    constexpr int nv = 128;
    float integral = 0.0f;

    for (int y = 0; y < nv; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(nv);
        const float theta = static_cast<float>(M_PI) * v;
        const float jacobian =
            2.0f * static_cast<float>(M_PI) * static_cast<float>(M_PI) *
            std::sin(theta);
        for (int x = 0; x < nu; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(nu);
            const GfVec3f dir = _LatLongUvToDirection(u, v);
            const auto evaluated =
                HdEmbreeLightSampler::EvaluateDomeLightDirection(light, dir);
            const float pdfW =
                (evaluated.invPdfW > 0.0f) ? (1.0f / evaluated.invPdfW) : 0.0f;
            integral += pdfW * jacobian;
        }
    }

    integral /= static_cast<float>(nu * nv);
    if (!_IsClose(integral, 1.0f, 0.03f)) {
        std::printf("    PDF integral mismatch: %f\n", integral);
        return false;
    }

    return true;
}

} // namespace

int
main(int /*argc*/, char** /*argv*/)
{
    _Register("DomeDistributionBuildsCdfs", &TestDomeDistributionBuildsCdfs);
    _Register("PhysicalScalingDefaultsToOne",
              &TestPhysicalScalingDefaultsToOne);
    _Register("PhysicalAreaPowerRectMatchesRtxFormula",
              &TestPhysicalAreaPowerRectMatchesRtxFormula);
    _Register("PhysicalAreaPowerDiskMatchesRtxFormula",
              &TestPhysicalAreaPowerDiskMatchesRtxFormula);
    _Register("PhysicalAreaPowerSphereMatchesRtxFormula",
              &TestPhysicalAreaPowerSphereMatchesRtxFormula);
    _Register("PhysicalAreaPowerCylinderMatchesRtxFormula",
              &TestPhysicalAreaPowerCylinderMatchesRtxFormula);
    _Register("PhysicalAreaPowerUsesMetersPerUnit",
              &TestPhysicalAreaPowerUsesMetersPerUnit);
    _Register("PhysicalAreaPowerUsesTransformScale",
              &TestPhysicalAreaPowerUsesTransformScale);
    _Register("PhysicalAreaPowerUsesEmissionLuminance",
              &TestPhysicalAreaPowerUsesEmissionLuminance);
    _Register("PhysicalRectTextureUsesCombinedEmissionLuminance",
              &TestPhysicalRectTextureUsesCombinedEmissionLuminance);
    _Register("LightTextureConvertsToRenderingColorSpace",
              &TestLightTextureConvertsToRenderingColorSpace);
    _Register("PhysicalAreaPowerIesFactorReadsProfile",
              &TestPhysicalAreaPowerIesFactorReadsProfile);
    _Register("PhysicalAreaIlluminanceWinsOverPower",
              &TestPhysicalAreaIlluminanceWinsOverPower);
    _Register("PhysicalAreaIlluminanceNormalizePreservesFinalRadiance",
              &TestPhysicalAreaIlluminanceNormalizePreservesFinalRadiance);
    _Register("PhysicalAreaIlluminanceZeroDistanceFallsBackToPower",
              &TestPhysicalAreaIlluminanceZeroDistanceFallsBackToPower);
    _Register("PhysicalDistantIlluminanceMatchesRtxFormula",
              &TestPhysicalDistantIlluminanceMatchesRtxFormula);
    _Register("PhysicalDistantIlluminanceClampsPastHemisphere",
              &TestPhysicalDistantIlluminanceClampsPastHemisphere);
    _Register("PhysicalDomeTexturelessIlluminanceMatchesRtxFormula",
              &TestPhysicalDomeTexturelessIlluminanceMatchesRtxFormula);
    _Register("DomeDistributionComputesPhysicalIlluminanceIntegral",
              &TestDomeDistributionComputesPhysicalIlluminanceIntegral);
    _Register("DomeDistributionComputesNonFallbackPhysicalIlluminanceIntegral",
              &TestDomeDistributionComputesNonFallbackPhysicalIlluminanceIntegral);
    _Register("PhysicalDomeTexturedIlluminanceReadsTextureIntegral",
              &TestPhysicalDomeTexturedIlluminanceReadsTextureIntegral);
    _Register("PhysicalDomeTexturedIlluminanceReadsMaterialResource2",
              &TestPhysicalDomeTexturedIlluminanceReadsMaterialResource2);
    _Register("PhysicalDomeTexturedIlluminanceReadsMaterialResourceMap",
              &TestPhysicalDomeTexturedIlluminanceReadsMaterialResourceMap);
    _Register("PhysicalDomeTexturedIlluminanceUsesLightIdForMaterialResource",
              &TestPhysicalDomeTexturedIlluminanceUsesLightIdForMaterialResource);
    _Register("DomeDistributionRespectsTextureColorSpace",
              &TestDomeDistributionRespectsTextureColorSpace);
    _Register("DomeDirectionalPdfPrefersBrightTexel",
              &TestDomeDirectionalPdfPrefersBrightTexel);
    _Register("DomeSampleMatchesDirectionalEvaluation",
              &TestDomeSampleMatchesDirectionalEvaluation);
    _Register("DomeReflectionHemisphereSampleUsesHemispherePdf",
              &TestDomeReflectionHemisphereSampleUsesHemispherePdf);
    _Register("DomeReflectionHemisphereDirectionalPdf",
              &TestDomeReflectionHemisphereDirectionalPdf);
    _Register("DomeReflectionHemisphereSampleMatchesDirectionalEvaluation",
              &TestDomeReflectionHemisphereSampleMatchesDirectionalEvaluation);
    _Register("DomePdfApproximatelyNormalizes",
              &TestDomePdfApproximatelyNormalizes);
    _Register("DirectionalShapingDistributionPdfNormalizes",
              &TestDirectionalShapingDistributionPdfNormalizes);
    _Register("IesDirectionalDistributionBuildsAndSamples",
              &TestIesDirectionalDistributionBuildsAndSamples);
    _Register("RectPhotometricIesDividesByProjectedArea",
              &TestRectPhotometricIesDividesByProjectedArea);
    _Register("NarrowConeDirectionalDistributionSamplesWithinCone",
              &TestNarrowConeDirectionalDistributionSamplesWithinCone);
    _Register("NarrowIesBeamDirectionalDistributionIsValid",
              &TestNarrowIesBeamDirectionalDistributionIsValid);
    _Register("IesAngleScaleCompressesBeamKnots",
              &TestIesAngleScaleCompressesBeamKnots);
    _Register("IesNegativeAngleScaleAnchorsBeamAtTop",
              &TestIesNegativeAngleScaleAnchorsBeamAtTop);
    _Register("RectShapingAwareSampleMatchesDirectionalEvaluation",
              &TestRectShapingAwareSampleMatchesDirectionalEvaluation);
    _Register("RectTextureOriginUsesLocalPositiveXY",
              &TestRectTextureOriginUsesLocalPositiveXY);
    _Register("RectFocusDirectionalSampleFoldsToEmissionHemisphere",
              &TestRectFocusDirectionalSampleFoldsToEmissionHemisphere);
    _Register("DiskShapingAwareSampleMatchesDirectionalEvaluation",
              &TestDiskShapingAwareSampleMatchesDirectionalEvaluation);
    _Register("SphereSampleMatchesDirectionalEvaluation",
              &TestSphereSampleMatchesDirectionalEvaluation);
    _Register("DistantDeltaSamplesLocalPositiveZ",
              &TestDistantDeltaSamplesLocalPositiveZ);
    _Register("DistantConeSampleMatchesDirectionalEvaluation",
              &TestDistantConeSampleMatchesDirectionalEvaluation);
    _Register("DistantPhotometricNormalizeClampsPastHemisphere",
              &TestDistantPhotometricNormalizeClampsPastHemisphere);
    _Register("DistantNormalizeDoesNotClampNonPhotometricWideAngle",
              &TestDistantNormalizeDoesNotClampNonPhotometricWideAngle);
    _Register("DistantNormalizeUsesUsdLuxSizeFactor",
              &TestDistantNormalizeUsesUsdLuxSizeFactor);

    for (const auto& entry : _Tests()) {
        ++_totalTests;
        std::printf("  [RUN ] %s\n", entry.name.c_str());
        bool passed = false;
        try {
            passed = entry.fn();
        } catch (const std::exception& e) {
            std::printf("  [EXCEPTION] %s: %s\n", entry.name.c_str(), e.what());
        }

        if (passed) {
            std::printf("  [PASS] %s\n", entry.name.c_str());
        } else {
            std::printf("  [FAIL] %s\n", entry.name.c_str());
            ++_failedTests;
        }
    }

    std::printf("\n%d/%d tests passed.\n", _totalTests - _failedTests, _totalTests);
    if (_failedTests > 0) {
        return 1;
    }
    return 0;
}
