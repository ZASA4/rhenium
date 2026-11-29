// RHENIUM v1.0 — LiquidGlassPixelEffect.metal
// Pixel-bound Snell's Law (IOR=1.48) refraction, Cauchy RGB bevel dispersion,
// cursor-velocity Schlick-Fresnel specular rim lighting, and anisotropic micro-grain
// sampling the live Dual-Kawase blurred backdrop pyramid.

#include <metal_stdlib>
using namespace metal;

struct LiquidGlassUniforms {
    float2 resolution;
    float2 cursorUV;
    float2 cursorVelocity;
    float  time;
    float  ior;                 // Default 1.48 (borosilicate optical glass)
    float  fresnelPower;        // Default 3.40
    float  chromaticDispersion; // Default 0.014
    float  kawaseDepth;         // Elevation Z depth [0.1 .. 3.0]
    float  opticalGrain;        // Micro-anisotropic surface grain
    float  squircleExponent;    // G3 superellipse p-norm (~4.4)
    float  cornerRadiusPx;      // Concentric squircle corner radius
    float4 tintRGBA;            // Precision accent edge tint
};

struct GlassQuadOut {
    float4 position [[position]];
    float2 uv;
};

static inline float lpSuperellipseSDF(float2 p, float2 halfSize, float radius, float expN) {
    float2 q = abs(p) - (halfSize - float2(radius));
    float2 qPos = max(q, float2(0.0));
    float lp = pow(pow(qPos.x, expN) + pow(qPos.y, expN), 1.0 / max(2.0, expN));
    return lp + min(max(q.x, q.y), 0.0) - radius;
}

static inline float anisotropicHash(float2 p) {
    float3 p3 = fract(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

vertex GlassQuadOut liquidGlassVertex(uint vid [[vertex_id]]) {
    const float2 positions[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0)
    };
    const float2 uvs[4] = {
        float2(0.0, 1.0),
        float2(1.0, 1.0),
        float2(0.0, 0.0),
        float2(1.0, 0.0)
    };
    GlassQuadOut out;
    out.position = float4(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

fragment float4 liquidGlassFragment(
    GlassQuadOut in [[stage_in]],
    constant LiquidGlassUniforms &u [[buffer(0)]],
    texture2d<float, access::sample> backdropTex [[texture(0)]]
) {
    constexpr sampler linearClamp(coord::normalized, address::clamp_to_edge, filter::linear);

    float2 res = max(u.resolution, float2(16.0));
    float2 halfSize = res * 0.5;
    float2 pixelPos = (in.uv - 0.5) * res;
    float r = clamp(u.cornerRadiusPx, 4.0, min(halfSize.x, halfSize.y) - 1.0);

    // G3 Concentric Squircle Signed Distance Field
    float d = lpSuperellipseSDF(pixelPos, halfSize - 1.0, r, u.squircleExponent);
    float alphaMask = 1.0 - smoothstep(-0.65, 0.85, d);
    if (alphaMask <= 0.002) {
        discard_fragment();
    }

    // Bevel thickness band near perimeter generates curved glass normal N(x,y,z)
    float bevelWidth = clamp(18.0 + u.kawaseDepth * 6.0, 10.0, 38.0);
    float bevelFactor = saturate(1.0 - (-d / bevelWidth));
    float eps = 1.5;
    float dx = lpSuperellipseSDF(pixelPos + float2(eps, 0.0), halfSize - 1.0, r, u.squircleExponent)
             - lpSuperellipseSDF(pixelPos - float2(eps, 0.0), halfSize - 1.0, r, u.squircleExponent);
    float dy = lpSuperellipseSDF(pixelPos + float2(0.0, eps), halfSize - 1.0, r, u.squircleExponent)
             - lpSuperellipseSDF(pixelPos - float2(0.0, eps), halfSize - 1.0, r, u.squircleExponent);
    float2 grad2D = normalize(float2(dx, dy) + float2(1e-5));

    float slope = bevelFactor * bevelFactor * 0.78;
    float3 normal = normalize(float3(grad2D * slope, sqrt(max(0.05, 1.0 - dot(grad2D * slope, grad2D * slope)))));
    float3 incident = float3(0.0, 0.0, -1.0);

    // True 3D Snell's Law refraction with Cauchy wavelength dispersion across R, G, B
    float etaBase = 1.0 / max(1.05, u.ior);
    float disp = u.chromaticDispersion * (0.35 + 0.65 * bevelFactor);
    float3 refrR = refract(incident, normal, etaBase - disp);
    float3 refrG = refract(incident, normal, etaBase);
    float3 refrB = refract(incident, normal, etaBase + disp);

    float refractScale = (0.045 + 0.025 * u.kawaseDepth);
    float2 uvR = clamp(in.uv + refrR.xy * refractScale, 0.002, 0.998);
    float2 uvG = clamp(in.uv + refrG.xy * refractScale, 0.002, 0.998);
    float2 uvB = clamp(in.uv + refrB.xy * refractScale, 0.002, 0.998);

    float3 refractedBackdrop = float3(
        backdropTex.sample(linearClamp, uvR).r,
        backdropTex.sample(linearClamp, uvG).g,
        backdropTex.sample(linearClamp, uvB).b
    );

    // Machined obsidian titanium substrate blend (#07090D .. #0E1218)
    float3 obsidianBase = mix(float3(0.027, 0.035, 0.051), float3(0.055, 0.071, 0.094), 1.0 - in.uv.y);
    float3 glassBody = mix(obsidianBase, refractedBackdrop, 0.44);

    // Schlick-Fresnel specular reflectance modulated by cursor proximity and cursor velocity
    float cosTheta = saturate(dot(-incident, normal));
    float r0 = pow((1.0 - u.ior) / (1.0 + u.ior), 2.0);
    float fresnel = r0 + (1.0 - r0) * pow(1.0 - cosTheta, u.fresnelPower);

    float cursorDist = length((in.uv - u.cursorUV) * float2(res.x / max(res.y, 1.0), 1.0));
    float velBoost = 1.0 + min(1.35, length(u.cursorVelocity) * 0.0012);
    float cursorSheen = exp(-cursorDist * 3.1) * 0.24 * velBoost;

    // 0.5pt top-edge specular catchlight + perimeter Fresnel rim
    float rimBand = exp(-abs(d) * 0.85);
    float topCatchlight = rimBand * saturate(1.0 - in.uv.y * 2.6) * (0.42 + 0.28 * (1.0 - abs(in.uv.x - 0.5) * 1.6));
    float3 accentGlow = u.tintRGBA.rgb * (fresnel * 0.85 + rimBand * 0.26 * u.tintRGBA.a + cursorSheen * 0.55);

    // Micro-anisotropic brushed optical grain
    float grain = (anisotropicHash(float2(pixelPos.x * 0.65, pixelPos.y * 2.1 + u.time * 0.2)) - 0.5) * u.opticalGrain;

    float3 color = glassBody
                 + accentGlow
                 + float3(0.92, 0.96, 1.0) * (topCatchlight + fresnel * 0.32 + cursorSheen * 0.28)
                 + grain;

    float finalAlpha = clamp(0.86 + rimBand * 0.14, 0.0, 1.0) * alphaMask;
    return float4(saturate(color), finalAlpha);
}
