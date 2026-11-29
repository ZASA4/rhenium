// RHENIUM v1.0 — LiquidSquircleSDF.metal
// G3 continuous-curvature superellipse SDF with polynomial smooth-min (smin)
// liquid coalescence powering DynamicOpticalCapsule and MorphingSpatialDock.

#include <metal_stdlib>
using namespace metal;

struct SquircleCoalescenceUniforms {
    float2 resolution;
    float2 primaryCenterPx;
    float2 primaryHalfSizePx;
    float2 blobCenterPx;        // Active / hovered magnetic pill coalescing into capsule/dock
    float2 blobHalfSizePx;
    float  cornerRadiusPx;
    float  sminRadiusPx;        // Liquid bridge tension radius
    float  squircleExponent;
    float  time;
    float4 primaryAccent;
    float4 secondaryAccent;
};

struct SquircleVertOut {
    float4 position [[position]];
    float2 uv;
};

static inline float g3SquircleSDF(float2 p, float2 halfSize, float r, float n) {
    float rr = min(r, min(halfSize.x, halfSize.y) - 0.5);
    float2 q = abs(p) - (halfSize - float2(rr));
    float2 qPos = max(q, float2(0.0));
    float lp = pow(pow(qPos.x, n) + pow(qPos.y, n), 1.0 / max(2.0, n));
    return lp + min(max(q.x, q.y), 0.0) - rr;
}

// Cubic polynomial smooth-minimum for C2 continuous liquid coalescence
static inline float sminCubic(float a, float b, float k) {
    float kk = max(k, 0.001);
    float h = max(kk - abs(a - b), 0.0) / kk;
    return min(a, b) - h * h * h * kk * (1.0 / 6.0);
}

vertex SquircleVertOut liquidSquircleVertex(uint vid [[vertex_id]]) {
    const float2 pos[4] = {
        float2(-1.0, -1.0), float2(1.0, -1.0),
        float2(-1.0,  1.0), float2(1.0,  1.0)
    };
    const float2 uvs[4] = {
        float2(0.0, 1.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 0.0)
    };
    SquircleVertOut o;
    o.position = float4(pos[vid], 0.0, 1.0);
    o.uv = uvs[vid];
    return o;
}

fragment float4 liquidSquircleFragment(
    SquircleVertOut in [[stage_in]],
    constant SquircleCoalescenceUniforms &u [[buffer(0)]]
) {
    float2 px = in.uv * u.resolution;
    float dMain = g3SquircleSDF(px - u.primaryCenterPx, u.primaryHalfSizePx, u.cornerRadiusPx, u.squircleExponent);
    float dBlob = g3SquircleSDF(px - u.blobCenterPx, u.blobHalfSizePx, min(u.cornerRadiusPx, u.blobHalfSizePx.y), u.squircleExponent);

    float dMerged = sminCubic(dMain, dBlob, u.sminRadiusPx);
    float fillMask = 1.0 - smoothstep(-0.7, 0.8, dMerged);
    if (fillMask <= 0.002) {
        discard_fragment();
    }

    float blobInfluence = exp(-max(dBlob, 0.0) * 0.055);
    float3 baseObsidian = mix(float3(0.031, 0.041, 0.058), float3(0.062, 0.082, 0.110), 1.0 - in.uv.y);
    float3 mercuryTint = mix(u.secondaryAccent.rgb, u.primaryAccent.rgb, 0.5 + 0.5 * sin(u.time * 1.1));

    // Specular perimeter & top catchlight along coalesced contour
    float rim = exp(-abs(dMerged) * 0.9);
    float topHighlight = rim * saturate(1.2 - in.uv.y * 2.4) * 0.55;
    float blobCoreGlow = exp(-max(dBlob + 4.0, 0.0) * 0.10) * 0.26;

    float3 col = baseObsidian
               + mercuryTint * (blobCoreGlow + rim * (0.28 + 0.35 * blobInfluence))
               + float3(0.94, 0.98, 1.0) * topHighlight;

    return float4(saturate(col), fillMask * 0.94);
}
