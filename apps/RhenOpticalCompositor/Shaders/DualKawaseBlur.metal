// RHENIUM v1.0 — DualKawaseBlur.metal
// Multi-pass GPU variable-depth optical Z-elevation Dual-Kawase blur pyramid
// plus live spatial telemetry optical backdrop synthesizer over #000000 OLED void.

#include <metal_stdlib>
using namespace metal;

struct KawaseParams {
    float  time;
    float  offsetScale;
    float  memoryPressure;
    float  tsvActivity;
    float4 primaryAccent;
    float4 secondaryAccent;
};

// Pass 0: Synthesizes the live underlying spatial grid & optical light field behind glass slabs
kernel void kawaseBackdropSynthKernel(
    texture2d<float, access::write> outTex [[texture(0)]],
    constant KawaseParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = outTex.get_width();
    uint h = outTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    float2 uv = float2(gid) / float2(max(w, 1u), max(h, 1u));
    float2 centered = (uv - 0.5) * float2(float(w) / max(float(h), 1.0), 1.0);

    // Pure #000000 OLED Obsidian substrate with subtle precision instrument grid & TSV caustics
    float3 col = float3(0.0);

    float2 grid = abs(fract(centered * 11.0) - 0.5);
    float gridLine = smoothstep(0.475, 0.498, max(grid.x, grid.y));
    col += float3(0.04, 0.07, 0.10) * gridLine * 0.55;

    // Two slow moving optical energy caustic lobes (Emerald #76B900 & Cryo Cyan #38BDF8 — zero purple)
    float2 lobeA = float2(sin(p.time * 0.37) * 0.42, cos(p.time * 0.29) * 0.26);
    float2 lobeB = float2(cos(p.time * 0.31 + 1.4) * 0.48, sin(p.time * 0.43 + 0.8) * 0.28);

    float dA = exp(-dot(centered - lobeA, centered - lobeA) * 5.2);
    float dB = exp(-dot(centered - lobeB, centered - lobeB) * 4.8);

    col += p.primaryAccent.rgb * dA * (0.28 + 0.22 * p.tsvActivity);
    col += p.secondaryAccent.rgb * dB * (0.26 + 0.20 * p.memoryPressure);

    // Horizontal telemetry scan filament so Snell refraction & bevel chromatic dispersion visibly bend crisp lines
    float filament = exp(-abs(sin((uv.y + p.time * 0.04) * 28.0)) * 26.0);
    col += mix(p.secondaryAccent.rgb, p.primaryAccent.rgb, uv.x) * filament * 0.22;

    outTex.write(float4(saturate(col), 1.0), gid);
}

// Pass 1..N: Dual-Kawase 5-tap GPU downsample
kernel void kawaseDownsampleKernel(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant KawaseParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstTex.get_width();
    uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 halfPixel = 0.5 / float2(max(w, 1u), max(h, 1u));
    float2 uv = (float2(gid) + 0.5) / float2(max(w, 1u), max(h, 1u));
    float2 o = halfPixel * max(0.25, p.offsetScale);

    float4 sum = srcTex.sample(s, uv) * 4.0;
    sum += srcTex.sample(s, uv - o);
    sum += srcTex.sample(s, uv + o);
    sum += srcTex.sample(s, uv + float2(o.x, -o.y));
    sum += srcTex.sample(s, uv + float2(-o.x, o.y));

    dstTex.write(sum * 0.125, gid);
}

// Pass N..1: Dual-Kawase 8-tap tent GPU upsample
kernel void kawaseUpsampleKernel(
    texture2d<float, access::sample> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant KawaseParams &p [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstTex.get_width();
    uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 halfPixel = 0.5 / float2(max(w, 1u), max(h, 1u));
    float2 uv = (float2(gid) + 0.5) / float2(max(w, 1u), max(h, 1u));
    float2 o = halfPixel * max(0.25, p.offsetScale);

    float4 sum = float4(0.0);
    sum += srcTex.sample(s, uv + float2(-o.x * 2.0, 0.0));
    sum += srcTex.sample(s, uv + float2(-o.x,  o.y)) * 2.0;
    sum += srcTex.sample(s, uv + float2(0.0,  o.y * 2.0));
    sum += srcTex.sample(s, uv + float2( o.x,  o.y)) * 2.0;
    sum += srcTex.sample(s, uv + float2( o.x * 2.0, 0.0));
    sum += srcTex.sample(s, uv + float2( o.x, -o.y)) * 2.0;
    sum += srcTex.sample(s, uv + float2(0.0, -o.y * 2.0));
    sum += srcTex.sample(s, uv + float2(-o.x, -o.y)) * 2.0;

    dstTex.write(sum / 12.0, gid);
}
