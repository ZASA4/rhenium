// RHENIUM v1.0 — TelemetryScope120Hz.metal
// 120Hz NVIDIA Nsight-grade multi-channel phosphor oscilloscopes,
// activation-drift dual-distribution spectrograms, and Unified Memory residency heatmaps.

#include <metal_stdlib>
using namespace metal;

struct TelemetryScopeUniforms {
    float2 resolution;
    float  time;
    uint   sampleCount;
    uint   mode;           // 0 = Dual-Channel Phosphor Scope, 1 = Activation Drift Spectrogram, 2 = Memory Residency Heatmap
    float4 channelAColor;  // Default Emerald #76B900
    float4 channelBColor;  // Default Cryo Cyan #38BDF8
};

struct ScopeVertOut {
    float4 position [[position]];
    float2 uv;
};

vertex ScopeVertOut telemetryScopeVertex(uint vid [[vertex_id]]) {
    const float2 pos[4] = {
        float2(-1.0, -1.0), float2(1.0, -1.0),
        float2(-1.0,  1.0), float2(1.0,  1.0)
    };
    const float2 uvs[4] = {
        float2(0.0, 1.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 0.0)
    };
    ScopeVertOut o;
    o.position = float4(pos[vid], 0.0, 1.0);
    o.uv = uvs[vid];
    return o;
}

static inline float sampleSeries(const device float *buf, uint count, float xNorm) {
    if (count == 0) return 0.5;
    float fIdx = clamp(xNorm, 0.0, 1.0) * float(max(1u, count) - 1u);
    uint i0 = uint(floor(fIdx));
    uint i1 = min(i0 + 1u, count - 1u);
    float frac = fIdx - float(i0);
    return clamp(mix(buf[i0], buf[i1], frac), 0.02, 0.98);
}

fragment float4 telemetryScopeFragment(
    ScopeVertOut in [[stage_in]],
    constant TelemetryScopeUniforms &u [[buffer(0)]],
    const device float *seriesA [[buffer(1)]],
    const device float *seriesB [[buffer(2)]]
) {
    float2 uv = in.uv;
    float yPlot = 1.0 - uv.y;

    // Precision Obsidian instrument reticle (#040609)
    float3 col = float3(0.015, 0.022, 0.032);
    float2 majGrid = abs(fract(uv * float2(8.0, 4.0)) - 0.5);
    float gridLine = smoothstep(0.475, 0.498, max(majGrid.x, majGrid.y));
    col += float3(0.08, 0.13, 0.19) * gridLine * 0.65;

    float valA = sampleSeries(seriesA, u.sampleCount, uv.x);
    float valB = sampleSeries(seriesB, u.sampleCount, uv.x);

    if (u.mode == 1u) {
        // Mode 1: Activation Drift Dual-Distribution Spectrogram
        float lo = min(valA, valB);
        float hi = max(valA, valB);
        float inBand = smoothstep(lo - 0.015, lo + 0.005, yPlot) * (1.0 - smoothstep(hi - 0.005, hi + 0.015, yPlot));
        float driftMag = saturate(abs(valA - valB) * 4.5);
        float3 driftCol = mix(u.channelBColor.rgb, float3(0.96, 0.62, 0.04), driftMag);
        col += driftCol * inBand * 0.34;
    } else if (u.mode == 2u) {
        // Mode 2: Unified Memory Bank Residency Heatmap columns
        float cellX = floor(uv.x * 32.0) / 32.0;
        float bankVal = sampleSeries(seriesA, u.sampleCount, cellX);
        float filled = smoothstep(yPlot - 0.02, yPlot + 0.02, bankVal);
        float cellGap = smoothstep(0.04, 0.12, fract(uv.x * 32.0)) * smoothstep(0.96, 0.88, fract(uv.x * 32.0));
        float3 heatCol = mix(u.channelBColor.rgb, float3(0.96, 0.62, 0.04), saturate((bankVal - 0.55) * 2.2));
        col += heatCol * filled * cellGap * 0.55;
    }

    // Sub-pixel phosphor waveform traces + under-curve glow
    float dA = abs(yPlot - valA) * u.resolution.y;
    float dB = abs(yPlot - valB) * u.resolution.y;

    float lineA = exp(-dA * 0.58);
    float glowA = exp(-dA * 0.085) * 0.32;
    float fillA = (yPlot < valA) ? (0.11 * (yPlot / max(valA, 0.05))) : 0.0;

    float lineB = exp(-dB * 0.58);
    float glowB = exp(-dB * 0.085) * 0.28;

    col += u.channelAColor.rgb * (lineA * 1.15 + glowA + fillA);
    col += u.channelBColor.rgb * (lineB * 1.05 + glowB);

    // Leading sweep head pulse
    float sweepX = fract(u.time * 0.28);
    float sweepGlow = exp(-abs(uv.x - sweepX) * 38.0) * 0.14;
    col += float3(0.75, 0.94, 1.0) * sweepGlow;

    return float4(saturate(col), 0.96);
}
