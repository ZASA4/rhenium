// RHENIUM v1.0 — ChipletStack3D.metal
// Interactive 120Hz 3D Vertical Silicon Stack ray-marched / analytically intersected
// rendering all 7 vertically stacked chiplets (Die 0 .. Die 6) with glowing
// Through-Silicon Via (TSV) vertical signal pulses driven by live M3 Pro telemetry.

#include <metal_stdlib>
using namespace metal;

struct ChipletStackUniforms {
    float2 resolution;
    float  time;
    float  yawRadians;
    float  pitchRadians;
    float  zoom;
    int    selectedDieIndex;    // 0..6 (-1 for none)
    float  tsvGlowIntensity;
    float  memoryPressure;
    float  gpuUtilization;
    float  dieActivities[8];    // Per-die live load [0..1] for Die 0..6
};

struct ChipletVertOut {
    float4 position [[position]];
    float2 uv;
};

static inline float3x3 orbitMatrix(float yaw, float pitch) {
    float cy = cos(yaw), sy = sin(yaw);
    float cp = cos(pitch), sp = sin(pitch);
    float3x3 ry = float3x3(
        float3( cy, 0.0, -sy),
        float3(0.0, 1.0, 0.0),
        float3( sy, 0.0,  cy)
    );
    float3x3 rx = float3x3(
        float3(1.0, 0.0, 0.0),
        float3(0.0,  cp,  sp),
        float3(0.0, -sp,  cp)
    );
    return rx * ry;
}

static inline float roundedBoxSDF(float3 p, float3 b, float r) {
    float3 q = abs(p) - b;
    return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0) - r;
}

static inline float3 diePalette(int idx) {
    // Strictly Emerald (#76B900), Cryo Cyan (#38BDF8), Thermal Amber (#F59E0B), Titanium Ice — zero purple
    if (idx == 0) return float3(0.22, 0.74, 0.97); // Die 0: NVMe Bit-Plane Vault
    if (idx == 1) return float3(0.46, 0.73, 0.00); // Die 1: Bit-Serial LUT-GEMM
    if (idx == 2) return float3(0.22, 0.74, 0.97); // Die 2: CoW Paged KV-Tree
    if (idx == 3) return float3(0.96, 0.62, 0.04); // Die 3: Whitebox Probes (EigenVault)
    if (idx == 4) return float3(0.46, 0.73, 0.00); // Die 4: Symbolic PDA + CEGIS
    if (idx == 5) return float3(0.88, 0.94, 0.98); // Die 5: Zero-AI Verifier TCB
    return float3(0.22, 0.74, 0.97);               // Die 6: 120Hz Optical Compositor
}

static inline float sceneDieSDF(float3 p, int selectedDie, thread int &hitDie) {
    float minD = 1e5;
    hitDie = -1;
    for (int i = 0; i < 7; ++i) {
        float yCenter = (float(i) - 3.0) * 0.255;
        float xSlide = (i == selectedDie) ? 0.14 : 0.0;
        float3 diePos = p - float3(xSlide, yCenter, 0.0);
        float d = roundedBoxSDF(diePos, float3(0.86, 0.042, 0.86), 0.022);
        if (d < minD) {
            minD = d;
            hitDie = i;
        }
    }
    return minD;
}

vertex ChipletVertOut chipletStackVertex(uint vid [[vertex_id]]) {
    const float2 pos[4] = {
        float2(-1.0, -1.0), float2(1.0, -1.0),
        float2(-1.0,  1.0), float2(1.0,  1.0)
    };
    const float2 uvs[4] = {
        float2(0.0, 1.0), float2(1.0, 1.0),
        float2(0.0, 0.0), float2(1.0, 0.0)
    };
    ChipletVertOut o;
    o.position = float4(pos[vid], 0.0, 1.0);
    o.uv = uvs[vid];
    return o;
}

fragment float4 chipletStackFragment(
    ChipletVertOut in [[stage_in]],
    constant ChipletStackUniforms &u [[buffer(0)]]
) {
    float2 aspectUV = (in.uv - 0.5) * 2.0;
    aspectUV.x *= u.resolution.x / max(u.resolution.y, 1.0);
    aspectUV.y = -aspectUV.y;

    float3x3 rot = orbitMatrix(u.yawRadians, u.pitchRadians);
    float camDist = clamp(3.35 / max(0.55, u.zoom), 1.9, 5.2);
    float3 ro = rot * float3(0.0, 0.12, camDist);
    float3 rd = normalize(rot * normalize(float3(aspectUV * 0.72, -1.35)));

    // Obsidian deep background reticle
    float radial = length(aspectUV);
    float3 bg = float3(0.012, 0.017, 0.024) * exp(-radial * 0.9);
    float ring = exp(-abs(fract(radial * 2.5) - 0.5) * 42.0) * 0.05;
    bg += float3(0.14, 0.45, 0.62) * ring;

    // Ray-march 7 stacked silicon chiplets + volumetric Through-Silicon Via (TSV) light pillars
    float t = 0.2;
    int hitDie = -1;
    bool hit = false;
    float3 tsvAccum = float3(0.0);

    for (int step = 0; step < 68; ++step) {
        float3 p = ro + rd * t;

        // Volumetric TSV vertical light columns (4x4 TSV grid piercing all 7 chiplets)
        if (abs(p.y) < 0.86 && abs(p.x) < 0.72 && abs(p.z) < 0.72) {
            float2 cell = fract((p.xz + 0.72) / 0.36) - 0.5;
            float pillarDist = length(cell) * 0.36;
            float pulseWave = 0.5 + 0.5 * sin(p.y * 14.0 - u.time * (4.5 + u.memoryPressure * 5.0) + (p.x + p.z) * 3.0);
            float tsvGlow = exp(-pillarDist * 46.0) * pow(pulseWave, 3.0);
            float3 tsvColor = mix(float3(0.22, 0.74, 0.97), float3(0.46, 0.73, 0.00), pulseWave);
            tsvAccum += tsvColor * tsvGlow * 0.032 * u.tsvGlowIntensity;
        }

        int candidateDie = -1;
        float d = sceneDieSDF(p, u.selectedDieIndex, candidateDie);
        if (d < 0.0022) {
            hit = true;
            hitDie = candidateDie;
            break;
        }
        t += max(0.018, d * 0.78);
        if (t > 6.5) break;
    }

    float3 color = bg;
    if (hit && hitDie >= 0) {
        float3 p = ro + rd * t;
        float eps = 0.003;
        int dummy = -1;
        float3 n = normalize(float3(
            sceneDieSDF(p + float3(eps, 0, 0), u.selectedDieIndex, dummy) - sceneDieSDF(p - float3(eps, 0, 0), u.selectedDieIndex, dummy),
            sceneDieSDF(p + float3(0, eps, 0), u.selectedDieIndex, dummy) - sceneDieSDF(p - float3(0, eps, 0), u.selectedDieIndex, dummy),
            sceneDieSDF(p + float3(0, 0, eps), u.selectedDieIndex, dummy) - sceneDieSDF(p - float3(0, 0, eps), u.selectedDieIndex, dummy)
        ));

        float3 lightDir = normalize(float3(0.55, 0.85, 0.65));
        float diff = saturate(dot(n, lightDir));
        float3 viewDir = -rd;
        float3 halfVec = normalize(lightDir + viewDir);
        float spec = pow(saturate(dot(n, halfVec)), 36.0);
        float fres = pow(1.0 - saturate(dot(n, viewDir)), 3.2);

        float3 accent = diePalette(hitDie);
        float activity = u.dieActivities[min(max(hitDie, 0), 7)];
        bool isSelected = (hitDie == u.selectedDieIndex);

        // Micro-lithography circuit trace pattern on top/bottom silicon planes
        float2 waferGrid = abs(fract(p.xz * 12.0) - 0.5);
        float trace = smoothstep(0.42, 0.49, max(waferGrid.x, waferGrid.y)) * abs(n.y);
        float tracePulse = 0.55 + 0.45 * sin(u.time * 3.2 + float(hitDie) * 0.9 + (p.x - p.z) * 8.0);

        float3 waferBody = float3(0.038, 0.048, 0.064) * (0.45 + 0.65 * diff);
        waferBody += accent * trace * (0.28 + 0.52 * activity) * tracePulse;
        waferBody += accent * fres * (isSelected ? 0.95 : (0.34 + 0.30 * activity));
        waferBody += float3(0.92, 0.97, 1.0) * spec * 0.52;
        if (isSelected) {
            waferBody += accent * 0.18;
        }
        color = waferBody;
    }

    color += tsvAccum;
    return float4(saturate(color), 1.0);
}
