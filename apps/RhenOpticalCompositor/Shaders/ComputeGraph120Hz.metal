// RHENIUM v1.0 — ComputeGraph120Hz.metal
// 120Hz Metal compute Verlet force-directed graph solver + instanced anti-aliased
// cubic Bezier splines with animated glowing signal-pulse packets + glowing node glyphs.

#include <metal_stdlib>
using namespace metal;

struct GraphNodeGPU {
    float2 position;
    float2 prevPosition;
    float4 color;
    float  radius;
    uint   pinned;
    uint   highlighted;
    uint   dimmed;
};

struct GraphEdgeGPU {
    uint   srcIndex;
    uint   dstIndex;
    float4 color;
    float  pulseSpeed;
    uint   highlighted;
};

struct GraphSimUniforms {
    float2 viewportSize;
    float2 panOffset;
    float  zoom;
    float  time;
    float  dt;
    uint   nodeCount;
    uint   edgeCount;
    int    selectedNodeIndex;
};

// Compute Pass: Verlet integration + soft Coulomb repulsion & center gravity
kernel void verletGraphStepKernel(
    device GraphNodeGPU *nodes [[buffer(0)]],
    constant GraphSimUniforms &u [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= u.nodeCount) return;
    GraphNodeGPU selfNode = nodes[gid];
    if (selfNode.pinned != 0) return;

    float2 force = -selfNode.position * 0.32; // Gentle centering spring
    uint stride = max(1u, u.nodeCount / 64u);
    for (uint j = 0; j < u.nodeCount; j += stride) {
        if (j == gid) continue;
        float2 delta = selfNode.position - nodes[j].position;
        float distSq = max(dot(delta, delta), 180.0);
        if (distSq < 42000.0) {
            force += normalize(delta + float2(1e-4)) * (2600.0 / distSq) * float(stride);
        }
    }

    float2 vel = (selfNode.position - selfNode.prevPosition) * 0.86;
    float2 nextPos = selfNode.position + vel + force * (u.dt * u.dt * 60.0);
    nextPos = clamp(nextPos, float2(-900.0), float2(900.0));

    selfNode.prevPosition = selfNode.position;
    selfNode.position = nextPos;
    nodes[gid] = selfNode;
}

struct BezierVertOut {
    float4 position [[position]];
    float  tParam;
    float  vCoord;
    float4 color;
    float  pulseSpeed;
    float  highlighted;
};

static inline float2 evalCubicBezier(float2 p0, float2 p1, float2 p2, float2 p3, float t) {
    float u = 1.0 - t;
    return (u * u * u) * p0
         + (3.0 * u * u * t) * p1
         + (3.0 * u * t * t) * p2
         + (t * t * t) * p3;
}

// Instanced triangle-strip cubic Bezier spline renderer (32 segments => 66 vertices per edge)
vertex BezierVertOut bezierEdgeVertex(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    const device GraphNodeGPU *nodes [[buffer(0)]],
    const device GraphEdgeGPU *edges [[buffer(1)]],
    constant GraphSimUniforms &u [[buffer(2)]]
) {
    GraphEdgeGPU e = edges[iid];
    float2 p0 = nodes[min(e.srcIndex, max(1u, u.nodeCount) - 1u)].position;
    float2 p3 = nodes[min(e.dstIndex, max(1u, u.nodeCount) - 1u)].position;

    float2 span = p3 - p0;
    float2 ctrlOffset = float2(span.x * 0.45, span.y * 0.08);
    float2 p1 = p0 + ctrlOffset;
    float2 p2 = p3 - ctrlOffset;

    uint seg = vid / 2u;
    float side = (vid % 2u == 0u) ? -1.0 : 1.0;
    float t = clamp(float(seg) / 32.0, 0.0, 1.0);
    float tNext = min(1.0, t + (1.0 / 32.0));

    float2 pos = evalCubicBezier(p0, p1, p2, p3, t);
    float2 tangent = normalize(evalCubicBezier(p0, p1, p2, p3, tNext) - pos + float2(1e-4));
    float2 normal = float2(-tangent.y, tangent.x);

    float halfWidth = (e.highlighted != 0 ? 3.2 : 1.7) / max(0.35, u.zoom);
    float2 worldPt = pos + normal * side * halfWidth;
    float2 screenPx = (worldPt * u.zoom) + u.panOffset + (u.viewportSize * 0.5);
    float2 ndc = float2(
        (screenPx.x / max(u.viewportSize.x, 1.0)) * 2.0 - 1.0,
        1.0 - (screenPx.y / max(u.viewportSize.y, 1.0)) * 2.0
    );

    BezierVertOut out;
    out.position = float4(ndc, 0.0, 1.0);
    out.tParam = t;
    out.vCoord = side;
    out.color = e.color;
    out.pulseSpeed = e.pulseSpeed;
    out.highlighted = float(e.highlighted);
    return out;
}

fragment float4 bezierEdgeFragment(
    BezierVertOut in [[stage_in]],
    constant GraphSimUniforms &u [[buffer(0)]]
) {
    float aa = 1.0 - smoothstep(0.35, 1.0, abs(in.vCoord));
    float packetPos = fract(u.time * max(0.25, in.pulseSpeed));
    float packetDist = abs(in.tParam - packetPos);
    float pulse = exp(-packetDist * 18.0) * (0.65 + 0.55 * in.highlighted);

    float3 col = in.color.rgb * (0.42 + 0.45 * in.highlighted) + float3(0.85, 0.97, 1.0) * pulse;
    float alpha = aa * clamp(in.color.a * (0.45 + 0.42 * in.highlighted) + pulse * 0.75, 0.0, 1.0);
    return float4(saturate(col), alpha);
}

struct NodeQuadOut {
    float4 position [[position]];
    float2 localUV;
    float4 color;
    float  highlighted;
    float  dimmed;
};

vertex NodeQuadOut graphNodeVertex(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    const device GraphNodeGPU *nodes [[buffer(0)]],
    constant GraphSimUniforms &u [[buffer(1)]]
) {
    const float2 corners[6] = {
        float2(-1.0, -1.0), float2( 1.0, -1.0), float2(-1.0,  1.0),
        float2(-1.0,  1.0), float2( 1.0, -1.0), float2( 1.0,  1.0)
    };
    GraphNodeGPU n = nodes[iid];
    float2 c = corners[vid];
    float rWorld = max(6.0, n.radius) * 1.85;
    float2 worldPt = n.position + c * rWorld;
    float2 screenPx = (worldPt * u.zoom) + u.panOffset + (u.viewportSize * 0.5);
    float2 ndc = float2(
        (screenPx.x / max(u.viewportSize.x, 1.0)) * 2.0 - 1.0,
        1.0 - (screenPx.y / max(u.viewportSize.y, 1.0)) * 2.0
    );

    NodeQuadOut o;
    o.position = float4(ndc, 0.0, 1.0);
    o.localUV = c;
    o.color = n.color;
    o.highlighted = float(n.highlighted);
    o.dimmed = float(n.dimmed);
    return o;
}

fragment float4 graphNodeFragment(NodeQuadOut in [[stage_in]]) {
    float dist = length(in.localUV);
    if (dist > 1.0) discard_fragment();

    float core = 1.0 - smoothstep(0.42, 0.54, dist);
    float ring = exp(-abs(dist - 0.62) * 20.0) * (0.55 + 0.45 * in.highlighted);
    float halo = exp(-dist * 3.4) * (0.28 + 0.40 * in.highlighted);

    float3 body = mix(float3(0.05, 0.07, 0.10), in.color.rgb, 0.85 * core + ring);
    body += float3(0.92, 0.98, 1.0) * core * 0.25 * (1.0 + in.highlighted);

    float dimScale = (in.dimmed > 0.5) ? 0.24 : 1.0;
    float alpha = saturate(core + ring * 0.85 + halo) * dimScale;
    return float4(saturate(body * dimScale), alpha);
}
