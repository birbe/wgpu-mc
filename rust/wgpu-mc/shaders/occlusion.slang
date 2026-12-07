//occlusion pass, which does the hi-z testing for each section, and records the data to the current visibility buffer
//for the next frame. all sections are re-tested here

import section_common;

//this is passed to the fragment shader and must contain all the unpacked data
struct VertexOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;          // sprite pixels, from word 1 (see pack_vertex_words)
    float light : TEXCOORD1;        // 0..255 block light, from word 2
    float ao : TEXCOORD2;           // 0..255 ambient occlusion, from word 2
    nointerpolation uint spriteLayer1 : TEXCOORD3; // current texture array layer
    nointerpolation uint tint : TEXCOORD4;        // 0x00RRGGBB byte-swapped, from word 3
    float2 light_coords : TEXCOORD5; // block/sky lightmap coordinates, from word 2
    // Four corner AO values (2 bits each) and the face normal code (3 bits),
    // used by the Minecraft-style fragment shader.
    nointerpolation uint packedAO : TEXCOORD6;
    // Per-vertex quad UV for interpolating the four corner AO values.
    float2 lightUV : TEXCOORD7;
    nointerpolation uint spriteLayer2 : TEXCOORD8; // next animation frame
    nointerpolation float spriteBlend : TEXCOORD9; // 0..1 between the two frames
    nointerpolation float2 spriteSize : TEXCOORD10; // sprite width/height in pixels
    nointerpolation float flowAngle : TEXCOORD11;   // 0..254, or 255 for no flow

    /// Resolve the base sprite layer to the two animation frames for the
    /// current game time. Static sprites return the same layer twice.
    static void resolveAnimation(
        uint baseLayer,
        out uint layer1,
        out uint layer2,
        out float blend)
    {
        layer1 = baseLayer;
        layer2 = baseLayer;
        blend = 0.0;

        AnimationEntry entry = animationEntries[baseLayer];
        if (entry.cycleTicks == 0)
        {
            return;
        }

        float t = fmod(params.gameTime, float(entry.cycleTicks));
        if (t < 0.0)
        {
            t += float(entry.cycleTicks);
        }
        uint tickIndex = uint(floor(t));
        AnimationTick tick = animationTicks[entry.timelineOffset + tickIndex];
        layer1 = tick.layer1;
        layer2 = tick.layer2;
        if ((entry.flags & 1u) != 0u && tick.frameDuration != 0u)
        {
            blend = saturate(
                (t - float(tick.frameStart)) / float(tick.frameDuration));
        }
        else
        {
            layer2 = layer1;
        }
    }

    /// Unpack one packed vertex (the 4 words emitted by pack_vertex_words).
    /// `origin` is the section's minimum corner in blocks; the vertex words
    /// hold section-local positions in 1/16-block units with flag bits for the
    /// 256 (= section edge) case.
    static VertexOut unpack(
        uint4 w,
        float3 origin,
        float4x4 viewProjection,
        uint packedAO,
        float2 lightUV)
    {
        uint flags = (w[0] >> 24) & 7;
        float3 local = (
            float3(w[0] & 0xff, (w[0] >> 8) & 0xff, (w[0] >> 16) & 0xff)
            + float3(flags & 1, (flags >> 1) & 1, (flags >> 2) & 1) * 256.0
        ) * (1.0 / 16.0);

        VertexOut out;
        out.position = mul(viewProjection, float4(origin + local, 1.0));
        // Detail faces that collapsed onto a block boundary during the
        // 1/16-block position quantisation get a tiny bias toward the camera
        // so they win the depth test against the block face underneath.
        if ((w[0] & 0x40000000u) != 0u)
        {
            out.position.z *= 1.00001;
        }
        out.uv = float2(w[1] & 0xffff, (w[1] >> 16) & 0xffff);
        uint baseLayer = w[2] & 0xffff;
        resolveAnimation(baseLayer, out.spriteLayer1, out.spriteLayer2, out.spriteBlend);
        AnimationEntry entry = animationEntries[baseLayer];
        out.spriteSize = float2(entry.width, entry.height);
        out.flowAngle = float((w[3] >> 24) & 0xff);
        out.light = float((w[2] >> 16) & 0xff);
        out.ao = float((w[2] >> 24) & 0xff);
        uint lightByte = (w[2] >> 16) & 0xff;
        out.light_coords = (float2(float(lightByte & 15), float((lightByte >> 4) & 15)) + 0.5) * 0.0625;
        out.packedAO = packedAO;
        out.lightUV = lightUV;
        out.tint = w[3];
        return out;
    }
}

groupshared TaskPayload gPayload;

/// Projects an AABB and gathers the data hizTest needs: the screen-space
/// (mip-0 pixel) bounds and the closest (largest, reversed-Z) depth among the
/// corners in front of the eye.
struct ProjectedBounds
{
    uint2 minPx;
    uint2 maxPx;
    float closest;
    /// Number of AABB corners behind the eye plane. A non-zero, non-eight
    /// count means the projected front corners do not bound the visible
    /// portion, so Hi-Z must not reject the section.
    int behind;
}

ProjectedBounds projectAABB(float4x4 mvp, float3 mn, float3 mx)
{
    ProjectedBounds b;
    b.minPx = uint2(0xFFFFFFFF, 0xFFFFFFFF);
    b.maxPx = uint2(0, 0);
    b.closest = 0.0;
    b.behind = 0;

    [unroll]
    for (int c = 0; c < 8; c++)
    {
        float3 corner = float3(
            (c & 1) != 0 ? mx.x : mn.x,
            (c & 2) != 0 ? mx.y : mn.y,
            (c & 4) != 0 ? mx.z : mn.z);
        float4 clip = mul(mvp, float4(corner, 1.0));
        if (clip.w > 1.0e-6)
        {
            float2 ndc = clip.xy / clip.w;
            // NDC y is up; texture row 0 is the top of the image.
            uint2 px = uint2(
                uint(clamp((ndc.x * 0.5 + 0.5) * float(params.hizSize.x), 0.0, float(params.hizSize.x) - 1.0)),
                uint(clamp((0.5 - ndc.y * 0.5) * float(params.hizSize.y), 0.0, float(params.hizSize.y) - 1.0)));
            b.minPx = min(b.minPx, px);
            b.maxPx = max(b.maxPx, px);
            b.closest = max(b.closest, clip.z / clip.w);
        }
        else
        {
            b.behind++;
        }
    }
    return b;
}

//Check if the desired depth is closer (larger) or equal depth to the farthest Z (min Z) in the hi-z chain by finding
//the mip where a 2x2 texel grid represents the desired section of the depth
bool hizTest(
    Texture2DArray<float> hizChain,
    uint2 minX,
    uint2 maxX,
    float closestDepth)
{
    // Mip selection: each mip-m texel covers a 2^m x 2^m base-pixel block, so
    // pick m = ceil(log2(max(extent))) (exact via leading zeros, including
    // size == 1). One texel read is not enough (the rect can straddle a texel
    // boundary), so read the four corners of the rect at that mip and combine
    // conservatively.
    uint2 extent = maxX - minX + uint2(1, 1);
    uint size = max(extent.x, extent.y);
    // ceil(log2(size)) exactly, with size == 1 -> mip 0. Slang has no
    // countLeadingZeros, so use firstbithigh (index of the highest set bit).
    uint v = size - 1u;
    uint mip = (v == 0u)
        ? 0u
        : min(uint(firstbithigh(v)) + 1u, params.hizMipCount - 1u);

    uint2 lo = minX >> mip;
    uint2 hi = maxX >> mip;
    // Array layers retain the base texture dimensions, but only this smaller
    // region contains the generated mip. Odd-size reductions fold remaining
    // edge pixels into the last valid texel, so clamp shifted coordinates to it.
    uint2 mipSize = max(params.hizSize >> mip, uint2(1, 1));
    uint2 last = mipSize - uint2(1, 1);
    lo = min(lo, last);
    hi = min(hi, last);
    float d00 = hizChain.Load(int4(lo.x, lo.y, mip, 0));
    float d10 = hizChain.Load(int4(hi.x, lo.y, mip, 0));
    float d01 = hizChain.Load(int4(lo.x, hi.y, mip, 0));
    float d11 = hizChain.Load(int4(hi.x, hi.y, mip, 0));
    float hizMin = min(min(d00, d10), min(d01, d11));

    // Self-occlusion at normal incidence (especially looking straight down at
    // flat top faces) sits exactly on the depth-precision boundary. A tiny
    // bias keeps a surface from being culled by its own prepass depth when the
    // rasterized depth and the vertex-interpolated depth differ by an ulp.
    return closestDepth + 1.0e-5 >= hizMin;
}

//Generate draw pass, we can do the fragment shader here and also we construct the section visibility
[shader("task")]
[numthreads(1, 1, 1)]
void taskMain(
    uint3 svGroupThreadID : SV_GroupThreadID,
    uint3 svGroupID : SV_GroupID)
{
    // One section per thread. The host dispatches exactly
    // section_table.count() workgroups, so slot is always a valid index.
    uint slot = svGroupID.x;
    SectionInfo section = sections[slot];

    float3 mn = float3(section.pos) - params.cameraSection;
    float3 mx = mn + float3(16.0, 16.0, 16.0);

    bool currentlyVisible = false;

    // Test every section against the frustum and Hi-Z. Passing this coarse
    // test only schedules mesh work; visibility history is written by mesh
    // workgroups that actually emit at least one surviving quad.
    if(section.valid == 1) {
        bool frustumCheck = frustumVisible(params.viewProjection, mn, mx);
        if(frustumCheck) {
            ProjectedBounds aabb = projectAABB(params.viewProjection, mn, mx);
            if(aabb.behind == 8) {
                // Entirely behind the eye; the frustum test should normally
                // catch this, but keep it explicit.
                currentlyVisible = false;
            } else if(aabb.behind > 0) {
                // The box crosses the eye/near plane. Its front corners do not
                // bound the visible portion's nearest depth, so do not let the
                // section Hi-Z test reject it against its own geometry.
                currentlyVisible = true;
            } else {
                currentlyVisible = hizTest(hizChain, aabb.minPx, aabb.maxPx, aabb.closest);
            }
        }
        if(currentlyVisible && section.solidQuadCount + section.cutoutQuadCount > 0) {
            gPayload.info = section;
            gPayload.sectionSlot = slot;
            DispatchMesh((section.solidQuadCount + section.cutoutQuadCount + MESH_THREADS_PER_WORKGROUP - 1) / MESH_THREADS_PER_WORKGROUP, 1, 1, gPayload);
        }
    }
}

groupshared uint quadCount;

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(MESH_THREADS_PER_WORKGROUP, 1, 1)]
void meshMain(
    uint3 svGroupThreadID : SV_GroupThreadID,
    uint3 svGroupID : SV_GroupID,
    in payload TaskPayload taskPayload,
    // One quad per thread: 32 threads -> 128 vertices, 64 triangles.
    OutputVertices<VertexOut, MESH_THREADS_PER_WORKGROUP * 4> vertices,
    OutputIndices<uint3, MESH_THREADS_PER_WORKGROUP * 6> indices)
{
    TaskPayload taskPayloadValue = taskPayload;
    SectionInfo info = taskPayloadValue.info;

    if (svGroupThreadID.x == 0)
    {
        quadCount = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    //Do the hi-z test again, this time on a quad basis. emit if the quad passes the hi-z test.
    //Quads are drawn from the solid layer first, then the cutout layer.
    uint localQuadIndex = svGroupThreadID.x + (QUADS_PER_MESH_WORKGROUP * svGroupID.x);
    uint totalQuads = info.solidQuadCount + info.cutoutQuadCount;
    bool validQuad = info.valid == 1 && localQuadIndex < totalQuads;

    // Each quad is 4 vertices x 4 words (pack_vertex_words).
    uint4 vertexWords[4];
    [unroll]
    for (int v = 0; v < 4; v++)
    {
        vertexWords[v] = uint4(0, 0, 0, 0);
    }
    ProjectedBounds bounds;
    bounds.minPx = uint2(0xFFFFFFFF, 0xFFFFFFFF);
    bounds.maxPx = uint2(0, 0);
    bounds.closest = 0.0;
    // Vertices behind the near plane (w <= epsilon) are skipped by the
    // projection below; track how many so the degenerate cases can be
    // handled explicitly instead of testing a meaningless rect.
    uint behind = 0;
    // Per-quad frustum test, using the same homogeneous clip planes as the
    // section-level test. The AABB test can't help here because each mesh
    // thread has one quad, so accumulate the four vertex signs directly.
    bool anyFront = false;
    bool allLeft = true;
    bool allRight = true;
    bool allBottom = true;
    bool allTop = true;
    bool allNear = true;
    bool allFar = true;

    if (validQuad)
    {
        // Offsets are WORD units (the belt allocator does not align ranges to
        // quad boundaries); each quad is 4 vertices x 4 words.
        uint wordBase = (localQuadIndex < info.solidQuadCount
            ? info.solidOffset + localQuadIndex * 16
            : info.cutoutOffset + (localQuadIndex - info.solidQuadCount) * 16);
        [unroll]
        for (int v = 0; v < 4; v++)
        {
            vertexWords[v] = uint4(
                sectionQuads[wordBase + v * 4 + 0],
                sectionQuads[wordBase + v * 4 + 1],
                sectionQuads[wordBase + v * 4 + 2],
                sectionQuads[wordBase + v * 4 + 3]);
        }

        // Section-local positions are in 1/16-block units; geometry is made
        // camera-relative by subtracting the camera section origin.
        float3 origin = float3(info.pos) - params.cameraSection;

        [unroll]
        for (int v = 0; v < 4; v++)
        {
            uint flags = (vertexWords[v][0] >> 24) & 7;
            float3 local = (
                float3(vertexWords[v][0] & 0xff, (vertexWords[v][0] >> 8) & 0xff, (vertexWords[v][0] >> 16) & 0xff)
                + float3(flags & 1, (flags >> 1) & 1, (flags >> 2) & 1) * 256.0
            ) * (1.0 / 16.0);
            float4 clip = mul(params.viewProjection, float4(origin + local, 1.0));
            anyFront = anyFront || clip.w > 0.0;
            allLeft = allLeft && (clip.x + clip.w < 0.0);
            allRight = allRight && (clip.w - clip.x < 0.0);
            allBottom = allBottom && (clip.y + clip.w < 0.0);
            allTop = allTop && (clip.w - clip.y < 0.0);
            allFar = allFar && (clip.z < 0.0);
            allNear = allNear && (clip.w - clip.z < 0.0);
            if (clip.w > 1.0e-6)
            {
                float2 ndc = clip.xy / clip.w;
                uint2 px = uint2(
                    uint(clamp((ndc.x * 0.5 + 0.5) * float(params.hizSize.x), 0.0, float(params.hizSize.x) - 1.0)),
                    uint(clamp((0.5 - ndc.y * 0.5) * float(params.hizSize.y), 0.0, float(params.hizSize.y) - 1.0)));
                bounds.minPx = min(bounds.minPx, px);
                bounds.maxPx = max(bounds.maxPx, px);
                bounds.closest = max(bounds.closest, clip.z / clip.w);
            }
            else
            {
                behind++;
            }
        }
    }

    bool frustumPass = validQuad && anyFront
        && !(allLeft || allRight || allBottom || allTop || allNear || allFar);

    // The Hi-Z rect is only meaningful when every vertex projects. Quads
    // entirely behind the eye are invisible (the sentinel bounds would
    // otherwise wrap into a trivially-passing hizTest). Quads straddling the
    // near plane project to a distorted footprint, so pass them without a
    // test — they sit at the eye and are effectively never occluded.
    bool hizPass = false;
    if (frustumPass)
    {
        if (behind == 4)
        {
            hizPass = false;
        }
        else if (behind > 0)
        {
            hizPass = true;
        }
        else
        {
            hizPass = hizTest(hizChain, bounds.minPx, bounds.maxPx, bounds.closest);
        }
    }

    bool emitQuad = hizPass;

    uint quadSlot = 0;
    if(emitQuad) {
        InterlockedAdd(quadCount, 1, quadSlot);
    }
    GroupMemoryBarrierWithGroupSync();

    // Multiple mesh workgroups may belong to a section. Only set its bit:
    // a group with no survivors must not erase another group's acceptance.
    // finish_frame clears currentVisibility before the next frame uses it.
    if (svGroupThreadID.x == 0 && quadCount > 0)
    {
        uint slot = taskPayloadValue.sectionSlot;
        currentVisibility[slot / 32].or(1u << (slot & 31));
    }

    SetMeshOutputCounts(quadCount * 4, quadCount * 2);

    if(emitQuad) {
        // Slot among the quads that passed, so vertices/indices are compacted.
        float3 origin = float3(info.pos) - params.cameraSection;
        uint base = quadSlot * 4;

        uint a0 = (vertexWords[0][2] >> 24) & 3;
        uint a1 = (vertexWords[1][2] >> 24) & 3;
        uint a2 = (vertexWords[2][2] >> 24) & 3;
        uint a3 = (vertexWords[3][2] >> 24) & 3;
        // Bits 0..7: four 2-bit AO corners. Bits 8..10: face normal code for
        // vanilla's directional shade (1/2 = X, 3/4 = Y, 5/6 = Z).
        uint normalCode = (vertexWords[0][0] >> 27) & 7;
        uint packedAO = a0 | (a1 << 2) | (a2 << 4) | (a3 << 6) | (normalCode << 8);

        [unroll]
        for (int v = 0; v < 4; v++)
        {
            float2 lightUV = (v == 0) ? float2(1, 1)
                           : (v == 1) ? float2(0, 1)
                           : (v == 2) ? float2(0, 0)
                                      : float2(1, 0);
            vertices[base + v] = VertexOut::unpack(
                vertexWords[v], origin, params.viewProjection, packedAO, lightUV);
        }

        // Same winding as the mesher: [1, 3, 0, 2, 3, 1].
        indices[quadSlot * 2 + 0] = uint3(base + 1, base + 3, base + 0);
        indices[quadSlot * 2 + 1] = uint3(base + 2, base + 3, base + 1);
    }
}
