//occlusion pass, which does the hi-z testing for each section, and records the data to the current visibility buffer
//for the next frame. all sections are re-tested here

import section_common;

//this is passed to the fragment shader and must contain all the unpacked data
struct VertexOut {
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;          // sprite pixels, from word 1 (see pack_vertex_words)
    float light : TEXCOORD1;        // 0..255 block light, from word 2
    float ao : TEXCOORD2;           // 0..255 ambient occlusion, from word 2
    nointerpolation uint spriteLayer : TEXCOORD3; // texture array layer, from word 2
    nointerpolation uint tint : TEXCOORD4;        // 0x00RRGGBB byte-swapped, from word 3

    /// Unpack one packed vertex (the 4 words emitted by pack_vertex_words).
    /// `origin` is the section's minimum corner in blocks; the vertex words
    /// hold section-local positions in 1/16-block units with flag bits for the
    /// 256 (= section edge) case.
    static VertexOut unpack(uint4 w, float3 origin, float4x4 viewProjection)
    {
        uint flags = (w[0] >> 24) & 7;
        float3 local = (
            float3(w[0] & 0xff, (w[0] >> 8) & 0xff, (w[0] >> 16) & 0xff)
            + float3(flags & 1, (flags >> 1) & 1, (flags >> 2) & 1) * 256.0
        ) * (1.0 / 16.0);

        VertexOut out;
        out.position = mul(viewProjection, float4(origin + local, 1.0));
        out.uv = float2(w[1] & 0xffff, (w[1] >> 16) & 0xffff);
        out.spriteLayer = w[2] & 0xffff;
        out.light = float((w[2] >> 16) & 0xff);
        out.ao = float((w[2] >> 24) & 0xff);
        out.tint = w[3];
        return out;
    }
}

groupshared TaskPayload gPayload;

ConstantBuffer<uint> prevSectionsCount;

/// Projects an AABB and gathers the data hizTest needs: the screen-space
/// (mip-0 pixel) bounds and the closest (largest, reversed-Z) depth among the
/// corners in front of the eye.
struct ProjectedBounds
{
    uint2 minPx;
    uint2 maxPx;
    float closest;
}

ProjectedBounds projectAABB(float4x4 mvp, float3 mn, float3 mx, uint2 hizSize)
{
    ProjectedBounds b;
    b.minPx = uint2(0xFFFFFFFF, 0xFFFFFFFF);
    b.maxPx = uint2(0, 0);
    b.closest = 0.0;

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
                uint(clamp((ndc.x * 0.5 + 0.5) * float(hizSize.x), 0.0, float(hizSize.x) - 1.0)),
                uint(clamp((0.5 - ndc.y * 0.5) * float(hizSize.y), 0.0, float(hizSize.y) - 1.0)));
            b.minPx = min(b.minPx, px);
            b.maxPx = max(b.maxPx, px);
            b.closest = max(b.closest, clip.z / clip.w);
        }
    }
    return b;
}

//Check if the desired depth is closer or equal depth to the max Z in the hi-z chain by finding
//the mip where a 2x2 texel grid represents the desired section of the depth
bool hizTest(
    Texture2DArray<float> hizChain,
    uint2 hizSize,
    uint hizMipCount,
    uint2 minX,
    uint2 maxX,
    float minDepth)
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
        : min(uint(firstbithigh(v)) + 1u, hizMipCount - 1u);

    uint2 lo = minX >> mip;
    uint2 hi = maxX >> mip;
    float d00 = hizChain.Load(int4(lo.x, lo.y, mip, 0));
    float d10 = hizChain.Load(int4(hi.x, lo.y, mip, 0));
    float d01 = hizChain.Load(int4(lo.x, hi.y, mip, 0));
    float d11 = hizChain.Load(int4(hi.x, hi.y, mip, 0));
    float hizMax = max(max(d00, d10), max(d01, d11));

    // Reversed-Z: the chain stores the max (closest) depth per block. The
    // geometry is occluded only if even its closest point is behind that.
    return minDepth >= hizMax;
}

//Generate draw pass, we can do the fragment shader here and also we construct the section visibility
[shader("task")]
[numthreads(1, 1, 1)]
void taskMain(
    uint3 svGroupThreadID : SV_GroupThreadID,
    uint3 svGroupID : SV_GroupID,
    ParameterBlock<TaskInput> parameters)
{
    // One section per thread.
    uint slot = svGroupID.x;
    if (slot >= prevSectionsCount)
    {
        return;
    }
    SectionInfo section = parameters.sections[slot];

    float3 mn = float3(section.pos);
    float3 mx = mn + float3(16.0);

    bool currentlyVisible = false;

    if(frustumVisible(parameters.viewProjection, mn, mx)) {
        ProjectedBounds bounds = projectAABB(parameters.viewProjection, mn, mx, parameters.hizSize);
        bool hizPass = hizTest(parameters.hizChain, parameters.hizSize, parameters.hizMipCount,
            bounds.minPx, bounds.maxPx, bounds.closest);
        currentlyVisible = hizPass;
        if(hizPass) DispatchMesh((section.quadCount + MESH_THREADS_PER_WORKGROUP - 1) / MESH_THREADS_PER_WORKGROUP, 1, 1, gPayload);
    }

    uint visibilityBit = currentlyVisible ? 1 : 0 ;
    //Set the visibility for the buffer
    parameters.currentVisibility[slot / 32].or((visibilityBit) << (slot & 31));
}

groupshared uint quadCount;

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(MESH_THREADS_PER_WORKGROUP, 1, 1)]
void meshMain(
    uint3 svGroupThreadID : SV_GroupThreadID,
    uint3 svGroupID : SV_GroupID,
    in payload TaskPayload taskPayload,
    ParameterBlock<TaskInput> parameters,
    OutputVertices<VertexOut, 4> vertices,
    OutputIndices<uint3, 6> indices)
{
    if (svGroupThreadID.x == 0)
    {
        quadCount = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    //Do the hi-z test again, this time on a quad basis. emit if the quad passes the hi-z test
    uint localQuadIndex = svGroupThreadID.x + (QUADS_PER_MESH_WORKGROUP * svGroupID.x);
    bool validQuad = localQuadIndex < taskPayload.info.quadCount;

    // Each quad is 4 vertices x 4 words (pack_vertex_words).
    uint4 vertexWords[4];
    ProjectedBounds bounds;
    bounds.minPx = uint2(0xFFFFFFFF, 0xFFFFFFFF);
    bounds.maxPx = uint2(0, 0);
    bounds.closest = 0.0;

    if (validQuad)
    {
        uint wordBase = taskPayload.info.offset + localQuadIndex * 4 * 4;
        [unroll]
        for (int v = 0; v < 4; v++)
        {
            vertexWords[v] = uint4(
                parameters.sectionVertices[wordBase + v * 4 + 0],
                parameters.sectionVertices[wordBase + v * 4 + 1],
                parameters.sectionVertices[wordBase + v * 4 + 2],
                parameters.sectionVertices[wordBase + v * 4 + 3]);
        }

        // Section-local positions are in 1/16-block units; the section origin
        // is its minimum corner (same frame as taskMain's AABB).
        float3 origin = float3(taskPayload.info.pos);

        [unroll]
        for (int v = 0; v < 4; v++)
        {
            uint flags = (vertexWords[v][0] >> 24) & 7;
            float3 local = (
                float3(vertexWords[v][0] & 0xff, (vertexWords[v][0] >> 8) & 0xff, (vertexWords[v][0] >> 16) & 0xff)
                + float3(flags & 1, (flags >> 1) & 1, (flags >> 2) & 1) * 256.0
            ) * (1.0 / 16.0);
            float4 clip = mul(parameters.viewProjection, float4(origin + local, 1.0));
            if (clip.w > 1.0e-6)
            {
                float2 ndc = clip.xy / clip.w;
                uint2 px = uint2(
                    uint(clamp((ndc.x * 0.5 + 0.5) * float(parameters.hizSize.x), 0.0, float(parameters.hizSize.x) - 1.0)),
                    uint(clamp((0.5 - ndc.y * 0.5) * float(parameters.hizSize.y), 0.0, float(parameters.hizSize.y) - 1.0)));
                bounds.minPx = min(bounds.minPx, px);
                bounds.maxPx = max(bounds.maxPx, px);
                bounds.closest = max(bounds.closest, clip.z / clip.w);
            }
        }
    }

    bool hizPass = validQuad
        && hizTest(parameters.hizChain, parameters.hizSize, parameters.hizMipCount,
            bounds.minPx, bounds.maxPx, bounds.closest);

    bool emitQuad = hizPass && validQuad;

    uint quadSlot = 0;
    if(emitQuad) {
        InterlockedAdd(quadCount, 1, quadSlot);
    }
    GroupMemoryBarrierWithGroupSync();

    SetMeshOutputCounts(quadCount * 4, quadCount * 2);

    if(emitQuad) {
        // Slot among the quads that passed, so vertices/indices are compacted.
        float3 origin = float3(taskPayload.info.pos);
        uint base = quadSlot * 4;
        [unroll]
        for (int v = 0; v < 4; v++)
        {
            vertices[base + v] = VertexOut::unpack(vertexWords[v], origin, parameters.viewProjection);
        }

        // Same winding as the mesher: [1, 3, 0, 2, 3, 1].
        indices[quadSlot * 2 + 0] = uint3(base + 1, base + 3, base + 0);
        indices[quadSlot * 2 + 1] = uint3(base + 0, base + 3, base + 1);
    }
}
