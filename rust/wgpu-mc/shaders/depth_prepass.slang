import section_common;

struct VertexOut
{
    float4 position : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint spriteLayer : TEXCOORD1;
}

groupshared TaskPayload gPayload;

[shader("task")]
[numthreads(1, 1, 1)]
void taskMain(
    uint3 svGroupThreadID : SV_GroupThreadID,
    uint3 svGroupID : SV_GroupID)
{
    // One section per task thread. The host dispatches exactly
    // section_table.count() task workgroups, so slot is always a valid index.
    uint slot = svGroupID.x;
    SectionInfo section = sections[slot];

    gPayload.info = section;
    gPayload.sectionSlot = slot;

    float3 mn = float3(section.pos) - params.cameraSection;
    float3 mx = mn + float3(16.0);

    // Frustum culling only; Hi-Z + visibility logic still disabled for
    // bring-up. (Rejections are recorded by the occlusion pass, which tests
    // every section — recording here too would double-count.)
    bool frustumPass = frustumVisible(params.viewProjection, mn, mx);
    bool wasVisible = (previousVisibility[slot / 32] & (1u << (slot & 31))) != 0;

    // Solid geometry plus cutout, which is alpha-tested by the fragment stage
    // before it may contribute occluder depth to the Hi-Z chain.
    if(section.valid == 1 && frustumPass && wasVisible
        && section.solidQuadCount + section.cutoutQuadCount > 0) {
        DispatchMesh((section.solidQuadCount + section.cutoutQuadCount + MESH_THREADS_PER_WORKGROUP - 1) / MESH_THREADS_PER_WORKGROUP, 1, 1, gPayload);
    }
}

// Each mesh thread handles one quad; mesh threadgroup k of a DispatchMesh
// handles quads [32k, 32k+32) of the payload's section.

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
    uint groupQuadBase = QUADS_PER_MESH_WORKGROUP * svGroupID.x;
    uint solidQuads = taskPayload.info.solidQuadCount;
    uint totalQuads = solidQuads + taskPayload.info.cutoutQuadCount;
    // Quads this mesh threadgroup emits. Every thread of the workgroup must
    // call SetMeshOutputCounts with the SAME counts (Metal defaults to zero
    // primitives otherwise), so early returns are guards, not exits.
    uint emitted = min(MESH_THREADS_PER_WORKGROUP, totalQuads - min(groupQuadBase, totalQuads));
    SetMeshOutputCounts(emitted * 4, emitted * 2);

    uint tid = svGroupThreadID.x;
    if (tid >= emitted)
    {
        return;
    }
    uint localQuadIndex = groupQuadBase + tid;

    // Solid quads first, then cutout. The cutout fragments are alpha-tested by
    // the fragment shader before they write depth.
    uint wordBase = localQuadIndex < solidQuads
        ? taskPayload.info.solidOffset + localQuadIndex * 16
        : taskPayload.info.cutoutOffset + (localQuadIndex - solidQuads) * 16;

    // Positions are section-local in 1/16-block units (pack_vertex_words).
    float3 origin = float3(taskPayload.info.pos) - params.cameraSection;

    uint base = svGroupThreadID.x * 4;
    [unroll]
    for (int v = 0; v < 4; v++)
    {
        uint w = sectionQuads[wordBase + v * 4];
        uint w1 = sectionQuads[wordBase + v * 4 + 1];
        uint w2 = sectionQuads[wordBase + v * 4 + 2];
        uint flags = (w >> 24) & 7;
        float3 local = (
            float3(w & 0xff, (w >> 8) & 0xff, (w >> 16) & 0xff)
            + float3(flags & 1, (flags >> 1) & 1, (flags >> 2) & 1) * 256.0
        ) * (1.0 / 16.0);

        VertexOut out;
        out.position = mul(params.viewProjection, float4(origin + local, 1.0));
        if ((w & 0x40000000u) != 0u)
        {
            out.position.z *= 1.00001;
        }
        out.uv = float2(w1 & 0xffff, (w1 >> 16) & 0xffff);
        out.spriteLayer = w2 & 0xffff;
        vertices[base + v] = out;
    }

    // Same winding as the mesher: [1, 3, 0, 2, 3, 1].
    indices[svGroupThreadID.x * 2 + 0] = uint3(base + 1, base + 3, base + 0);
    indices[svGroupThreadID.x * 2 + 1] = uint3(base + 2, base + 3, base + 1);
}