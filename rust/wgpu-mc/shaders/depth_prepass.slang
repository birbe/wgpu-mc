import section_common;

struct VertexOut
{
    float4 position : SV_Position;
}

groupshared TaskPayload gPayload;

ConstantBuffer<uint> prevSectionsCount;

[shader("task")]
[numthreads(1, 1, 1)]
void taskMain(
    uint3 svGroupThreadID : SV_GroupThreadID,
    uint3 svGroupID : SV_GroupID,
    ParameterBlock<TaskInput> parameters)
{
    // One section per thread.
    uint slot = svGroupID.x;
    SectionInfo section = parameters.sections[slot];

    gPayload.info = section;

    bool wasVisible = ((parameters.previousVisibility[slot / 32] >> (slot & 31)) & 1) != 0;

    float3 mn = float3(section.pos);
    float3 mx = mn + float3(16.0);

    if(frustumVisible(parameters.viewProjection, mn, mx)) {
        if(!wasVisible) {
            uint index = parameters.rejectedIndex[0].add(1);
            parameters.rejected[index] = slot;
        } else {
            DispatchMesh((section.quadCount + MESH_THREADS_PER_WORKGROUP - 1) / MESH_THREADS_PER_WORKGROUP, 1, 1, gPayload);
        }
    }
}

//each mesh thread handles 1 quad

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
    // Each thread handles one quad of this section's meshlet.
    uint localQuadIndex = svGroupThreadID.x + (QUADS_PER_MESH_WORKGROUP * svGroupID.x);
    if (localQuadIndex >= taskPayload.info.quadCount)
    {
        return;
    }

    // Each quad is 4 vertices x 4 words (pack_vertex_words); only word 0
    // (the position) is needed for the depth prepass. Section-local
    // positions are in 1/16-block units, with flag bits restoring the
    // 256 (= section edge) case.
    float3 origin = float3(taskPayload.info.pos);
    uint wordBase = taskPayload.info.offset + localQuadIndex * 4 * 4;

    uint base = svGroupThreadID.x * 4;
    [unroll]
    for (int v = 0; v < 4; v++)
    {
        uint w = parameters.sectionVertices[wordBase + v * 4];
        uint flags = (w >> 24) & 7;
        float3 local = (
            float3(w & 0xff, (w >> 8) & 0xff, (w >> 16) & 0xff)
            + float3(flags & 1, (flags >> 1) & 1, (flags >> 2) & 1) * 256.0
        ) * (1.0 / 16.0);

        VertexOut out;
        out.position = mul(parameters.viewProjection, float4(origin + local, 1.0));
        vertices[base + v] = out;
    }

    // Same winding as the mesher: [1, 3, 0, 2, 3, 1].
    indices[svGroupThreadID.x * 2 + 0] = uint3(base + 1, base + 3, base + 0);
    indices[svGroupThreadID.x * 2 + 1] = uint3(base + 0, base + 3, base + 1);
}
