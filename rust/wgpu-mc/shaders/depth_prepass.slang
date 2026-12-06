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

    bool wasVisible = (parameters.previousVisibility[slot / 4] >> (slot & 31)) == 1;

    float3 mn = float3(section.pos);
    float3 mx = mn + float3(16.0);

    if(frustumVisible(parameters.viewProjection, mn, mx)) {
        if(!wasVisible) {
            uint index = parameters.rejectedIndex[0].add(1);
            parameters.rejected[index] = slot;
        } else {
            DispatchMesh(section.quadCount / MESH_THREADS_PER_WORKGROUP, 1, 1, gPayload);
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
    //AGENT: check math
    var quadWordIndex = taskPayload.info.offset + svGroupThreadID.x + (QUADS_PER_MESH_WORKGROUP * svGroupID.x);

    //AGENT: fill in. get position of vertex, and output indexed quad as 2 tris.
}
