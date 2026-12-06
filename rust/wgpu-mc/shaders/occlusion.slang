//occlusion pass, which does the hi-z testing for each section, and records the data to the current visibility buffer
//for the next frame. all sections are re-tested here

import section_common;

//this is passed to the fragment shader and must contain all the unpacked data
struct VertexOut {
    //AGENT: fill in according to GpuFace::pack (but this is the unpacked layout ofc)
    //add an unpack function to this struct that takes in the words

    //this is what the fragment shader will receive
}

groupshared TaskPayload gPayload;

ConstantBuffer<uint> prevSectionsCount;

//Check if the desired depth is closer or equal depth to the max Z in the hi-z chain by finding
//the mip where a 2x2 texel grid represents the desired section of the depth
bool hizTest(uint2 minX, uint2 maxX, float minDepth) {
    //AGENT: fill in. look mesher-gpu/src/lib.rs occlusion_cull for a reference, but keep the code more minimal
}

//AGENT: add hi-z texture array chain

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
    SectionInfo section = parameters.sections[slot];

    float3 mn = float3(section.pos);
    float3 mx = mn + float3(16.0);

    bool currentlyVisible = false;

    if(frustumVisible(parameters.viewProjection, mn, mx)) {
        uint2 sectionMinCoords; //2d coordinates, section min NDC projected to depth texture
        uint2 sectionMaxCoords;
        float sectionClosest; //We are checking if the closest point is still farther away than the hi-z, so this must be the
        //closest depth to the camera
        bool hizPass = hizTest(sectionMinCoords, sectionMaxCoords, sectionClosest);
        currentlyVisible = hizPass;
        if(hizPass) DispatchMesh((section.quadCount + MESH_THREADS_PER_WORKGROUP - 1) / MESH_THREADS_PER_WORKGROUP, 1, 1, gPayload);
    }

    uint visibilityBit = currentlyVisible ? 1 : 0 ;
    //Set the visibility for the buffer
    parameters.currentVisibility[slot / 4].or((visibilityBit) << (slot & 31));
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
    var localQuadIndex = svGroupThreadID.x + (QUADS_PER_MESH_WORKGROUP * svGroupID.x);
    var globalBufferQuadIndex = taskPayload.info.offset + localQuadIndex;

    bool validQuad = localQuadIndex < taskPayload.info.quadCount;

    bool hizPass = false; //agent: fill in

    bool emitQuad = hizPass && validQuad;

    uint quadSlot = 0;
    if(emitQuad) {
        InterlockedAdd(quadCount, 1, quadSlot);
    }
    GroupMemoryBarrierWithGroupSync();

    SetMeshOutputCounts(quadCount * 4, quadCount * 2);

    if(emitQuad) {
        //AGENT: fill in
    }
}
