// GPU-driven depth prepass: task shader culls sections, mesh shader expands
// each section's quads straight into the depth attachment.
//
// One task thread per section slot. Sections come in through
// `previousVisible` (the section indices drawn last frame, or all sections on
// the first frame); surviving slots are appended to `currentVisible` (next
// frame's input) and emitted as mesh shader work.
//
// Buffer conventions (host must maintain):
//   previousVisible[0]  = section count, entries from [1]
//   currentVisible[0]   = count, reset to 0 by the host each frame
//   rejectedIndex[0]    = count, reset to 0 by the host each frame
//   sections[i].offset  = word offset of the section's first vertex word in
//                         the section vertex buffer (4 words per vertex)

struct SectionInfo
{
    int3 pos;      // section coordinates (16 blocks each)
    uint offset;   // word offset of first vertex word in the section buffer
    uint quadCount;
}

struct TaskInput
{
    StructuredBuffer<uint> previousVisible;
    RWStructuredBuffer<uint> currentVisible;
    RWStructuredBuffer<uint> rejected;
    RWStructuredBuffer<Atomic<uint>> rejectedIndex;
    StructuredBuffer<SectionInfo> sections;
    StructuredBuffer<uint> sectionVertices; // 4 words per vertex
    float4x4 viewProjection;                // camera-relative, reversed-Z
}

// One meshlet covers QUADS_PER_MESHLET quads: 32 threads x 1 quad each =
// 128 vertices / 64 primitives per mesh group, inside Metal's mesh limits.
static const uint QUADS_PER_MESHLET = 32;
static const uint TASK_THREADS = 32;
static const uint MAX_MESHLETS_PER_GROUP = TASK_THREADS; // payload slots
static const uint MAX_QUADS_PER_SECTION = 512;           // quad cap per section

struct MeshletRef
{
    uint sectionIndex;
    uint quadOffset; // first quad of this meshlet within the section
}

struct TaskPayload
{
    MeshletRef meshlets[MAX_MESHLETS_PER_GROUP];
}

struct VertexOut
{
    float4 position : SV_Position;
}

// Conservative quick frustum test on a 16-block AABB. Rejects only when every
// corner is behind the eye plane or the projected bounds miss the viewport.
bool frustumVisible(float4x4 mvp, float3 mn, float3 mx)
{
    float3 ndcMin = float3(1e30, 1e30, 1e30);
    float3 ndcMax = float3(-1e30, -1e30, -1e30);
    int behind = 0;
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
            float3 ndc = clip.xyz / clip.w;
            ndcMin = min(ndcMin, ndc);
            ndcMax = max(ndcMax, ndc);
        }
        else
        {
            behind++;
        }
    }
    if (behind == 8)
    {
        return false;
    }
    return !(ndcMax.x < -1.0 || ndcMin.x > 1.0 || ndcMax.y < -1.0 || ndcMin.y > 1.0);
}

groupshared TaskPayload gPayload;
groupshared Atomic<uint> gMeshletCount;

[shader("task")]
[numthreads(TASK_THREADS, 1, 1)]
void taskMain(
    uint3 svGroupThreadID : SV_GroupThreadID,
    uint3 svGroupID : SV_GroupID,
    ParameterBlock<TaskInput> parameters)
{
    uint lane = svGroupThreadID.x;
    if (lane == 0)
    {
        gMeshletCount.store(0);
    }
    GroupMemoryBarrierWithGroupSync();

    // One section per thread.
    uint slot = svGroupID.x * TASK_THREADS + lane;
    uint count = parameters.previousVisible[0];
    if (slot < count)
    {
        uint sectionIndex = parameters.previousVisible[1 + slot];
        SectionInfo section = parameters.sections[sectionIndex];

        float3 mn = float3(section.pos) * 16.0;
        float3 mx = mn + 16.0;
        if (frustumVisible(parameters.viewProjection, mn, mx))
        {
            // Visible: remember for next frame and queue its meshlets.
            uint visibleSlot;
            InterlockedAdd(parameters.currentVisible[0], 1, visibleSlot);
            parameters.currentVisible[1 + visibleSlot] = sectionIndex;

            uint quads = min(section.quadCount, MAX_QUADS_PER_SECTION);
            uint meshlets = (quads + QUADS_PER_MESHLET - 1) / QUADS_PER_MESHLET;
            for (uint k = 0; k < meshlets; k++)
            {
                uint meshletSlot = gMeshletCount.add(1);
                if (meshletSlot < MAX_MESHLETS_PER_GROUP)
                {
                    gPayload.meshlets[meshletSlot].sectionIndex = sectionIndex;
                    gPayload.meshlets[meshletSlot].quadOffset = k * QUADS_PER_MESHLET;
                }
            }
        }
        else
        {
            // Not on screen: remember the rejection and drop it.
            uint rejectedSlot = parameters.rejectedIndex[0].add(1);
            parameters.rejected[rejectedSlot] = sectionIndex;
        }
    }

    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        uint meshletCount = min(gMeshletCount.load(), MAX_MESHLETS_PER_GROUP);
        DispatchMesh(meshletCount, 1, 1, gPayload);
    }
}

[shader("mesh")]
[outputtopology("triangle")]
[numthreads(TASK_THREADS, 1, 1)]
void meshMain(
    uint3 svGroupThreadID : SV_GroupThreadID,
    uint3 svGroupID : SV_GroupID,
    in payload TaskPayload taskPayload,
    ParameterBlock<TaskInput> parameters,
    OutputVertices<VertexOut, 128> vertices,
    OutputIndices<uint3, 64> indices)
{
    MeshletRef meshlet = taskPayload.meshlets[svGroupID.x];
    SectionInfo section = parameters.sections[meshlet.sectionIndex];
    uint quad = svGroupThreadID.x;
    uint quadCount = section.quadCount > meshlet.quadOffset
        ? min(section.quadCount - meshlet.quadOffset, QUADS_PER_MESHLET)
        : 0;

    SetMeshOutputCounts(quadCount * 4, quadCount * 2);
    if (quad >= quadCount)
    {
        return;
    }

    // Vertex word 0 packs the position as x | y<<8 | z<<16, in 1/16-block
    // units within the section (see Vertex::to_words in mesher.rs).
    uint wordBase = section.offset + (meshlet.quadOffset + quad) * 4 * 4;
    [unroll]
    for (int v = 0; v < 4; v++)
    {
        uint w = parameters.sectionVertices[wordBase + uint(v)];
        float3 local = float3(
            float(w & 0xff),
            float((w >> 8) & 0xff),
            float((w >> 16) & 0xff)) * 0.0625;
        float3 world = float3(section.pos) * 16.0 + local;
        VertexOut out;
        out.position = mul(parameters.viewProjection, float4(world, 1.0));
        vertices[quad * 4 + uint(v)] = out;
    }

    // Same winding as the mesher: [1, 3, 0, 2, 3, 1].
    uint base = quad * 4;
    indices[quad * 2 + 0] = uint3(base + 1, base + 3, base + 0);
    indices[quad * 2 + 1] = uint3(base + 0, base + 3, base + 1);
}
