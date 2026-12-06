// Shared types and helpers for the section-driven task/mesh shaders
// (depth_prepass.slang and occlusion.slang). Import this module from both.

public struct SectionInfo
{
    public int3 pos;      // section coordinates (16 blocks each)
    public uint offset;   // word offset of first vertex word in the section buffer
    public uint quadCount;
}

public struct TaskInput
{
    public StructuredBuffer<uint> previousVisibility;
    public RWStructuredBuffer<Atomic<uint>> currentVisibility;
    public RWStructuredBuffer<uint> rejected;
    public RWStructuredBuffer<Atomic<uint>> rejectedIndex;
    public StructuredBuffer<SectionInfo> sections;
    public StructuredBuffer<uint> sectionVertices; // 4 words per vertex
    public float4x4 viewProjection;                // camera-relative, reversed-Z
    // Hi-Z mip chain as a 2D texture array: layer i = mip level i. Texels hold
    // the max (closest, reversed-Z) depth of their 2^i x 2^i base-pixel block.
    public Texture2DArray<float> hizChain;
    public uint2 hizSize; // chain base dimensions in texels (mip 0)
    public uint hizMipCount;
}

public struct TaskPayload
{
    public SectionInfo info;
}

// Each mesh thread handles QUADS_PER_MESH_THREAD quads.
public static const uint QUADS_PER_MESH_THREAD = 1;
public static const uint MESH_THREADS_PER_WORKGROUP = 32;
public static const uint QUADS_PER_MESH_WORKGROUP = MESH_THREADS_PER_WORKGROUP * QUADS_PER_MESH_THREAD;

// Conservative quick frustum test on a 16-block AABB. Rejects only when every
// corner is behind the eye plane or the projected bounds miss the viewport.
public bool frustumVisible(float4x4 mvp, float3 mn, float3 mx)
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
