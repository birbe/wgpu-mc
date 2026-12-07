// Shared types and helpers for the section-driven task/mesh shaders
// (depth_prepass.slang and occlusion.slang). Import this module from both.

public struct SectionInfo
{
    public int3 pos;             // section min corner, world blocks
    public uint solidOffset;     // word offset of the solid layer's first packed-quad word
    public uint solidQuadCount;
    public uint cutoutOffset;    // same, for the cutout layer
    public uint cutoutQuadCount;
    public uint valid;           // 0 = empty slot; task shaders early-out on this
}

// Per-frame constants, bound as the default constant buffer. Host packing
// (render/terrain/mod.rs `FRAME_PARAMS_SIZE`): cameraSection @0,
// viewProjection @16, hizSize @80, hizMipCount @88, meshGroupsPerSection @92,
// gameTime @96.
public struct TaskParams
{
    // World-blocks offset of the camera section's origin; shader-side geometry
    // is made camera-relative by subtracting this before viewProjection.
    public float3 cameraSection;
    public float4x4 viewProjection;                // camera-relative, reversed-Z
    public uint2 hizSize; // chain base dimensions in texels (mip 0)
    public uint hizMipCount;
    // Mesh-only dispatch (no task/payload, which wgpu-hal Metal cannot
    // support: it never sets MTLMeshRenderPipelineDescriptor
    // payloadMemoryLength). Each section gets
    // `meshGroupsPerSection = ceil(maxQuads / 32)` mesh workgroups; group g
    // handles section g / meshGroupsPerSection, quad base
    // (g % meshGroupsPerSection) * 32. @92.
    public uint meshGroupsPerSection;
    // Game ticks, including the fractional partial tick. Animated texture
    // frames are selected/interpolated from this.
    public float gameTime;
}

// Animated textures. `animationEntries` is indexed by the sprite's base
// texture-array layer (the layer stored in the packed vertex). Each entry
// points at a per-tick timeline; layer1/layer2 are the two atlas layers to
// blend, and frameStart/frameDuration drive interpolation.
public struct AnimationEntry
{
    public uint timelineOffset;
    public uint cycleTicks;
    public uint flags; // bit 0 = interpolate
    public uint width;
    public uint height;
    public uint pad;
}

public struct AnimationTick
{
    public uint layer1;
    public uint layer2;
    public uint frameStart;
    public uint frameDuration;
}

// Explicitly bound resources. wgpu's Metal backend assigns buffers/textures
// to native slots per type in bind-group declaration order (render/mesh.rs
// `task_shader_bind_group_layout`): bindings 0-6+8 are buffers -> [[buffer(0)]]
// ..[[buffer(7)]], binding 7 is a texture -> [[texture(0)]]. These attributes
// pin the generated MSL to exactly those slots for every entry point in the
// importing module.
[vk::binding(0, 0)] public StructuredBuffer<uint> previousVisibility;
[vk::binding(1, 0)] public RWStructuredBuffer<Atomic<uint>> currentVisibility;
[vk::binding(2, 0)] public RWStructuredBuffer<uint> rejected;
[vk::binding(3, 0)] public RWStructuredBuffer<Atomic<uint>> rejectedIndex;
[vk::binding(4, 0)] public StructuredBuffer<SectionInfo> sections;
// Packed quads: 4 vertices x 4 words each (pack_vertex_words).
[vk::binding(5, 0)] public StructuredBuffer<uint> sectionQuads;
[vk::binding(6, 0)] public ConstantBuffer<TaskParams> params;
[vk::binding(7, 0)] public Texture2DArray<float> hizChain;
// Animation tables: per-base-layer entries and the flattened per-tick
// timeline. Both are static for a resource generation; only gameTime changes
// per frame.
[vk::binding(8, 0)] public StructuredBuffer<AnimationEntry> animationEntries;
[vk::binding(9, 0)] public StructuredBuffer<AnimationTick> animationTicks;

// Note: there is no "section count" uniform — the host dispatches exactly
// section_table.count() task workgroups, so svGroupID.x is always a valid
// slot index.

public struct TaskPayload
{
    public SectionInfo info;
    // Stable visibility-bit index for the section emitted by the task shader.
    public uint sectionSlot;
}

// Each mesh thread handles QUADS_PER_MESH_THREAD quads.
public static const uint QUADS_PER_MESH_THREAD = 1;
public static const uint MESH_THREADS_PER_WORKGROUP = 32;
public static const uint QUADS_PER_MESH_WORKGROUP = MESH_THREADS_PER_WORKGROUP * QUADS_PER_MESH_THREAD;

// Conservative quick frustum test on a 16-block AABB. Rejects only when every
// corner is behind the eye plane or the projected bounds miss the viewport.
public bool frustumVisible(float4x4 mvp, float3 mn, float3 mx)
{
    // Homogeneous clip-space plane tests. Reject only when every corner is
    // outside the same plane, so a box that contains the eye or crosses the
    // near plane is kept. (The old version divided by w and dropped corners
    // with w <= 0, which could reject the box containing the camera.)
    bool anyFront = false;
    bool allLeft = true;
    bool allRight = true;
    bool allBottom = true;
    bool allTop = true;
    bool allNear = true;
    bool allFar = true;
    [unroll]
    for (int c = 0; c < 8; c++)
    {
        float3 corner = float3(
            (c & 1) != 0 ? mx.x : mn.x,
            (c & 2) != 0 ? mx.y : mn.y,
            (c & 4) != 0 ? mx.z : mn.z);
        float4 clip = mul(mvp, float4(corner, 1.0));

        anyFront = anyFront || clip.w > 0.0;
        allLeft = allLeft && (clip.x + clip.w < 0.0);
        allRight = allRight && (clip.w - clip.x < 0.0);
        allBottom = allBottom && (clip.y + clip.w < 0.0);
        allTop = allTop && (clip.w - clip.y < 0.0);
        // WebGPU clip volume is 0 <= z <= w (the projection's reversed-Z
        // mapping only swaps near/far, not the volume).
        allFar = allFar && (clip.z < 0.0);
        allNear = allNear && (clip.w - clip.z < 0.0);
    }

    if (!anyFront)
    {
        return false;
    }
    return !(allLeft || allRight || allBottom || allTop || allNear || allFar);
}
