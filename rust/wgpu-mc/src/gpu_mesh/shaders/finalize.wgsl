// Convert per-layer quad counters into 16-byte non-indexed indirect commands.
//
// This runs in a separate compute pass after the meshing dispatch. The dispatch
// is (3, 1, 1), one invocation per layer. Counters are reset here so the next
// meshing pass starts from zero without a CPU clear.

struct MeshParams {
    active_count: u32,
    section_capacity: u32,
    quad_capacity: u32,
    layer_count: u32,
};

@group(0) @binding(0) var<uniform> params: MeshParams;
@group(0) @binding(1) var<storage, read_write> layer_counters: array<atomic<u32>, 3>;
@group(0) @binding(2) var<storage, read_write> commands: array<u32>;

@compute @workgroup_size(1, 1, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let layer = id.x;
    if (layer >= params.layer_count) {
        return;
    }

    let count = min(atomicLoad(&layer_counters[layer]), params.quad_capacity);
    let base = layer * 4u;
    let non_empty = count > 0u;

    // vertex_count, instance_count, first_vertex, first_instance
    commands[base + 0u] = count * 6u;
    commands[base + 1u] = select(0u, 1u, non_empty);
    // The vertex shader sees vertex_index including first_vertex, so each layer's
    // arena can be addressed without a per-draw uniform.
    commands[base + 2u] = select(0u, layer * params.quad_capacity * 6u, non_empty);
    commands[base + 3u] = 0u;

    atomicStore(&layer_counters[layer], 0u);
}
