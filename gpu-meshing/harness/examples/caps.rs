use wgpu::Features;

fn main() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::all(),
        flags: wgpu::InstanceFlags::default(),
        memory_budget_thresholds: Default::default(),
        backend_options: Default::default(),
        display: None,
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: false,
        compatible_surface: None,
        apply_limit_buckets: false,
    }))
    .expect("adapter");
    let info = adapter.get_info();
    let f = adapter.features();
    let d = adapter.get_downlevel_capabilities();
    let l = adapter.limits();
    println!(
        "adapter: {} ({:?}, {:?})",
        info.name, info.backend, info.device_type
    );
    println!(
        "MULTI_DRAW_INDIRECT_COUNT feature: {}",
        f.contains(Features::MULTI_DRAW_INDIRECT_COUNT)
    );
    println!(
        "INDIRECT_FIRST_INSTANCE feature: {}",
        f.contains(Features::INDIRECT_FIRST_INSTANCE)
    );
    println!(
        "TIMESTAMP_QUERY feature: {}",
        f.contains(Features::TIMESTAMP_QUERY)
    );
    println!(
        "TIMESTAMP_QUERY_INSIDE_PASSES: {}",
        f.contains(Features::TIMESTAMP_QUERY_INSIDE_PASSES)
    );
    println!("IMMEDIATES feature: {}", f.contains(Features::IMMEDIATES));
    println!(
        "downlevel INDIRECT_EXECUTION: {}",
        d.flags.contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION)
    );
    println!(
        "downlevel FRAGMENT_STORAGE: {}",
        d.flags.contains(wgpu::DownlevelFlags::FRAGMENT_STORAGE)
    );
    println!(
        "max_storage_buffers_per_shader_stage: {}",
        l.max_storage_buffers_per_shader_stage
    );
    println!(
        "max_storage_buffer_binding_size: {} MiB",
        l.max_storage_buffer_binding_size / (1024 * 1024)
    );
    println!("max_buffer_size: {} MiB", l.max_buffer_size / (1024 * 1024));
    println!(
        "max_uniform_buffer_binding_size: {} KiB",
        l.max_uniform_buffer_binding_size / 1024
    );
    println!("max_bind_groups: {}", l.max_bind_groups);
}
