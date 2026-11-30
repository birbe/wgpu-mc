//! Real-world stress harness: fastanvil world -> CPU reference vs batched
//! rust-gpu compute mesher.
//!
//! Run with:
//!   cargo run --release -p gpu-meshing-harness --bin stress -- \
//!     --world /Users/river/wgpu-mc/fabric/run/saves/NewWorld \
//!     --sections 20000 --correctness 5000 --batch 32 --iters 20

use std::borrow::Cow;
use std::error::Error;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use gpu_meshing_harness::cmp::{self, CpuMesh, mesh_cpu, percentile};
use gpu_meshing_harness::real_models::{AssetStore, build_real_model_table};
use gpu_meshing_harness::world::{
    LoadOptions, SectionSource, discover_region_dirs, load_world, shuffled_indices,
};
use shared_mesh::{
    COUNTER_FACE, COUNTER_INDEX, COUNTER_OVERFLOW, COUNTER_VERTEX, MAX_INDICES, MAX_VERTEX_WORDS,
    MAX_VERTICES, ModelTable, SectionInput, dense_stone_section, sample_table,
};

const DEFAULT_WORLD: &str = "/Users/river/wgpu-mc/fabric/run/saves/NewWorld";

#[derive(Clone, Debug)]
struct Opts {
    world: PathBuf,
    assets: Option<PathBuf>,
    region_dir: Option<PathBuf>,
    regions: Option<Vec<String>>,
    max_regions: Option<usize>,
    sections: usize,
    correctness: usize,
    batch: usize,
    iters: usize,
    backend: String,
    seed: u64,
}

fn usage() -> &'static str {
    "stress [--world PATH] [--region-dir PATH] [--regions r.x.z,...] [--max-regions N]\n\
           [--sections N] [--correctness N] [--batch N] [--iters N]\n\
           [--backend both|cpu|gpu] [--seed N]\n\
     Defaults: --world /Users/river/wgpu-mc/fabric/run/saves/NewWorld\n\
               --sections 20000 --correctness 5000 --batch 32 --iters 20 --backend both"
}

fn parse_args() -> Result<Opts, String> {
    let mut o = Opts {
        world: PathBuf::from(DEFAULT_WORLD),
        assets: None,
        region_dir: None,
        regions: None,
        max_regions: None,
        sections: 20_000,
        correctness: 5_000,
        batch: 32,
        iters: 20,
        backend: "both".into(),
        seed: 0x5EED_1234,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let mut next = |name: &str| -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match a.as_str() {
            "--world" => o.world = PathBuf::from(next("--world")?),
            "--assets" => o.assets = Some(PathBuf::from(next("--assets")?)),
            "--region-dir" => o.region_dir = Some(PathBuf::from(next("--region-dir")?)),
            "--regions" => {
                o.regions = Some(
                    next("--regions")?
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                )
            }
            "--max-regions" => {
                o.max_regions = Some(
                    next("--max-regions")?
                        .parse()
                        .map_err(|e| format!("--max-regions: {e}"))?,
                )
            }
            "--sections" => {
                o.sections = next("--sections")?
                    .parse()
                    .map_err(|e| format!("--sections: {e}"))?
            }
            "--correctness" => {
                o.correctness = next("--correctness")?
                    .parse()
                    .map_err(|e| format!("--correctness: {e}"))?
            }
            "--batch" => {
                o.batch = next("--batch")?
                    .parse::<usize>()
                    .map_err(|e| format!("--batch: {e}"))?
                    .max(1)
            }
            "--iters" => {
                o.iters = next("--iters")?
                    .parse::<usize>()
                    .map_err(|e| format!("--iters: {e}"))?
                    .max(1)
            }
            "--backend" => {
                let b = next("--backend")?;
                if !matches!(b.as_str(), "both" | "cpu" | "gpu") {
                    return Err(format!("--backend must be both|cpu|gpu, got {b}"));
                }
                o.backend = b;
            }
            "--seed" => {
                o.seed = next("--seed")?
                    .parse()
                    .map_err(|e| format!("--seed: {e}"))?
            }
            "-h" | "--help" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}\n{}", usage())),
        }
        i += 1;
    }
    if o.batch > 256 {
        return Err("--batch must be <= 256".into());
    }
    Ok(o)
}

fn main() -> Result<(), Box<dyn Error>> {
    let opts = parse_args()?;
    let run_cpu = opts.backend == "cpu" || opts.backend == "both";
    let run_gpu = opts.backend == "gpu" || opts.backend == "both";
    let compare_cpu = opts.backend == "both";

    println!("=== gpu-meshing stress harness ===");
    println!(
        "world={} sections={} correctness={} batch={} iters={} backend={}",
        opts.world.display(),
        opts.sections,
        opts.correctness,
        opts.batch,
        opts.iters,
        opts.backend
    );

    let region_dir = match &opts.region_dir {
        Some(d) => d.clone(),
        None => {
            let candidates = discover_region_dirs(&opts.world);
            println!("region dirs discovered under {}:", opts.world.display());
            for (p, bytes, files) in candidates.iter().take(10) {
                println!(
                    "  {} : {} files, {:.1} MiB",
                    p.display(),
                    files,
                    *bytes as f64 / (1024.0 * 1024.0)
                );
            }
            if candidates.is_empty() {
                if opts.world.extension().is_some_and(|e| e == "mca") {
                    opts.world.parent().unwrap().to_path_buf()
                } else {
                    return Err(
                        format!("no region dirs found under {}", opts.world.display()).into(),
                    );
                }
            } else {
                let (p, _, _) = &candidates[0];
                println!("using largest region dir: {}", p.display());
                p.clone()
            }
        }
    };

    let target_sections = opts.sections.max(opts.correctness);
    let load_start = Instant::now();
    let world = load_world(&LoadOptions {
        region_dir: region_dir.clone(),
        region_filter: opts.regions.clone(),
        max_regions: opts.max_regions,
        target_sections,
        center_chunk: None,
        chunk_radius: 0,
        keep_non_air: true,
    })?;
    let load_elapsed = load_start.elapsed();
    println!(
        "\nloaded {} solid sections (reservoir sample) from {} region file(s), {} chunks, {} chunk sections seen, {} solid candidates in {:?}",
        world.sections.len(),
        world.region_files.len(),
        world.chunks,
        world.sections_seen,
        world.solid_candidates,
        load_elapsed
    );
    println!("data versions: {:?}", world.data_versions);
    println!("fastanvil: {}", world.fastanvil_note);
    println!("status counts: {:?}", world.statuses);
    println!(
        "distinct solid states: {} (air/liquid/plant palette entries map to state 0)",
        world.registry.solid_count()
    );
    if world.parse_errors > 0 {
        println!("chunk/section parse errors: {}", world.parse_errors);
        for e in &world.parse_error_samples {
            println!("  {e}");
        }
    }
    if world.sections.len() < opts.correctness {
        println!(
            "WARNING: only {} sections available, fewer than requested correctness {}",
            world.sections.len(),
            opts.correctness
        );
    }

    let assets = match &opts.assets {
        Some(path) => AssetStore::open(path)?,
        None => AssetStore::auto_detect()?,
    };
    let (model_table, real_stats) = build_real_model_table(&assets, &world.registry)?;
    println!(
        "real models: assets={} blockstates={} variants={} multipart_cases={}",
        real_stats.source,
        real_stats.blockstate_files,
        real_stats.variant_keys,
        real_stats.multipart_cases
    );
    println!(
        "model table: states {}/{} resolved ({} missing), {} models, {} faces, {} sprites, {} missing textures, {} clamped vertices, {:.1} KiB",
        real_stats.states_resolved,
        real_stats.states_total,
        real_stats.states_missing,
        real_stats.models,
        real_stats.faces,
        real_stats.sprites,
        real_stats.missing_textures,
        real_stats.clamped_vertices,
        real_stats.table_bytes as f64 / 1024.0
    );
    println!(
        "model table GPU mirror: {:.1} KiB (fixed stride)",
        real_stats.gpu_table_bytes as f64 / 1024.0
    );

    let n = world.sections.len();
    let order = shuffled_indices(n, opts.seed);
    let correctness_n = opts.correctness.min(n);
    let throughput_n = opts.sections.min(n);
    let correctness_idx = &order[..correctness_n];
    let throughput_idx = &order[..throughput_n];
    println!(
        "selection: {} correctness, {} throughput (deterministic shuffle seed {:#x})",
        correctness_n, throughput_n, opts.seed
    );

    let mut cpu_faces_total = 0u64;
    let mut cpu_vertices_total = 0u64;

    // --- CPU correctness/throughput ---------------------------------------
    if run_cpu {
        println!("\n--- CPU reference ---");
        println!("CPU throughput pass ({} sections)", throughput_n);
        let mut tput_times = Vec::with_capacity(throughput_n);
        let mut faces = 0u64;
        let mut verts = 0u64;
        let mut max_faces = 0usize;
        let mut cpu_overflows = 0usize;
        let start = Instant::now();
        for (i, &idx) in throughput_idx.iter().enumerate() {
            let input = world.sections[idx].to_input();
            let t = Instant::now();
            let mesh = mesh_cpu(&input, &model_table);
            tput_times.push(t.elapsed().as_secs_f64() * 1000.0);
            if mesh.overflow {
                cpu_overflows += 1;
            }
            max_faces = max_faces.max(mesh.faces());
            faces += mesh.faces() as u64;
            verts += mesh.vertices.len() as u64;
            if (i + 1) % 2000 == 0 || i + 1 == throughput_n {
                println!("  cpu throughput {}/{}", i + 1, throughput_n);
            }
        }
        let elapsed = start.elapsed().as_secs_f64();
        let mut sorted = tput_times.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        println!(
            "CPU throughput: {:.3} s total, {} sections, {} faces, {} vertices",
            elapsed, throughput_n, faces, verts
        );
        println!(
            "  {:.1} sections/s, {:.2} Mfaces/s, {:.2} Mvertices/s; max {max_faces} faces/section; CPU overflows={cpu_overflows}",
            throughput_n as f64 / elapsed,
            faces as f64 / elapsed / 1e6,
            verts as f64 / elapsed / 1e6
        );
        println!(
            "CPU per-section: median {:.3} ms, p95 {:.3} ms, mean {:.3} ms",
            percentile(&sorted, 0.5),
            percentile(&sorted, 0.95),
            sorted.iter().sum::<f64>() / sorted.len() as f64
        );
        cpu_faces_total = faces;
        cpu_vertices_total = verts;
    }

    if !run_gpu {
        report_memory(&world, None);
        return Ok(());
    }

    // --- GPU ---------------------------------------------------------------
    println!("\n--- GPU (rust-gpu SPIR-V, batched) ---");
    let gpu_start = Instant::now();
    let mut gpu = pollster::block_on(GpuMesher::new(opts.batch))?;
    println!("GPU init: {:?}", gpu_start.elapsed());
    gpu.upload_table(&model_table);

    let mut gpu_faces_total = 0u64;
    let mut gpu_vertices_total = 0u64;
    let mut mismatches = 0usize;
    let mut mismatch_samples: Vec<String> = Vec::new();
    let mut gpu_upload_ms: Vec<f64> = Vec::new();
    let mut gpu_dispatch_ms: Vec<f64> = Vec::new();
    let mut gpu_readback_ms: Vec<f64> = Vec::new();
    let mut cpu_correct_ms: Vec<f64> = Vec::new();
    let mut cpu_correct_faces = 0u64;

    if compare_cpu || opts.backend == "gpu" {
        println!("GPU correctness pass ({} sections)", correctness_n);
        let mut done = 0usize;
        for batch in correctness_idx.chunks(opts.batch) {
            let inputs: Vec<SectionInput> = batch
                .iter()
                .map(|&idx| world.sections[idx].to_input())
                .collect();

            let cpu_meshes: Vec<CpuMesh> = if compare_cpu {
                inputs
                    .iter()
                    .map(|input| {
                        let t = Instant::now();
                        let mesh = mesh_cpu(input, &model_table);
                        cpu_correct_ms.push(t.elapsed().as_secs_f64() * 1000.0);
                        cpu_correct_faces += mesh.faces() as u64;
                        mesh
                    })
                    .collect()
            } else {
                Vec::new()
            };

            let (upload_ms, dispatch_ms) = gpu.upload_and_dispatch(&inputs);
            let read_start = Instant::now();
            let read = gpu.read_batch(batch.len())?;
            gpu_readback_ms.push(read_start.elapsed().as_secs_f64() * 1000.0);
            gpu_upload_ms.push(upload_ms);
            gpu_dispatch_ms.push(dispatch_ms);

            for (local, &global_idx) in batch.iter().enumerate() {
                let counters = read.counters[local];
                let vcount = counters[COUNTER_VERTEX] as usize;
                let icount = counters[COUNTER_INDEX] as usize;
                let faces = counters[COUNTER_FACE] as usize;
                let overflow = counters[COUNTER_OVERFLOW] != 0;
                gpu_faces_total += faces as u64;
                gpu_vertices_total += vcount as u64;

                if vcount > MAX_VERTICES || icount > MAX_INDICES {
                    mismatches += 1;
                    if mismatch_samples.len() < 5 {
                        mismatch_samples.push(format!(
                            "{}: GPU counts out of range v={vcount} i={icount}",
                            origin(&world.sections[global_idx])
                        ));
                    }
                    continue;
                }
                if faces * 4 != vcount || faces * 6 != icount {
                    mismatches += 1;
                    if mismatch_samples.len() < 5 {
                        mismatch_samples.push(format!(
                            "{}: counter inconsistency faces={faces} v={vcount} i={icount}",
                            origin(&world.sections[global_idx])
                        ));
                    }
                    continue;
                }

                let vstart = local * MAX_VERTEX_WORDS;
                let vwords = &read.vertex_words[vstart..vstart + vcount * 4];
                let istart = local * MAX_INDICES;
                let iwords = &read.index_words[istart..istart + icount];
                let gpu_vertices: Vec<[u32; 4]> = vwords
                    .chunks_exact(4)
                    .map(|c| [c[0], c[1], c[2], c[3]])
                    .collect();

                if compare_cpu {
                    match cmp::compare(&cpu_meshes[local], &gpu_vertices, iwords, overflow) {
                        Ok(()) => {}
                        Err(m) => {
                            mismatches += 1;
                            if mismatch_samples.len() < 5 {
                                mismatch_samples.push(format!(
                                    "{}: {} | {}",
                                    origin(&world.sections[global_idx]),
                                    m.summary,
                                    m.detail
                                ));
                            }
                        }
                    }
                }
            }

            done += batch.len();
            if done % (opts.batch * 20) == 0 || done == correctness_n {
                println!("  gpu correctness {done}/{correctness_n}, mismatches={mismatches}");
            }
        }
        println!(
            "GPU correctness: {} sections, {} faces, {} vertices, mismatches={}",
            correctness_n, gpu_faces_total, gpu_vertices_total, mismatches
        );
        if compare_cpu {
            let mut v = cpu_correct_ms.clone();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "CPU correctness: {} faces, median {:.3} ms/section, p95 {:.3} ms/section",
                cpu_correct_faces,
                percentile(&v, 0.5),
                percentile(&v, 0.95)
            );
        }
        for s in &mismatch_samples {
            println!("  MISMATCH: {s}");
        }
        summarize_batch_phase("GPU correctness upload", &gpu_upload_ms);
        summarize_batch_phase("GPU correctness dispatch submit", &gpu_dispatch_ms);
        summarize_batch_phase("GPU correctness readback (copy+map)", &gpu_readback_ms);
    }

    // --- GPU kernel benchmark on a representative batch --------------------
    let bench_n = opts.batch.min(throughput_n);
    let bench_inputs: Vec<SectionInput> = throughput_idx[..bench_n]
        .iter()
        .map(|&idx| world.sections[idx].to_input())
        .collect();
    let mut bench_faces = 0u64;
    for input in &bench_inputs {
        bench_faces += mesh_cpu(input, &model_table).faces() as u64;
    }
    gpu.upload_table(&model_table);
    let bench = gpu.bench(&bench_inputs, opts.iters.max(3) + 2, 2)?;
    let mut sorted = bench.wall.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = percentile(&sorted, 0.5) / 1000.0;
    let p95 = percentile(&sorted, 0.95) / 1000.0;
    println!(
        "\nGPU kernel bench: {} sections/batch, {} iterations, median {:.3} ms, p95 {:.3} ms per batch \
         (reset+dispatch+sync, no readback)",
        bench_n,
        bench.wall.len(),
        med * 1000.0,
        p95 * 1000.0
    );
    println!(
        "  per-section median {:.3} ms -> {:.1} sections/s, {:.2} Mfaces/s",
        med * 1000.0 / bench_n as f64,
        bench_n as f64 / med,
        bench_faces as f64 / med / 1e6
    );
    if let Some(kernel) = &bench.kernel {
        let mut ks = kernel.clone();
        ks.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let km = percentile(&ks, 0.5) / 1000.0;
        let kp = percentile(&ks, 0.95) / 1000.0;
        println!(
            "  GPU timestamp kernel: median {:.3} ms/batch, p95 {:.3} ms/batch; per-section {:.3} ms -> {:.1} sections/s, {:.2} Mfaces/s",
            km * 1000.0,
            kp * 1000.0,
            km * 1000.0 / bench_n as f64,
            bench_n as f64 / km,
            bench_faces as f64 / km / 1e6
        );
    }

    // --- GPU throughput, no readback --------------------------------------
    println!(
        "\nGPU throughput pass ({} sections, no readback)",
        throughput_n
    );
    let mut upload_total = Duration::ZERO;
    let mut dispatch_total = Duration::ZERO;
    let mut batches = 0usize;
    let mut faces = 0u64;
    let mut verts = 0u64;
    let start = Instant::now();
    for batch in throughput_idx.chunks(opts.batch) {
        let inputs: Vec<SectionInput> = batch
            .iter()
            .map(|&idx| world.sections[idx].to_input())
            .collect();
        let (up, disp) = gpu.upload_and_dispatch(&inputs);
        upload_total += Duration::from_secs_f64(up / 1000.0);
        dispatch_total += Duration::from_secs_f64(disp / 1000.0);
        batches += 1;
        // CPU face counts are only needed for the report; reuse the CPU pass
        // when available.
        if !run_cpu {
            for input in &inputs {
                let m = mesh_cpu(input, &model_table);
                faces += m.faces() as u64;
                verts += m.vertices.len() as u64;
            }
        }
        if batches % 50 == 0 {
            println!("  gpu throughput batch {batches}");
        }
    }
    gpu.sync();
    let elapsed = start.elapsed().as_secs_f64();
    if run_cpu {
        faces = cpu_faces_total;
        verts = cpu_vertices_total;
    }
    println!(
        "GPU throughput: {:.3} s total, {:.1} sections/s, {:.2} Mfaces/s, {:.2} Mvertices/s",
        elapsed,
        throughput_n as f64 / elapsed,
        faces as f64 / elapsed / 1e6,
        verts as f64 / elapsed / 1e6
    );
    println!(
        "  upload enqueue {:.1} ms, dispatch enqueue {:.1} ms, {} batches",
        upload_total.as_secs_f64() * 1000.0,
        dispatch_total.as_secs_f64() * 1000.0,
        batches
    );

    // --- Dense worst case --------------------------------------------------
    println!("\n--- dense worst case (solid stone sections) ---");
    let dense_n = opts.batch.min(64);
    let dense_inputs: Vec<SectionInput> = (0..dense_n).map(|_| dense_stone_section()).collect();
    let dense_table = sample_table();
    gpu.upload_table(&dense_table);
    let dense_cpu: Vec<CpuMesh> = dense_inputs
        .iter()
        .map(|input| mesh_cpu(input, &dense_table))
        .collect();
    let dense_faces_per_section = dense_cpu[0].faces();
    let (_, _) = gpu.upload_and_dispatch(&dense_inputs);
    let read = gpu.read_batch(dense_n)?;
    let mut dense_mismatches = 0usize;
    for local in 0..dense_n {
        let c = read.counters[local];
        let vcount = c[COUNTER_VERTEX] as usize;
        let icount = c[COUNTER_INDEX] as usize;
        let vstart = local * MAX_VERTEX_WORDS;
        let iwords = &read.index_words[local * MAX_INDICES..local * MAX_INDICES + icount];
        let gpu_vertices: Vec<[u32; 4]> = read.vertex_words[vstart..vstart + vcount * 4]
            .chunks_exact(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();
        if cmp::compare(
            &dense_cpu[local],
            &gpu_vertices,
            iwords,
            c[COUNTER_OVERFLOW] != 0,
        )
        .is_err()
        {
            dense_mismatches += 1;
        }
    }
    let dense_total_faces = dense_faces_per_section as u64 * dense_n as u64;
    let dense_bench = gpu.bench(&dense_inputs, opts.iters.max(3) + 2, 2)?;
    let mut ds = dense_bench.wall.clone();
    ds.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let dmed = percentile(&ds, 0.5) / 1000.0;
    println!(
        "dense: {} sections x {} faces = {} faces, mismatches={}",
        dense_n, dense_faces_per_section, dense_total_faces, dense_mismatches
    );
    println!(
        "dense kernel wall: median {:.3} ms/batch, p95 {:.3} ms/batch, {:.2} Mfaces/s ({:.1} sections/s)",
        dmed * 1000.0,
        percentile(&ds, 0.95),
        dense_total_faces as f64 / dmed / 1e6,
        dense_n as f64 / dmed
    );
    if let Some(kernel) = &dense_bench.kernel {
        let mut ks = kernel.clone();
        ks.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let km = percentile(&ks, 0.5) / 1000.0;
        println!(
            "dense GPU timestamp kernel: median {:.3} ms/batch, p95 {:.3} ms/batch, {:.2} Mfaces/s ({:.1} sections/s)",
            km * 1000.0,
            percentile(&ks, 0.95),
            dense_total_faces as f64 / km / 1e6,
            dense_n as f64 / km
        );
    }

    report_memory(&world, Some(&gpu));
    println!("\nDONE: mismatches={mismatches}, dense_mismatches={dense_mismatches}");
    if mismatches > 0 || dense_mismatches > 0 {
        return Err("correctness mismatches found (see above)".into());
    }
    Ok(())
}

fn origin(s: &SectionSource) -> String {
    format!(
        "chunk({}, {}) Y={} solid={}",
        s.chunk_x, s.chunk_z, s.section_y, s.solid_blocks
    )
}

fn summarize_batch_phase(name: &str, times: &[f64]) {
    if times.is_empty() {
        return;
    }
    let mut v = times.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{name}: median {:.3} ms/batch, p95 {:.3} ms/batch ({} batches)",
        percentile(&v, 0.5),
        percentile(&v, 0.95),
        v.len()
    );
}

fn report_memory(world: &gpu_meshing_harness::world::LoadedWorld, gpu: Option<&GpuMesher>) {
    let rss = peak_rss_bytes();
    let section_bytes: usize = world
        .sections
        .iter()
        .map(|s| s.indices.len() * 2 + s.palette.len() * 4)
        .sum();
    println!("\n--- memory ---");
    println!(
        "peak RSS: {:.1} MiB; decoded section cache: {:.1} MiB ({} sections)",
        rss as f64 / (1024.0 * 1024.0),
        section_bytes as f64 / (1024.0 * 1024.0),
        world.sections.len()
    );
    if let Some(g) = gpu {
        println!(
            "GPU buffers: {:.1} MiB",
            g.buffer_bytes() as f64 / (1024.0 * 1024.0)
        );
    }
}

fn peak_rss_bytes() -> u64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) == 0 {
            // macOS reports bytes; Linux reports KiB. This harness targets macOS.
            #[cfg(target_os = "macos")]
            {
                usage.ru_maxrss as u64
            }
            #[cfg(not(target_os = "macos"))]
            {
                usage.ru_maxrss as u64 * 1024
            }
        } else {
            0
        }
    }
}

// ---------------------------------------------------------------------------
// Batched GPU runner
// ---------------------------------------------------------------------------

struct BatchReadback {
    counters: Vec<[u32; 4]>,
    vertex_words: Vec<u32>,
    index_words: Vec<u32>,
}

struct BenchResult {
    wall: Vec<f64>,
    kernel: Option<Vec<f64>>,
}

struct GpuMesher {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    section_buf: wgpu::Buffer,
    table_buf: wgpu::Buffer,
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    counter_buf: wgpu::Buffer,
    params_buf: wgpu::Buffer,
    counter_staging: wgpu::Buffer,
    vertex_staging: wgpu::Buffer,
    index_staging: wgpu::Buffer,
    batch_capacity: usize,
    timestamps: bool,
    timestamp_period_ns: f32,
}

impl GpuMesher {
    async fn new(batch_capacity: usize) -> Result<Self, Box<dyn Error>> {
        use wgpu::util::DeviceExt;

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::all(),
            flags: wgpu::InstanceFlags::default(),
            memory_budget_thresholds: Default::default(),
            backend_options: Default::default(),
            display: None,
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .map_err(|e| format!("no wgpu adapter: {e}"))?;
        let info = adapter.get_info();
        println!(
            "adapter: {} ({:?}, {:?}); timestamp_query={}",
            info.name,
            info.backend,
            info.device_type,
            adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        );
        let timestamps = adapter.features().contains(wgpu::Features::TIMESTAMP_QUERY);
        let required_features = if timestamps {
            wgpu::Features::TIMESTAMP_QUERY
        } else {
            wgpu::Features::empty()
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("gpu-meshing stress"),
                required_features,
                required_limits: adapter.limits(),
                experimental_features: Default::default(),
                memory_hints: Default::default(),
                trace: Default::default(),
            })
            .await?;

        let spv = include_bytes!(env!("mesher_gpu.spv"));
        let shader = if info.backend == wgpu::Backend::Vulkan {
            let words: Vec<u32> = spv
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            wgpu::ShaderSource::SpirV(Cow::Owned(words))
        } else {
            let wgsl = spirv_to_wgsl(spv)?;
            let _ = std::fs::create_dir_all("target");
            let _ = std::fs::write("target/mesher_gpu.wgsl", &wgsl);
            println!("SPIR-V {} bytes -> WGSL {} bytes", spv.len(), wgsl.len());
            wgpu::ShaderSource::Wgsl(Cow::Owned(wgsl))
        };
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("batch section mesher"),
            source: shader,
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("stress bind group layout"),
            entries: &[
                storage_entry(0, true),
                storage_entry(1, true),
                storage_entry(2, false),
                storage_entry(3, false),
                storage_entry(4, false),
                storage_entry(5, true),
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("stress pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("batch mesher pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main_batch"),
            compilation_options: Default::default(),
            cache: None,
        });

        let section_size = std::mem::size_of::<SectionInput>() as u64;
        let section_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("sections"),
            size: section_size * batch_capacity as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let table_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("model table"),
            size: ModelTable::gpu_bytes_len() as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vertices"),
            size: (batch_capacity * MAX_VERTEX_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("indices"),
            size: (batch_capacity * MAX_INDICES * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let counter_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("counters"),
            size: (batch_capacity * 16) as u64,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("params"),
            contents: &[0u8; 64],
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let counter_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("counters staging"),
            size: (batch_capacity * 16) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vertex_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vertices staging"),
            size: (batch_capacity * MAX_VERTEX_WORDS * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("indices staging"),
            size: (batch_capacity * MAX_INDICES * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("stress bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: section_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: table_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: vertex_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: index_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: counter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });

        let timestamp_period_ns = queue.get_timestamp_period();
        Ok(Self {
            device,
            queue,
            pipeline,
            bind_group,
            section_buf,
            table_buf,
            vertex_buf,
            index_buf,
            counter_buf,
            params_buf,
            counter_staging,
            vertex_staging,
            index_staging,
            batch_capacity,
            timestamps,
            timestamp_period_ns,
        })
    }

    fn buffer_bytes(&self) -> usize {
        (self.batch_capacity * std::mem::size_of::<SectionInput>()
            + ModelTable::gpu_bytes_len()
            + self.batch_capacity * MAX_VERTEX_WORDS * 4
            + self.batch_capacity * MAX_INDICES * 4
            + self.batch_capacity * 16
            + 16
            + self.batch_capacity * 16
            + self.batch_capacity * MAX_VERTEX_WORDS * 4
            + self.batch_capacity * MAX_INDICES * 4) as usize
    }

    fn upload_table(&mut self, table: &ModelTable) {
        let table_bytes = table.gpu_bytes();
        self.queue.write_buffer(&self.table_buf, 0, &table_bytes);
    }

    /// Uploads inputs, params and zeroed counters, then submits one dispatch.
    /// Returns (upload enqueue ms, dispatch enqueue ms). Not synchronised.
    fn upload_and_dispatch(&mut self, inputs: &[SectionInput]) -> (f64, f64) {
        let upload = Instant::now();
        let bytes = input_bytes(inputs);
        self.queue.write_buffer(&self.section_buf, 0, bytes);
        let params = [
            inputs.len() as u32,
            MAX_VERTICES as u32,
            MAX_INDICES as u32,
            MAX_VERTEX_WORDS as u32,
            MAX_INDICES as u32,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
            0,
        ];
        self.queue.write_buffer(&self.params_buf, 0, unsafe {
            std::slice::from_raw_parts(params.as_ptr().cast::<u8>(), std::mem::size_of_val(&params))
        });
        let upload_ms = upload.elapsed().as_secs_f64() * 1000.0;

        let dispatch = Instant::now();
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stress dispatch"),
            });
        encoder.clear_buffer(&self.counter_buf, 0, Some((inputs.len() * 16) as u64));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stress mesh pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                ((inputs.len() * shared_mesh::BLOCK_COUNT) as u32).div_ceil(64),
                1,
                1,
            );
        }
        self.queue.submit(Some(encoder.finish()));
        (upload_ms, dispatch.elapsed().as_secs_f64() * 1000.0)
    }

    fn read_batch(&mut self, section_count: usize) -> Result<BatchReadback, Box<dyn Error>> {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stress readback"),
            });
        encoder.copy_buffer_to_buffer(
            &self.counter_buf,
            0,
            &self.counter_staging,
            0,
            (section_count * 16) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.vertex_buf,
            0,
            &self.vertex_staging,
            0,
            (section_count * MAX_VERTEX_WORDS * 4) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.index_buf,
            0,
            &self.index_staging,
            0,
            (section_count * MAX_INDICES * 4) as u64,
        );
        self.queue.submit(Some(encoder.finish()));
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());

        let counters_bytes = read_buffer(&self.device, &self.counter_staging, section_count * 16);
        let vertex_bytes = read_buffer(
            &self.device,
            &self.vertex_staging,
            section_count * MAX_VERTEX_WORDS * 4,
        );
        let index_bytes = read_buffer(
            &self.device,
            &self.index_staging,
            section_count * MAX_INDICES * 4,
        );

        let counters = counters_bytes
            .chunks_exact(16)
            .map(|c| {
                [
                    u32::from_le_bytes(c[0..4].try_into().unwrap()),
                    u32::from_le_bytes(c[4..8].try_into().unwrap()),
                    u32::from_le_bytes(c[8..12].try_into().unwrap()),
                    u32::from_le_bytes(c[12..16].try_into().unwrap()),
                ]
            })
            .collect();
        let vertex_words = vertex_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let index_words = index_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok(BatchReadback {
            counters,
            vertex_words,
            index_words,
        })
    }

    fn bench(
        &mut self,
        inputs: &[SectionInput],
        iterations: usize,
        warmup: usize,
    ) -> Result<BenchResult, Box<dyn Error>> {
        self.upload_and_dispatch(inputs);
        self.sync();
        for _ in 0..warmup {
            self.reset_and_dispatch(inputs);
            self.sync();
        }
        let mut wall = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            let start = Instant::now();
            self.reset_and_dispatch(inputs);
            self.sync();
            wall.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        let kernel = self.bench_timestamps(inputs, iterations)?;
        Ok(BenchResult { wall, kernel })
    }

    /// Pure compute-pass duration from timestamp queries. The counter clear is
    /// outside the timestamped pass, so this is the kernel itself.
    fn bench_timestamps(
        &mut self,
        inputs: &[SectionInput],
        iterations: usize,
    ) -> Result<Option<Vec<f64>>, Box<dyn Error>> {
        if !self.timestamps {
            return Ok(None);
        }
        let count = (iterations * 2) as u32;
        let query_set = self.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("kernel timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let timestamp_bytes = count as u64 * 8;
        let timestamp_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp resolve"),
            size: timestamp_bytes,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let timestamp_staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("timestamp staging"),
            size: timestamp_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("timestamp bench"),
            });
        for i in 0..iterations {
            encoder.clear_buffer(&self.counter_buf, 0, Some((inputs.len() * 16) as u64));
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("timestamped mesh pass"),
                timestamp_writes: Some(wgpu::ComputePassTimestampWrites {
                    query_set: &query_set,
                    beginning_of_pass_write_index: Some((i * 2) as u32),
                    end_of_pass_write_index: Some((i * 2 + 1) as u32),
                }),
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                ((inputs.len() * shared_mesh::BLOCK_COUNT) as u32).div_ceil(64),
                1,
                1,
            );
        }
        encoder.resolve_query_set(&query_set, 0..count, &timestamp_buf, 0);
        encoder.copy_buffer_to_buffer(&timestamp_buf, 0, &timestamp_staging, 0, timestamp_bytes);
        self.queue.submit(Some(encoder.finish()));
        self.sync();

        let bytes = read_buffer(&self.device, &timestamp_staging, timestamp_bytes as usize);
        let ticks: Vec<u64> = bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let period = self.timestamp_period_ns as f64;
        let mut out = Vec::with_capacity(iterations);
        for i in 0..iterations {
            let start = ticks[i * 2];
            let end = ticks[i * 2 + 1];
            out.push((end.wrapping_sub(start)) as f64 * period / 1e6);
        }
        if out.iter().all(|&v| v == 0.0) {
            return Ok(None);
        }
        Ok(Some(out))
    }

    fn reset_and_dispatch(&mut self, inputs: &[SectionInput]) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("stress bench dispatch"),
            });
        encoder.clear_buffer(&self.counter_buf, 0, Some((inputs.len() * 16) as u64));
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("stress bench pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                ((inputs.len() * shared_mesh::BLOCK_COUNT) as u32).div_ceil(64),
                1,
                1,
            );
        }
        self.queue.submit(Some(encoder.finish()));
    }

    fn sync(&mut self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn input_bytes(inputs: &[SectionInput]) -> &[u8] {
    unsafe {
        std::slice::from_raw_parts(inputs.as_ptr().cast::<u8>(), std::mem::size_of_val(inputs))
    }
}

fn read_buffer(device: &wgpu::Device, buffer: &wgpu::Buffer, len: usize) -> Vec<u8> {
    let slice = buffer.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .expect("map callback dropped")
        .expect("map failed");
    let data = slice.get_mapped_range().expect("get_mapped_range failed");
    let out = data[..len.min(data.len())].to_vec();
    drop(data);
    buffer.unmap();
    out
}

fn spirv_to_wgsl(spv: &[u8]) -> Result<String, Box<dyn Error>> {
    let module = naga::front::spv::parse_u8_slice(spv, &Default::default())
        .map_err(|e| format!("naga SPIR-V parse failed: {e:?}"))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| format!("naga validation failed: {e:?}"))?;
    naga::back::wgsl::write_string(
        &module,
        &info,
        naga::back::wgsl::WriterFlags::EXPLICIT_TYPES,
    )
    .map_err(|e| format!("naga WGSL output failed: {e:?}").into())
}

// Removed helper placeholder to keep the file self-contained.
