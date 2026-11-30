//! Demo terrain selection and conversion to a simple render mesh.

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use shared_mesh::Vertex;

use crate::world::{LoadedWorld, SectionSource};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct RenderVertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
}

pub struct SectionMeshRef<'a> {
    pub source: &'a SectionSource,
    pub vertices: &'a [[u32; 4]],
    pub indices: &'a [u32],
}

pub struct TerrainMesh {
    pub vertices: Vec<RenderVertex>,
    pub indices: Vec<u32>,
    pub faces: usize,
    pub sections: usize,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub scale: f32,
}

/// Picks a contiguous-looking patch: for each chunk take its highest solid
/// section plus the section below, then choose the closest chunks to `center`.
pub fn select_sections(world: &LoadedWorld, count: usize, center: (i32, i32)) -> Vec<usize> {
    let mut by_chunk: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (i, s) in world.sections.iter().enumerate() {
        by_chunk.entry((s.chunk_x, s.chunk_z)).or_default().push(i);
    }

    let mut groups: Vec<((i32, i32), Vec<usize>)> = by_chunk
        .into_iter()
        .map(|(chunk, mut idx)| {
            idx.sort_by_key(|&i| std::cmp::Reverse(world.sections[i].section_y));
            let mut picked = Vec::new();
            let top = idx[0];
            picked.push(top);
            // Add the next section below the surface for some depth.
            if let Some(&below) = idx
                .iter()
                .find(|&&i| world.sections[i].section_y < world.sections[top].section_y)
            {
                picked.push(below);
            }
            (chunk, picked)
        })
        .collect();
    groups.sort_by_key(|((x, z), _)| {
        let dx = *x - center.0;
        let dz = *z - center.1;
        dx * dx + dz * dz
    });

    let mut out = Vec::with_capacity(count);
    for (_, picked) in &groups {
        for &i in picked {
            if out.len() < count {
                out.push(i);
            }
        }
        if out.len() >= count {
            break;
        }
    }
    if out.len() < count {
        // Fallback: nearest remaining sections.
        let mut rest: Vec<usize> = (0..world.sections.len()).collect();
        rest.sort_by_key(|&i| {
            let s = &world.sections[i];
            let dx = s.chunk_x - center.0;
            let dz = s.chunk_z - center.1;
            dx * dx + dz * dz
        });
        for i in rest {
            if out.len() >= count {
                break;
            }
            if !out.contains(&i) {
                out.push(i);
            }
        }
    }
    out
}

const LAYER_COLORS: [[f32; 3]; 8] = [
    [0.55, 0.55, 0.60], // stone
    [0.45, 0.30, 0.18], // dirt
    [0.30, 0.50, 0.22], // grass side
    [0.36, 0.68, 0.26], // grass top
    [0.42, 0.28, 0.14], // wood
    [0.18, 0.45, 0.18], // leaves
    [0.78, 0.70, 0.48], // sand
    [0.26, 0.46, 0.72], // other
];

fn normal_color(code: u32) -> ([f32; 3], f32) {
    let (n, shade) = match code {
        1 => ([-1.0, 0.0, 0.0], 0.72),
        2 => ([1.0, 0.0, 0.0], 0.88),
        3 => ([0.0, 1.0, 0.0], 1.0),
        4 => ([0.0, -1.0, 0.0], 0.55),
        5 => ([0.0, 0.0, 1.0], 0.80),
        6 => ([0.0, 0.0, -1.0], 0.66),
        _ => ([0.0, 1.0, 0.0], 0.9),
    };
    (n, shade)
}

pub fn build_terrain(sections: &[SectionMeshRef<'_>]) -> TerrainMesh {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut faces = 0usize;
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];

    for section in sections {
        let s = section.source;
        let base = vertices.len() as u32;
        for words in section.vertices {
            let v = Vertex::from_words(*words);
            let flags = v.normal_flags & 0b111;
            let sx = v.position[0] as i32 + if flags & 1 != 0 { 256 } else { 0 };
            let sy = v.position[1] as i32 + if flags & 2 != 0 { 256 } else { 0 };
            let sz = v.position[2] as i32 + if flags & 4 != 0 { 256 } else { 0 };

            let raw = [
                s.chunk_x as f32 * 16.0 + sx as f32 / 16.0,
                s.section_y as f32 * 16.0 + sy as f32 / 16.0,
                s.chunk_z as f32 * 16.0 + sz as f32 / 16.0,
            ];
            min = [min[0].min(raw[0]), min[1].min(raw[1]), min[2].min(raw[2])];
            max = [max[0].max(raw[0]), max[1].max(raw[1]), max[2].max(raw[2])];

            let layer = (v.sprite_layer as usize) % LAYER_COLORS.len();
            let mut color = LAYER_COLORS[layer];
            let tint = [
                v.color[0] as f32 / 255.0,
                v.color[1] as f32 / 255.0,
                v.color[2] as f32 / 255.0,
            ];
            if tint[0] < 0.999 || tint[1] < 0.999 || tint[2] < 0.999 {
                for i in 0..3 {
                    color[i] *= tint[i];
                }
            }

            let sky = (v.light >> 4) as f32 / 15.0;
            let block = (v.light & 15) as f32 / 15.0;
            let light = 0.35 + 0.65 * sky.max(block);
            let ao = 0.45 + 0.55 * (v.ao.min(3) as f32 / 3.0);
            let (_, normal_shade) = normal_color((v.normal_flags >> 3) as u32);
            let brightness = light * ao * normal_shade;
            for c in &mut color {
                *c = (*c * brightness).clamp(0.02, 1.0);
            }

            vertices.push(RenderVertex {
                position: raw,
                color,
            });
        }
        for &i in section.indices {
            indices.push(base + i);
        }
        faces += section.vertices.len() / 4;
    }

    let mut center = [0.0f32; 3];
    let mut extent = 1.0f32;
    if vertices.is_empty() {
        min = [0.0; 3];
        max = [0.0; 3];
    } else {
        for i in 0..3 {
            center[i] = (min[i] + max[i]) * 0.5;
            extent = extent.max(max[i] - min[i]);
        }
    }
    let scale = 4.0 / extent;
    for v in &mut vertices {
        for i in 0..3 {
            v.position[i] = (v.position[i] - center[i]) * scale;
        }
    }

    TerrainMesh {
        vertices,
        indices,
        faces,
        sections: sections.len(),
        min,
        max,
        scale,
    }
}
