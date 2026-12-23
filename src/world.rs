use crate::math::Vec3;
use std::collections::HashSet;

pub const VOXEL_SCALE: f32 = 0.01; // 1 воксель = 1 см
pub const CHUNK_SIZE: usize = 16;  // Размер чанка: 16x16x16 см

#[derive(Clone)]
pub struct Chunk {
    pub lod0: [u8; 4096], // 16x16x16 (1 см)
    pub lod1: [u8; 512],  // 8x8x8    (2 см)
    pub lod2: [u8; 64],   // 4x4x4    (4 см)
    pub solid_count: u16, // Количество непустых вокселей в чанке
}

impl Chunk {
    // Упаковывает чанк (lod0 + lod1 + lod2 = 4672 байта) в 1168 чисел u32 для GPU
    pub fn pack_u32(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(1168);
        for bytes in self.lod0.chunks_exact(4) {
            out.push(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
        for bytes in self.lod1.chunks_exact(4) {
            out.push(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
        for bytes in self.lod2.chunks_exact(4) {
            out.push(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
        }
        out
    }

    pub fn from_lod0(lod0: [u8; 4096]) -> Self {
        let mut chunk = Self {
            lod0,
            lod1: [0; 512],
            lod2: [0; 64],
            solid_count: 0,
        };
        chunk.rebuild_lods();
        chunk
    }

    #[inline]
    pub fn idx0(x: usize, y: usize, z: usize) -> usize {
        x + (z << 4) + (y << 8)
    }

    #[inline]
    pub fn idx1(x: usize, y: usize, z: usize) -> usize {
        x + (z << 3) + (y << 6)
    }

    #[inline]
    pub fn idx2(x: usize, y: usize, z: usize) -> usize {
        x + (z << 2) + (y << 4)
    }

    pub fn rebuild_lods(&mut self) {
        let mut count = 0u16;
        for &v in &self.lod0 {
            if v > 0 {
                count += 1;
            }
        }
        self.solid_count = count;

        if count == 0 {
            self.lod1.fill(0);
            self.lod2.fill(0);
            return;
        }

        for y in 0..8 {
            for z in 0..8 {
                for x in 0..8 {
                    let mut mat = 0;
                    for dy in 0..2 {
                        for dz in 0..2 {
                            for dx in 0..2 {
                                let v = self.lod0[Self::idx0(x * 2 + dx, y * 2 + dy, z * 2 + dz)];
                                if v > 0 {
                                    mat = v;
                                }
                            }
                        }
                    }
                    self.lod1[Self::idx1(x, y, z)] = mat;
                }
            }
        }

        for y in 0..4 {
            for z in 0..4 {
                for x in 0..4 {
                    let mut mat = 0;
                    for dy in 0..2 {
                        for dz in 0..2 {
                            for dx in 0..2 {
                                let v = self.lod1[Self::idx1(x * 2 + dx, y * 2 + dy, z * 2 + dz)];
                                if v > 0 {
                                    mat = v;
                                }
                            }
                        }
                    }
                    self.lod2[Self::idx2(x, y, z)] = mat;
                }
            }
        }
    }
}

// ============================================================
// ИСТОЧНИКИ СВЕТА
// ============================================================

/// Тип источника света (определяет анимацию)
pub const LIGHT_STATIC: u32 = 0;     // Постоянный свет
pub const LIGHT_BLINKING: u32 = 1;   // Мигающий (синусоида)
pub const LIGHT_ROTATING: u32 = 2;   // Вращающийся прожектор

/// Источник света. Должен иметь тот же layout в Rust и в шейдере (std430).
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Light {
    pub position: [f32; 3],  // 12 байт
    pub light_type: u32,     // 4 байта
    pub color: [f32; 3],     // 12 байт
    pub intensity: f32,      // 4 байта
    pub range: f32,          // 4 байта
    pub phase: f32,          // 4 байта
    pub cone_angle: f32,     // 4 байта
    pub _pad: f32,           // 4 байта (для выравнивания до 48 байт)
}

impl Light {
    pub fn new(position: Vec3, color: Vec3, intensity: f32, range: f32, light_type: u32) -> Self {
        Self {
            position: [position.x, position.y, position.z],
            light_type,
            color: [color.x, color.y, color.z],
            intensity,
            range,
            phase: 0.0,
            cone_angle: 0.0,
            _pad: 0.0,
        }
    }
    pub fn with_phase(mut self, phase: f32) -> Self {
        self.phase = phase;
        self
    }
    pub fn with_cone(mut self, angle_rad: f32) -> Self {
        self.cone_angle = angle_rad;
        self
    }
}

pub struct VoxelWorld {
    pub size_x: usize,
    pub size_y: usize,
    pub size_z: usize,
    pub chunks_x: usize,
    pub chunks_y: usize,
    pub chunks_z: usize,
    pub grid: Vec<u32>,
    pub chunks: Vec<Chunk>,
    pub dirty_chunks: HashSet<usize>,
    pub lights: Vec<Light>,
}

impl VoxelWorld {
    pub fn new_empty(size_x: usize, size_y: usize, size_z: usize) -> Self {
        let chunks_x = (size_x + CHUNK_SIZE - 1) / CHUNK_SIZE;
        let chunks_y = (size_y + CHUNK_SIZE - 1) / CHUNK_SIZE;
        let chunks_z = (size_z + CHUNK_SIZE - 1) / CHUNK_SIZE;

        Self {
            size_x,
            size_y,
            size_z,
            chunks_x,
            chunks_y,
            chunks_z,
            grid: vec![0; chunks_x * chunks_y * chunks_z],
            chunks: Vec::new(),
            dirty_chunks: HashSet::new(),
            lights: Vec::new(),
        }
    }

    #[inline]
    pub fn chunk_grid_index(&self, cx: usize, cy: usize, cz: usize) -> usize {
        cx + cz * self.chunks_x + cy * self.chunks_x * self.chunks_z
    }

    // Публичный доступ к чанку для внешних систем (рендерер, физика)
    #[inline]
    pub fn get_chunk(&self, cx: usize, cy: usize, cz: usize) -> Option<&Chunk> {
        let slot = self.grid[self.chunk_grid_index(cx, cy, cz)];
        if slot == 0 {
            None
        } else {
            Some(&self.chunks[(slot - 1) as usize])
        }
    }

    pub fn insert_chunk(&mut self, cx: usize, cy: usize, cz: usize, chunk: Chunk) {
        if chunk.solid_count == 0 {
            return;
        }
        let g_idx = self.chunk_grid_index(cx, cy, cz);
        let id = self.chunks.len() as u32 + 1;
        self.chunks.push(chunk);
        self.grid[g_idx] = id;
    }

    pub fn carve_sphere(&mut self, center_meters: Vec3, radius_meters: f32) {
        let cx = (center_meters.x / VOXEL_SCALE).round() as i32;
        let cy = (center_meters.y / VOXEL_SCALE).round() as i32;
        let cz = (center_meters.z / VOXEL_SCALE).round() as i32;
        let r = (radius_meters / VOXEL_SCALE).ceil() as i32;
        let r_sq = r * r;

        let min_x = (cx - r).max(0) as usize;
        let max_x = (cx + r).min(self.size_x as i32 - 1) as usize;
        let min_y = (cy - r).max(0) as usize;
        let max_y = (cy + r).min(self.size_y as i32 - 1) as usize;
        let min_z = (cz - r).max(0) as usize;
        let max_z = (cz + r).min(self.size_z as i32 - 1) as usize;

        let min_cx = min_x / CHUNK_SIZE;
        let max_cx = max_x / CHUNK_SIZE;
        let min_cy = min_y / CHUNK_SIZE;
        let max_cy = max_y / CHUNK_SIZE;
        let min_cz = min_z / CHUNK_SIZE;
        let max_cz = max_z / CHUNK_SIZE;

        for ch_y in min_cy..=max_cy {
            for ch_z in min_cz..=max_cz {
                for ch_x in min_cx..=max_cx {
                    let g_idx = self.chunk_grid_index(ch_x, ch_y, ch_z);
                    let slot = self.grid[g_idx];
                    if slot == 0 {
                        continue;
                    }

                    let chunk = &mut self.chunks[(slot - 1) as usize];
                    let base_x = ch_x * CHUNK_SIZE;
                    let base_y = ch_y * CHUNK_SIZE;
                    let base_z = ch_z * CHUNK_SIZE;

                    let lx_start = min_x.saturating_sub(base_x);
                    let lx_end = (max_x - base_x).min(CHUNK_SIZE - 1);
                    let ly_start = min_y.saturating_sub(base_y);
                    let ly_end = (max_y - base_y).min(CHUNK_SIZE - 1);
                    let lz_start = min_z.saturating_sub(base_z);
                    let lz_end = (max_z - base_z).min(CHUNK_SIZE - 1);

                    let mut modified = false;
                    for ly in ly_start..=ly_end {
                        let dy = (base_y + ly) as i32 - cy;
                        for lz in lz_start..=lz_end {
                            let dz = (base_z + lz) as i32 - cz;
                            for lx in lx_start..=lx_end {
                                let dx = (base_x + lx) as i32 - cx;
                                if dx * dx + dy * dy + dz * dz <= r_sq {
                                    let idx = Chunk::idx0(lx, ly, lz);
                                    if chunk.lod0[idx] != 0 {
                                        chunk.lod0[idx] = 0;
                                        modified = true;
                                    }
                                }
                            }
                        }
                    }

                    if modified {
                        chunk.rebuild_lods();
                        if chunk.solid_count == 0 {
                            self.grid[g_idx] = 0;
                        }
                        self.dirty_chunks.insert(g_idx);
                    }
                }
            }
        }
    }
}
