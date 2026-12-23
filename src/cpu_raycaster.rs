use crate::math::{Ray, Vec3};
use crate::world::{CHUNK_SIZE, Chunk, VOXEL_SCALE, VoxelWorld};

/// Фильтр для трассировки лучей
#[derive(Copy, Clone)]
pub struct TraceFilter {
    pub ignore_water: bool,
    pub ignore_glass: bool,
}

impl TraceFilter {
    pub const ALL: Self = Self {
        ignore_water: false,
        ignore_glass: false,
    };
}

/// CPU-рейкастер. Используется ИСКЛЮЧИТЕЛЬНО для нахождения точки попадания 
/// при клике мышкой (ЛКМ), чтобы передать точные координаты в carve_sphere.
pub struct RayCaster;

impl RayCaster {
    pub fn new() -> Self {
        Self
    }

    /// Трассирует луч по миру. Всегда использует LOD 0 для максимальной точности взаимодействия.
    pub fn trace_ray(
        &self,
        world: &VoxelWorld,
        ray_meters: Ray,
        filter: TraceFilter,
    ) -> Option<(u8, Vec3, f32)> {
        let chunk_world_size = CHUNK_SIZE as f32 * VOXEL_SCALE;
        let ray = Ray {
            origin: ray_meters.origin * (1.0 / chunk_world_size),
            direction: ray_meters.direction,
        };
        
        let world_max = Vec3::new(
            world.chunks_x as f32,
            world.chunks_y as f32,
            world.chunks_z as f32,
        );
        let inv_dir = Vec3::new(
            1.0 / ray.direction.x,
            1.0 / ray.direction.y,
            1.0 / ray.direction.z,
        );
        
        let t1 = Vec3::new(
            -ray.origin.x * inv_dir.x,
            -ray.origin.y * inv_dir.y,
            -ray.origin.z * inv_dir.z,
        );
        let t2 = Vec3::new(
            (world_max.x - ray.origin.x) * inv_dir.x,
            (world_max.y - ray.origin.y) * inv_dir.y,
            (world_max.z - ray.origin.z) * inv_dir.z,
        );
        
        let tmin = t1.min(t2);
        let tmax = t1.max(t2);
        let t_enter = tmin.x.max(tmin.y).max(tmin.z).max(0.0);
        let t_exit = tmax.x.min(tmax.y).min(tmax.z);
        
        if t_enter >= t_exit {
            return None;
        }
        
        let start_pos = ray.at(t_enter + 0.0001);
        let mut map_x = start_pos.x.floor() as i32;
        let mut map_y = start_pos.y.floor() as i32;
        let mut map_z = start_pos.z.floor() as i32;
        
        let step_x = if ray.direction.x >= 0.0 { 1 } else { -1 };
        let step_y = if ray.direction.y >= 0.0 { 1 } else { -1 };
        let step_z = if ray.direction.z >= 0.0 { 1 } else { -1 };
        
        let delta_dist_x = inv_dir.x.abs();
        let delta_dist_y = inv_dir.y.abs();
        let delta_dist_z = inv_dir.z.abs();
        
        let mut side_dist_x = if ray.direction.x >= 0.0 {
            (map_x as f32 + 1.0 - start_pos.x) * delta_dist_x
        } else {
            (start_pos.x - map_x as f32) * delta_dist_x
        };
        let mut side_dist_y = if ray.direction.y >= 0.0 {
            (map_y as f32 + 1.0 - start_pos.y) * delta_dist_y
        } else {
            (start_pos.y - map_y as f32) * delta_dist_y
        };
        let mut side_dist_z = if ray.direction.z >= 0.0 {
            (map_z as f32 + 1.0 - start_pos.z) * delta_dist_z
        } else {
            (start_pos.z - map_z as f32) * delta_dist_z
        };
        
        let mut normal = if tmin.x > tmin.y && tmin.x > tmin.z {
            Vec3::new(-step_x as f32, 0.0, 0.0)
        } else if tmin.y > tmin.z {
            Vec3::new(0.0, -step_y as f32, 0.0)
        } else {
            Vec3::new(0.0, 0.0, -step_z as f32)
        };
        
        let mut current_t = t_enter;
        let max_steps = world.chunks_x + world.chunks_y + world.chunks_z;
        
        for _ in 0..max_steps {
            if map_x < 0 || map_y < 0 || map_z < 0 
                || map_x >= world.chunks_x as i32 
                || map_y >= world.chunks_y as i32 
                || map_z >= world.chunks_z as i32 
            {
                break;
            }
            
            if let Some(chunk) = world.get_chunk(map_x as usize, map_y as usize, map_z as usize) {
                let chunk_origin = Vec3::new(map_x as f32, map_y as f32, map_z as f32);
                let local_entry = ray.at(current_t + 0.0001) - chunk_origin;
                
                // ВСЕГДА используем LOD 0 для максимальной точности при взаимодействии
                if let Some((mat, hit_normal, local_t)) = self.trace_chunk(chunk, local_entry, ray.direction, normal, filter) {
                    let total_dist_meters = (current_t + local_t) * chunk_world_size;
                    return Some((mat, hit_normal, total_dist_meters));
                }
            }
            
            if side_dist_x < side_dist_y && side_dist_x < side_dist_z {
                current_t = t_enter + side_dist_x;
                side_dist_x += delta_dist_x;
                map_x += step_x;
                normal = Vec3::new(-step_x as f32, 0.0, 0.0);
            } else if side_dist_y < side_dist_z {
                current_t = t_enter + side_dist_y;
                side_dist_y += delta_dist_y;
                map_y += step_y;
                normal = Vec3::new(0.0, -step_y as f32, 0.0);
            } else {
                current_t = t_enter + side_dist_z;
                side_dist_z += delta_dist_z;
                map_z += step_z;
                normal = Vec3::new(0.0, 0.0, -step_z as f32);
            }
        }
        None
    }

    fn trace_chunk(
        &self,
        chunk: &Chunk,
        local_entry: Vec3,
        dir: Vec3,
        entry_normal: Vec3,
        filter: TraceFilter,
    ) -> Option<(u8, Vec3, f32)> {
        // Жестко задаем 16, так как для взаимодействия с миром нужен только максимальный LOD
        let dim = 16; 
        let dim_f = dim as f32;
        let pos = local_entry * dim_f;
        
        let mut mx = (pos.x.floor() as i32).clamp(0, dim - 1);
        let mut my = (pos.y.floor() as i32).clamp(0, dim - 1);
        let mut mz = (pos.z.floor() as i32).clamp(0, dim - 1);
        
        let step_x = if dir.x >= 0.0 { 1 } else { -1 };
        let step_y = if dir.y >= 0.0 { 1 } else { -1 };
        let step_z = if dir.z >= 0.0 { 1 } else { -1 };
        
        let inv_x = 1.0 / dir.x;
        let inv_y = 1.0 / dir.y;
        let inv_z = 1.0 / dir.z;
        
        let delta_x = inv_x.abs();
        let delta_y = inv_y.abs();
        let delta_z = inv_z.abs();
        
        let mut side_x = if dir.x >= 0.0 {
            (mx as f32 + 1.0 - pos.x) * delta_x
        } else {
            (pos.x - mx as f32) * delta_x
        };
        let mut side_y = if dir.y >= 0.0 {
            (my as f32 + 1.0 - pos.y) * delta_y
        } else {
            (pos.y - my as f32) * delta_y
        };
        let mut side_z = if dir.z >= 0.0 {
            (mz as f32 + 1.0 - pos.z) * delta_z
        } else {
            (pos.z - mz as f32) * delta_z
        };
        
        let mut normal = entry_normal;
        
        for _ in 0..(dim * 3) {
            if mx < 0 || my < 0 || mz < 0 || mx >= dim || my >= dim || mz >= dim {
                break;
            }
            
            let mat = chunk.lod0[Chunk::idx0(mx as usize, my as usize, mz as usize)];
            
            let hit = mat > 0
                && (!filter.ignore_water || mat != 5) // 5 = WATER_MAT
                && (!filter.ignore_glass || mat != 8); // 8 = GLASS_MAT
                
            if hit {
                let local_dist = if normal == entry_normal {
                    0.0
                } else if normal.x != 0.0 {
                    (side_x - delta_x) / dim_f
                } else if normal.y != 0.0 {
                    (side_y - delta_y) / dim_f
                } else {
                    (side_z - delta_z) / dim_f
                };
                return Some((mat, normal, local_dist.max(0.0)));
            }
            
            if side_x < side_y && side_x < side_z {
                side_x += delta_x;
                mx += step_x;
                normal = Vec3::new(-step_x as f32, 0.0, 0.0);
            } else if side_y < side_z {
                side_y += delta_y;
                my += step_y;
                normal = Vec3::new(0.0, -step_y as f32, 0.0);
            } else {
                side_z += delta_z;
                mz += step_z;
                normal = Vec3::new(0.0, 0.0, -step_z as f32);
            }
        }
        None
    }
}