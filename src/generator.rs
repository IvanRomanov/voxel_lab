use crate::logger::log;
use crate::world::{
                    CHUNK_SIZE, 
                    Chunk,
                    VoxelWorld,
                    Light, 
                    VOXEL_SCALE,
                    LIGHT_ROTATING,
                    LIGHT_BLINKING,
                    LIGHT_STATIC};
use crate::math::{Vec3};
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

// ============================================================
// МАТЕРИАЛЫ
// ============================================================

const EMPTY: u8 = 0;
const GRASS: u8 = 1;
const STONE: u8 = 2;
//const WOOD: u8 = 3;
const LIGHT: u8 = 4;
const WATER: u8 = 5;
const SAND: u8 = 6;
const DARK_STONE: u8 = 7;
const GLASS: u8 = 8;
const RED_ROOF: u8 = 9;
const WHITE: u8 = 10;
const METAL: u8 = 11;
const PATH: u8 = 12;
const LEAVES: u8 = 13;
const CORAL: u8 = 14;
const FOAM: u8 = 15;
const PEBBLE: u8 = 16;
//const BRICK: u8 = 17;
const DARK_WOOD: u8 = 18;
const MOSS: u8 = 19;
const SANDSTONE: u8 = 20;

// ============================================================
// БЫСТРЫЙ БУФЕР ГЕНЕРАЦИИ
// ============================================================

struct WorldBuilder {
    size_x: usize,
    size_y: usize,
    size_z: usize,
    chunks: HashMap<(usize, usize, usize), Box<[u8; 4096]>>,
}

impl WorldBuilder {
    fn new(size_x: usize, size_y: usize, size_z: usize) -> Self {
        Self {
            size_x,
            size_y,
            size_z,
            chunks: HashMap::new(),
        }
    }

    #[inline]
    fn set(&mut self, x: usize, y: usize, z: usize, mat: u8) {
        if x >= self.size_x || y >= self.size_y || z >= self.size_z {
            return;
        }

        let cx = x / CHUNK_SIZE;
        let cy = y / CHUNK_SIZE;
        let cz = z / CHUNK_SIZE;
        let idx = Chunk::idx0(x % CHUNK_SIZE, y % CHUNK_SIZE, z % CHUNK_SIZE);

        if mat == EMPTY {
            if let Some(chunk) = self.chunks.get_mut(&(cx, cy, cz)) {
                chunk[idx] = EMPTY;
            }
        } else {
            let chunk = self
                .chunks
                .entry((cx, cy, cz))
                .or_insert_with(|| Box::new([0u8; 4096]));
            chunk[idx] = mat;
        }
    }

    fn build(self) -> VoxelWorld {
        let mut world = VoxelWorld::new_empty(self.size_x, self.size_y, self.size_z);

        let built_chunks: Vec<(usize, usize, usize, Chunk)> = self
            .chunks
            .into_par_iter()
            .filter_map(|((cx, cy, cz), lod0_box)| {
                let chunk = Chunk::from_lod0(*lod0_box);
                if chunk.solid_count > 0 {
                    Some((cx, cy, cz, chunk))
                } else {
                    None
                }
            })
            .collect();

        for (cx, cy, cz, chunk) in built_chunks {
            world.insert_chunk(cx, cy, cz, chunk);
        }

        world
    }
}

// ============================================================
// ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
// ============================================================

#[inline]
fn put(b: &mut WorldBuilder, x: usize, y: usize, z: usize, mat: u8) {
    b.set(x, y, z, mat);
}

fn box_fill(
    b: &mut WorldBuilder,
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    z0: usize,
    z1: usize,
    mat: u8,
) {
    for y in y0.min(b.size_y)..y1.min(b.size_y) {
        for z in z0.min(b.size_z)..z1.min(b.size_z) {
            for x in x0.min(b.size_x)..x1.min(b.size_x) {
                put(b, x, y, z, mat);
            }
        }
    }
}

fn sphere(b: &mut WorldBuilder, cx: usize, cy: usize, cz: usize, radius: usize, mat: u8) {
    if b.size_x == 0 || b.size_y == 0 || b.size_z == 0 {
        return;
    }

    let r2 = radius * radius;
    let min_x = cx.saturating_sub(radius);
    let max_x = cx.saturating_add(radius).min(b.size_x - 1);
    let min_y = cy.saturating_sub(radius);
    let max_y = cy.saturating_add(radius).min(b.size_y - 1);
    let min_z = cz.saturating_sub(radius);
    let max_z = cz.saturating_add(radius).min(b.size_z - 1);

    for y in min_y..=max_y {
        for z in min_z..=max_z {
            for x in min_x..=max_x {
                let dx = x.abs_diff(cx);
                let dy = y.abs_diff(cy);
                let dz = z.abs_diff(cz);

                if dx * dx + dy * dy + dz * dz <= r2 {
                    put(b, x, y, z, mat);
                }
            }
        }
    }
}

fn disc(b: &mut WorldBuilder, cx: usize, y: usize, cz: usize, radius: usize, mat: u8) {
    if b.size_x == 0 || b.size_z == 0 || y >= b.size_y {
        return;
    }

    for z in cz.saturating_sub(radius)..=cz.saturating_add(radius).min(b.size_z - 1) {
        for x in cx.saturating_sub(radius)..=cx.saturating_add(radius).min(b.size_x - 1) {
            let dx = x.abs_diff(cx);
            let dz = z.abs_diff(cz);
            if dx * dx + dz * dz <= radius * radius {
                put(b, x, y, z, mat);
            }
        }
    }
}

fn ring(b: &mut WorldBuilder, cx: usize, y: usize, cz: usize, outer: usize, inner: usize, mat: u8) {
    if b.size_x == 0 || b.size_z == 0 || y >= b.size_y {
        return;
    }

    for z in cz.saturating_sub(outer)..=cz.saturating_add(outer).min(b.size_z - 1) {
        for x in cx.saturating_sub(outer)..=cx.saturating_add(outer).min(b.size_x - 1) {
            let dx = x.abs_diff(cx);
            let dz = z.abs_diff(cz);
            let d2 = dx * dx + dz * dz;

            if d2 <= outer * outer && d2 >= inner * inner {
                put(b, x, y, z, mat);
            }
        }
    }
}

#[inline]
fn noise(x: usize, z: usize) -> usize {
    let h = x.wrapping_mul(73856093)
        ^ z.wrapping_mul(19349663)
        ^ x.wrapping_mul(z).wrapping_mul(83492791);
    h % 100
}

// ============================================================
// ГЕОМЕТРИЯ ОСТРОВА
// ============================================================

#[inline]
fn island_distance(x: usize, z: usize, cx: usize, cz: usize, rx: usize, rz: usize) -> f32 {
    let dx = x.abs_diff(cx) as f32 / rx.max(1) as f32;
    let dz = z.abs_diff(cz) as f32 / rz.max(1) as f32;
    (dx * dx + dz * dz).sqrt()
}

#[inline]
fn is_land(x: usize, z: usize, cx: usize, cz: usize, rx: usize, rz: usize) -> bool {
    let distance = island_distance(x, z, cx, cz, rx, rz);
    let shoreline_noise = noise(x, z) as f32 / 100.0 * 0.06;
    distance <= 1.0 + shoreline_noise
}

// Плато + крутые скалистые склоны, как на картинке.
#[inline]
fn terrain_height(
    x: usize,
    z: usize,
    cx: usize,
    cz: usize,
    rx: usize,
    rz: usize,
    sea_level: usize,
) -> usize {
    let d = island_distance(x, z, cx, cz, rx, rz);

    if d >= 1.0 {
        return sea_level.saturating_add(2);
    }

    // Высота плато относительно уровня моря.
    let plateau = 24.0f32;

    // До 0.60 — почти ровное плато, дальше резкий обрыв к воде.
    let edge = if d < 0.60 {
        1.0
    } else {
        let t = (1.0 - (d - 0.60) / 0.40).clamp(0.0, 1.0);
        t * t
    };

    let elevation = (plateau * edge) as usize;
    let variation = noise(x / 3 + 7, z / 3 + 11) % 4;

    sea_level + 3 + elevation + variation
}

// ============================================================
// 1. ОСТРОВ И МОРСКОЕ ДНО
// ============================================================

fn generate_terrain_parallel(
    b: &mut WorldBuilder,
    cx: usize,
    cz: usize,
    rx: usize,
    rz: usize,
    sea_level: usize,
) {
    let chunks_x = (b.size_x + CHUNK_SIZE - 1) / CHUNK_SIZE;
    let chunks_z = (b.size_z + CHUNK_SIZE - 1) / CHUNK_SIZE;

    let max_terrain_y = (sea_level + 35).min(b.size_y);
    let chunks_y = (max_terrain_y + CHUNK_SIZE - 1) / CHUNK_SIZE;

    let mut coords = Vec::with_capacity(chunks_x * chunks_y * chunks_z);
    for cy in 0..chunks_y {
        for cz_idx in 0..chunks_z {
            for cx_idx in 0..chunks_x {
                coords.push((cx_idx, cy, cz_idx));
            }
        }
    }

    let size_x = b.size_x;
    let size_y = b.size_y;
    let size_z = b.size_z;

    let terrain_chunks: Vec<((usize, usize, usize), Box<[u8; 4096]>)> = coords
        .into_par_iter()
        .filter_map(|(ch_x, ch_y, ch_z)| {
            let mut lod0 = Box::new([0u8; 4096]);
            let mut has_data = false;

            let base_x = ch_x * CHUNK_SIZE;
            let base_y = ch_y * CHUNK_SIZE;
            let base_z = ch_z * CHUNK_SIZE;

            for lz in 0..CHUNK_SIZE {
                let z = base_z + lz;
                if z >= size_z {
                    break;
                }

                for lx in 0..CHUNK_SIZE {
                    let x = base_x + lx;
                    if x >= size_x {
                        break;
                    }

                    let land = is_land(x, z, cx, cz, rx, rz);

                    if land {
                        let height =
                            terrain_height(x, z, cx, cz, rx, rz, sea_level).min(size_y - 1);

                        if base_y > height {
                            continue;
                        }

                        let distance = island_distance(x, z, cx, cz, rx, rz);
                        let coastal = distance > 0.72;

                        let end_ly = (height - base_y).min(CHUNK_SIZE - 1);

                        for ly in 0..=end_ly {
                            let y = base_y + ly;
                            let depth = height - y;

                            let material = if depth == 0 {
                                if coastal {
                                    SAND
                                } else if noise(x, z) % 18 == 0 {
                                    MOSS
                                } else {
                                    GRASS
                                }
                            } else if depth <= 2 {
                                if coastal {
                                    SANDSTONE
                                } else {
                                    STONE
                                }
                            } else if depth % 9 == 0 {
                                DARK_STONE
                            } else {
                                // Красновато-коричневые скалы острова.
                                SANDSTONE
                            };

                            lod0[Chunk::idx0(lx, ly, lz)] = material;
                            has_data = true;
                        }
                    } else {
                        let max_water = sea_level.min(size_y - 1);

                        if base_y > max_water {
                            continue;
                        }

                        let bottom = 3.min(size_y);
                        let end_ly = (max_water - base_y).min(CHUNK_SIZE - 1);

                        let bottom_mat = if noise(x, z) % 4 == 0 {
                            DARK_STONE
                        } else {
                            SANDSTONE
                        };

                        for ly in 0..=end_ly {
                            let y = base_y + ly;
                            let mat = if y < bottom { bottom_mat } else { WATER };
                            lod0[Chunk::idx0(lx, ly, lz)] = mat;
                            has_data = true;
                        }
                    }
                }
            }

            if has_data {
                Some(((ch_x, ch_y, ch_z), lod0))
            } else {
                None
            }
        })
        .collect();

    for (coord, lod0) in terrain_chunks {
        b.chunks.insert(coord, lod0);
    }
}

// ============================================================
// 2. ПЕНА НА БЕРЕГУ
// ============================================================

fn generate_shore_foam(
    b: &mut WorldBuilder,
    cx: usize,
    cz: usize,
    rx: usize,
    rz: usize,
    sea_level: usize,
) {
    if sea_level >= b.size_y {
        return;
    }

    let min_x = cx.saturating_sub(rx + 40).max(1);
    let max_x = (cx + rx + 40).min(b.size_x.saturating_sub(1));
    let min_z = cz.saturating_sub(rz + 40).max(1);
    let max_z = (cz + rz + 40).min(b.size_z.saturating_sub(1));

    for x in min_x..max_x {
        for z in min_z..max_z {
            if is_land(x, z, cx, cz, rx, rz) {
                continue;
            }

            let adjacent_land = is_land(x - 1, z, cx, cz, rx, rz)
                || is_land(x + 1, z, cx, cz, rx, rz)
                || is_land(x, z - 1, cx, cz, rx, rz)
                || is_land(x, z + 1, cx, cz, rx, rz);

            if adjacent_land && noise(x, z) % 3 != 0 {
                put(b, x, sea_level, z, FOAM);
            }
        }
    }
}

// ============================================================
// 3. СКАЛЫ И ВАЛУНЫ
// ============================================================

fn generate_cliffs(
    b: &mut WorldBuilder,
    cx: usize,
    cz: usize,
    rx: usize,
    rz: usize,
    sea_level: usize,
) {
    for i in 0..28 {
        let angle = i as f32 * std::f32::consts::TAU / 28.0;
        let offset = 0.82 + (noise(i, i * 3) as f32 / 100.0) * 0.15;

        let x = (cx as f32 + angle.cos() * rx as f32 * offset) as usize;
        let z = (cz as f32 + angle.sin() * rz as f32 * offset) as usize;

        if x >= b.size_x || z >= b.size_z || !is_land(x, z, cx, cz, rx, rz) {
            continue;
        }

        let base = terrain_height(x, z, cx, cz, rx, rz, sea_level).min(b.size_y - 1);
        let radius = 2 + i % 4;

        sphere(b, x, base.saturating_sub(1), z, radius, DARK_STONE);

        if i % 3 == 0 {
            put(b, x, base.saturating_add(1), z, MOSS);
        }
    }

    for i in 0..36 {
        let x = (i * 37 + 11) % b.size_x;
        let z = (i * 53 + 19) % b.size_z;

        let distance = island_distance(x, z, cx, cz, rx, rz);
        if !(0.86..=1.10).contains(&distance) {
            continue;
        }

        let y = if is_land(x, z, cx, cz, rx, rz) {
            terrain_height(x, z, cx, cz, rx, rz, sea_level).min(b.size_y - 1)
        } else {
            sea_level.saturating_sub(1)
        };

        sphere(
            b,
            x,
            y,
            z,
            1 + i % 3,
            if i % 2 == 0 { STONE } else { PEBBLE },
        );
    }
}

// ============================================================
// 4. ГАЛЕРЕИ МАЯКА (МАСШТАБИРОВАННЫЕ)
// ============================================================

fn add_gallery(b: &mut WorldBuilder, cx: usize, cz: usize, y: usize, outer: usize) {
    if outer < 10 || y >= b.size_y {
        return;
    }

    // Пол галереи (широкий)
    disc(b, cx, y, cz, outer, WHITE);
    ring(b, cx, y, cz, outer, outer.saturating_sub(2), STONE);

    // Красно-белое ограждение по периметру
    for x in cx.saturating_sub(outer)..=cx.saturating_add(outer).min(b.size_x - 1) {
        for z in cz.saturating_sub(outer)..=cz.saturating_add(outer).min(b.size_z - 1) {
            let dx = x.abs_diff(cx);
            let dz = z.abs_diff(cz);
            let d2 = dx * dx + dz * dz;

            if d2 <= outer * outer && d2 >= (outer - 2) * (outer - 2) {
                // Столбики ограждения
                if (x + z) % 3 == 0 {
                    put(b, x, y + 1, z, RED_ROOF);
                    put(b, x, y + 2, z, RED_ROOF);
                    put(b, x, y + 3, z, METAL); // Верхушка столбика
                } else {
                    // Перила
                    put(b, x, y + 1, z, METAL);
                    put(b, x, y + 2, z, METAL);
                }
            }
        }
    }

    // Массивные опорные кронштейны под галереей
    for k in 0..12 {
        let angle = k as f32 * std::f32::consts::TAU / 12.0;
        let px = (cx as f32 + angle.cos() * (outer.saturating_sub(8)) as f32) as usize;
        let pz = (cz as f32 + angle.sin() * (outer.saturating_sub(8)) as f32) as usize;

        for yy in y.saturating_sub(6)..y {
            put(b, px, yy, pz, STONE);
        }
    }
}

// ============================================================
// 5. МАЯК (МОНУМЕНТАЛЬНЫЙ)
// ============================================================

fn generate_lighthouse(
    b: &mut WorldBuilder,
    cx: usize,
    cz: usize,
    base: usize,
) -> Option<usize> {
    // Целевая высота: 900 вокселей = 9 метров (вместо 260)
    let target_height = 900usize;
    let max_h = b.size_y.saturating_sub(base.saturating_add(50));

    if max_h < 100 {
        return None;
    }

    let height = target_height.min(max_h);
    let top = base + height;
    let lantern_base = top.saturating_sub(35); // Фонарная комната занимает 35 вокселей в высоту

    if lantern_base <= base + 40 {
        return None;
    }

    // Радиусы: основание 1.4м (140 вокселей), верх башни 0.7м (70 вокселей)
    let r_base = 140usize;
    let r_top = 70usize;

    // Широкое каменное основание
    disc(b, cx, base, cz, 220, DARK_STONE);
    disc(b, cx, base + 1, cz, 200, WHITE);
    disc(b, cx, base + 2, cz, 180, WHITE);
    ring(b, cx, base + 2, cz, 180, 160, STONE);

    // Большая красно-белая площадка перед входом
    let pz0 = (cz + 30).min(b.size_z - 1);
    let pz1 = (cz + 60).min(b.size_z - 1);
    let px0 = cx.saturating_sub(20);
    let px1 = (cx + 20).min(b.size_x - 1);

    for z in pz0..=pz1 {
        for x in px0..=px1 {
            put(
                b,
                x,
                base + 2,
                z,
                if (x + z) % 4 == 0 { WHITE } else { RED_ROOF },
            );
        }
    }

    // Спиральные красно-белые полосы башни
    for y in base + 4..lantern_base {
        let progress = y - (base + 4);
        let t = progress as f32 / (lantern_base - (base + 4)).max(1) as f32;

        let r = (r_base as f32 * (1.0 - t) + r_top as f32 * t).round() as usize;
        let inner = r.saturating_sub(15).max(1); // Толщина стены ~15 вокселей (15 см)

        for x in cx.saturating_sub(r)..=cx.saturating_add(r).min(b.size_x - 1) {
            for z in cz.saturating_sub(r)..=cz.saturating_add(r).min(b.size_z - 1) {
                let dx = x.abs_diff(cx);
                let dz = z.abs_diff(cz);
                let d2 = dx * dx + dz * dz;

                if d2 <= r * r && d2 >= inner * inner {
                    let angle = (z as f32 - cz as f32).atan2(x as f32 - cx as f32);
                    // Делаем полосы шире и заметнее
                    let stripe = ((angle / std::f32::consts::TAU * 12.0 + y as f32 * 0.08).floor() as i32).rem_euclid(2);

                    let material = if stripe == 0 { WHITE } else { RED_ROOF };
                    put(b, x, y, z, material);
                }
            }
        }

        // Декоративные каменные кольца каждые ~1.5 метра
        if progress % 150 == 0 {
            ring(b, cx, y, cz, r + 2, r, STONE);
        }
    }

    // Входная дверь (теперь большая и высокая)
    let door_z = (cz + r_base).min(b.size_z - 1);

    // Проем двери
    box_fill(
        b,
        cx.saturating_sub(12),
        (cx + 13).min(b.size_x),
        base + 4,
        base + 40,
        door_z.saturating_sub(4),
        (door_z + 5).min(b.size_z),
        EMPTY,
    );

    // Обрамление двери
    box_fill(
        b,
        cx.saturating_sub(14),
        cx.saturating_sub(12),
        base + 4,
        base + 42,
        door_z.saturating_sub(3),
        (door_z + 4).min(b.size_z),
        WHITE,
    );
    box_fill(
        b,
        (cx + 12).min(b.size_x),
        (cx + 14).min(b.size_x),
        base + 4,
        base + 42,
        door_z.saturating_sub(3),
        (door_z + 4).min(b.size_z),
        WHITE,
    );

    // Само полотно двери
    box_fill(
        b,
        cx.saturating_sub(10),
        (cx + 11).min(b.size_x),
        base + 4,
        base + 35,
        door_z,
        (door_z + 1).min(b.size_z),
        DARK_WOOD,
    );

    // Дверная ручка
    put(b, cx + 8, base + 20, door_z + 1, METAL);
    // === КОЗЫРЁК НАД ДВЕРЬЮ МАЯКА ===
    // Высота двери = 36 вокселей (base+4..base+40), козырёк = 18 вокселей
    let canopy_height = 3usize;
    let canopy_overhang = 10usize; // выступает вперёд (в +z, к дорожке)
    let canopy_x0 = cx.saturating_sub(14);
    let canopy_x1 = (cx + 15).min(b.size_x);
    let canopy_z0 = door_z + 1;
    let canopy_z1 = door_z + 1 + canopy_overhang;
    let canopy_y0 = base + 40; // верх двери
    let canopy_y1 = base + 40 + canopy_height;

    // Основная плита козырька
    box_fill(b, canopy_x0, canopy_x1, canopy_y0, canopy_y1, canopy_z0, canopy_z1, STONE);

    // Окна башни (теперь большие и глубокие)
    for level in [height / 5, height * 2 / 5, height * 3 / 5, height * 4 / 5] {
        let y0 = base + 4 + level;
        if y0 + 20 >= lantern_base {
            continue;
        }

        let t = (y0 - (base + 4)) as f32 / (lantern_base - (base + 4)).max(1) as f32;
        let r = (r_base as f32 * (1.0 - t) + r_top as f32 * t).round() as usize;

        if r < 30 {
            continue;
        }

        let win_w = 16; // Ширина окна 16 см
        let win_h = 24; // Высота окна 24 см
        let win_d = 10; // Глубина оконного проема 10 см

        for dy in 0..win_h {
            let y = y0 + dy;
            for dx in 0..win_w {
                let wx = cx - (win_w / 2) + dx;
                for depth in 0..win_d {
                    let mat = if depth == 0 { GLASS } else { EMPTY };
                    
                    // Передняя и задняя стены
                    put(b, wx, y, cz + r - depth, mat);
                    put(b, wx, y, cz.saturating_sub(r - depth), mat);
                    // Левая и правая стены
                    put(b, cx + r - depth, y, wx, mat);
                    put(b, cx.saturating_sub(r - depth), y, wx, mat);
                }
            }
        }
    }

    // Две широкие галереи: средняя и верхняя
    let mid_y = base + 4 + height * 58 / 100;
    add_gallery(b, cx, cz, mid_y, 130); // Радиус галереи 1.3 метра
    add_gallery(b, cx, cz, lantern_base.saturating_sub(2), 110);

    // Фонарная комната (стеклянная)
    let lantern_r = 65usize;
    disc(b, cx, lantern_base, cz, lantern_r + 15, WHITE);
    ring(b, cx, lantern_base, cz, lantern_r + 15, lantern_r + 10, STONE);

    for y in lantern_base + 1..lantern_base + 25 {
        for x in cx.saturating_sub(lantern_r)..=cx.saturating_add(lantern_r).min(b.size_x - 1) {
            for z in cz.saturating_sub(lantern_r)..=cz.saturating_add(lantern_r).min(b.size_z - 1) {
                let dx = x.abs_diff(cx);
                let dz = z.abs_diff(cz);
                let d2 = dx * dx + dz * dz;

                if d2 <= lantern_r * lantern_r && d2 >= (lantern_r - 2) * (lantern_r - 2) {
                    let is_post = (x == cx && (z == cz + lantern_r || z == cz.saturating_sub(lantern_r)))
                        || (z == cz && (x == cx + lantern_r || x == cx.saturating_sub(lantern_r)));

                    let material = if is_post || y % 6 == 0 { METAL } else { GLASS };
                    put(b, x, y, z, material);
                }
            }
        }
    }

    ring(b, cx, lantern_base + 25, cz, lantern_r, lantern_r.saturating_sub(2), METAL);

    sphere(b, cx, lantern_base + 12, cz, 5, LIGHT);

    // Красная коническая крыша
    for layer in 0..18 {
        let y = lantern_base + 26 + layer;
        if y >= b.size_y {
            break;
        }

        let r = 70usize.saturating_sub(layer * 4);
        if r == 0 {
            break;
        }
        disc(b, cx, y, cz, r, RED_ROOF);

        if layer == 0 {
            ring(b, cx, y, cz, r, r.saturating_sub(2), WHITE);
        }
    }

    let finial_y = lantern_base + 26 + 17;
    if finial_y < b.size_y {
        put(b, cx, finial_y, cz, METAL);
        put(b, cx, finial_y + 1, cz, METAL);
        put(b, cx, finial_y + 2, cz, METAL);
    }

    Some(lantern_base + 12)
}

// ============================================================
// 6. ИЗВИЛИСТАЯ БЕЛАЯ ДОРОЖКА (плавная S-кривая до берега)
// ============================================================

#[inline]
fn path_center_x(cx: usize, progress: f32) -> f32 {
    // Начало у берега (cx - 50), конец у двери пристройки (cx - 125)
    let start_x = cx as f32 - 50.0;
    let end_x = cx as f32 - 125.0;
    let base = start_x + (end_x - start_x) * progress;
    // Плавный изгиб вправо на середине пути
    let wiggle = (progress * std::f32::consts::PI).sin() * 60.0;
    base + wiggle
}

#[inline]
fn path_half_width(progress: f32) -> isize {
    (14.0 - progress * 4.0).round() as isize
}

fn generate_winding_path(
    b: &mut WorldBuilder,
    cx: usize,
    cz: usize,
    rx: usize,
    rz: usize,
    sea_level: usize,
    _lighthouse_base: usize,
) {
    // Координаты пристройки (должны совпадать с generate_lighthouse_props)
    let annex_x0 = cx.saturating_sub(180);
    let annex_x1 = cx.saturating_sub(70).min(b.size_x - 1);
    let annex_z0 = (cz + 250).min(b.size_z - 1);
    let annex_z1 = (cz + 380).min(b.size_z - 1);

    // Дорожка заканчивается у стены пристройки (z = annex_z0)
    let end_z = annex_z0;
    let start_z = (cz + rz.saturating_sub(20)).min(b.size_z.saturating_sub(1));

    if start_z <= end_z {
        return;
    }

    let span = (start_z - end_z).max(1) as f32;

    for z in end_z..=start_z {
        let progress = (start_z - z) as f32 / span;
        let xc = path_center_x(cx, progress).round() as isize;
        let half = path_half_width(progress);

        for dx in -half..=half {
            let xi = xc + dx;
            if xi < 0 { continue; }
            let x = xi as usize;
            if x >= b.size_x { continue; }
            if !is_land(x, z, cx, cz, rx, rz) { continue; }

            // Не строим дорожку ВНУТРИ пристройки (но на границе z=annex_z0 — можно, это под козырьком)
            if x >= annex_x0 && x <= annex_x1 && z > annex_z0 && z < annex_z1 {
                continue;
            }

            let y = terrain_height(x, z, cx, cz, rx, rz, sea_level).min(b.size_y - 1);
            put(b, x, y, z, PATH);

            if dx.abs() == half {
                put(b, x, y + 1, z, WHITE);
                if z % 4 == 0 {
                    put(b, x, y + 2, z, WHITE);
                }
            }
        }
    }
}

// ============================================================
// 7. ДЕКОРАЦИИ ОКОЛО МАЯКА (исправлено)
// ============================================================

fn generate_lighthouse_props(b: &mut WorldBuilder, cx: usize, cz: usize, base: usize, rx: usize, rz: usize, sea_level: usize) {
    if base + 8 >= b.size_y {
        return;
    }

    let x0 = cx.saturating_sub(180);
    let x1 = cx.saturating_sub(70).min(b.size_x - 1);
    let z0 = (cz + 250).min(b.size_z - 1);
    let z1 = (cz + 380).min(b.size_z - 1);

    if x0 < x1 && z0 < z1 {
        let annex_cx = (x0 + x1) / 2;
        let annex_cz = (z0 + z1) / 2;
        let annex_base = terrain_height(annex_cx, annex_cz, cx, cz, rx, rz, sea_level).min(b.size_y - 1);

        // Высота пристройки = 1.5 × высота двери маяка (36) = 54 вокселя
        let annex_height = 54usize;

        // Стены
        box_fill(b, x0, x1, annex_base, annex_base + annex_height, z0, z1, WHITE);
        // Красная крыша
        box_fill(b, x0, x1, annex_base + annex_height, annex_base + annex_height + 2, z0, z1, RED_ROOF);

        // Окна со стороны, противоположной дорожке (z1)
        for x in (x0 + 12..x1.saturating_sub(12)).step_by(18) {
            put(b, x, annex_base + 10, z1.saturating_sub(1), GLASS);
            put(b, x, annex_base + 11, z1.saturating_sub(1), GLASS);
            put(b, x, annex_base + 20, z1.saturating_sub(1), GLASS);
            put(b, x, annex_base + 21, z1.saturating_sub(1), GLASS);
        }

        // === ДВЕРЬ ПРИСТРОЙКИ (на южной стене, обращена к дорожке) ===
        let annex_door_height = 36usize; // как в маяке
        let annex_door_width = 20usize;
        let annex_door_x = (x0 + x1) / 2;
        let annex_door_z = z0; // южная стена

        box_fill(
            b,
            annex_door_x.saturating_sub(annex_door_width / 2),
            annex_door_x + annex_door_width / 2 + 1,
            annex_base,
            annex_base + annex_door_height,
            annex_door_z,
            annex_door_z + 1,
            DARK_WOOD,
        );
        // Металлическая ручка
        put(b, annex_door_x + 7, annex_base + 18, annex_door_z + 1, METAL);

        // === КОЗЫРЁК НАД ДВЕРЬЮ ПРИСТРОЙКИ ===
        // Высота козырька = 0.5 × высота двери = 18 вокселей
        let annex_canopy_height = 3usize;
        let annex_canopy_overhang = 10usize; // выступает вперёд (в -z, к дорожке)
        let annex_canopy_x0 = annex_door_x.saturating_sub(annex_door_width / 2 + 4);
        let annex_canopy_x1 = annex_door_x + annex_door_width / 2 + 5;
        let annex_canopy_z0 = annex_door_z.saturating_sub(annex_canopy_overhang);
        let annex_canopy_z1 = annex_door_z;
        let annex_canopy_y0 = annex_base + annex_door_height;
        let annex_canopy_y1 = annex_base + annex_door_height + annex_canopy_height;

        // Основная плита козырька (камень)
        box_fill(b, annex_canopy_x0, annex_canopy_x1, annex_canopy_y0, annex_canopy_y1, annex_canopy_z0, annex_canopy_z1, STONE);
    }

    // Террасная стена перед маяком
    let wall_z = (cz + 260).min(b.size_z - 1);
    box_fill(
        b,
        cx.saturating_sub(200),
        (cx + 200).min(b.size_x),
        base + 2,
        base + 4,
        wall_z,
        (wall_z + 2).min(b.size_z),
        WHITE,
    );

    for x in (cx.saturating_sub(200)..(cx + 200).min(b.size_x)).step_by(24) {
        if x.abs_diff(cx) < 20 { continue; }
        put(b, x, base + 5, wall_z, STONE);
        put(b, x, base + 6, wall_z, METAL);
    }
}

// ============================================================
// 8. СОЕДИНИТЕЛЬНАЯ ДОРОЖКА ОТ ПРИСТРОЙКИ К МАЯКУ
// ============================================================

fn generate_path_to_annex(
    b: &mut WorldBuilder,
    cx: usize,
    cz: usize,
    rx: usize,
    rz: usize,
    sea_level: usize,
) {
    // Координаты пристройки (должны совпадать с generate_lighthouse_props)
    let x0 = cx.saturating_sub(180);
    let x1 = cx.saturating_sub(70).min(b.size_x - 1);
    let z0 = (cz + 250).min(b.size_z - 1);
    
    // Дверь маяка находится примерно на cz + 140 (door_z в generate_lighthouse)
    let door_z = (cz + 140).min(b.size_z - 1);
    let door_x = cx; // Дверь по центру маяка
    
    // Центр пристройки
    let annex_x = (x0 + x1) / 2;
    let annex_z = z0;
    
    // Строим прямую дорожку от пристройки к двери маяка
    let steps = 100;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let x = (annex_x as f32 + (door_x as f32 - annex_x as f32) * t).round() as usize;
        let z = (annex_z as f32 + (door_z as f32 - annex_z as f32) * t).round() as usize;
        
        if x >= b.size_x || z >= b.size_z { continue; }
        if !is_land(x, z, cx, cz, rx, rz) { continue; }
        
        // let y = terrain_height(x, z, cx, cz, rx, rz, sea_level).min(b.size_y - 1);
        
        // Ширина дорожки 6 вокселей
        for dx in -18..=18 {
            let xi = (x as isize + dx) as usize;
            if xi >= b.size_x { continue; }
            if !is_land(xi, z, cx, cz, rx, rz) { continue; }
            
            let yi = terrain_height(xi, z, cx, cz, rx, rz, sea_level).min(b.size_y - 1);
            put(b, xi, yi, z, PATH);
            
            // Бордюры по краям
            if dx.abs() == 18 {
                put(b, xi, yi + 1, z, WHITE);
            }
        }
    }
}

// ============================================================
// 8. ДЕРЕВЬЯ И РАСТИТЕЛЬНОСТЬ
// ============================================================

fn generate_tree(b: &mut WorldBuilder, x: usize, y: usize, z: usize, height: usize) {
    if y >= b.size_y {
        return;
    }

    for h in 0..height {
        put(b, x, y + h, z, DARK_WOOD);
    }

    for layer in 0..4 {
        let radius = 3usize.saturating_sub(layer / 2);
        sphere(b, x, y + height - 1 + layer, z, radius, LEAVES);
    }

    put(b, x, y + height + 3, z, GRASS);
}

fn generate_vegetation(
    b: &mut WorldBuilder,
    cx: usize,
    cz: usize,
    rx: usize,
    rz: usize,
    sea_level: usize,
) {
    let path_end_z = (cz + 250).min(b.size_z.saturating_sub(1));
    let path_start_z = (cz + rz.saturating_sub(20)).min(b.size_z.saturating_sub(1));
    let span = (path_start_z.saturating_sub(path_end_z)).max(1) as f32;

    for i in 0..160 {
        let x = (i * 73 + 17) % b.size_x;
        let z = (i * 97 + 31) % b.size_z;

        if !is_land(x, z, cx, cz, rx, rz) { continue; }
        if island_distance(x, z, cx, cz, rx, rz) > 0.70 { continue; }

        let dx = x.abs_diff(cx);
        let dz = z.abs_diff(cz);
        if dx * dx + dz * dz < 240 * 240 { continue; } // не лезем в основание маяка

        // === НОВАЯ ПРОВЕРКА: не ставим деревья/кусты на дорожку ===
        if z >= path_end_z && z <= path_start_z {
            let progress = (path_start_z - z) as f32 / span;
            let xc = path_center_x(cx, progress).round() as isize;
            let half = path_half_width(progress) + 4; // +4 запас на крону
            if (x as isize - xc).abs() <= half { continue; }
        }
        // ===========================================================

        let y = terrain_height(x, z, cx, cz, rx, rz, sea_level).min(b.size_y - 1);

        match i % 6 {
            0 | 1 => generate_tree(b, x, y + 1, z, 4 + i % 3),
            2 => { sphere(b, x, y + 1, z, 2, LEAVES); put(b, x, y + 3, z, GRASS); }
            3 => {
                for h in 1..=3 { put(b, x, y + h, z, GRASS); }
                if x + 1 < b.size_x { put(b, x + 1, y + 2, z, LEAVES); }
            }
            4 => put(b, x, y + 1, z, MOSS),
            _ => put(b, x, y + 1, z, if i % 2 == 0 { CORAL } else { GRASS }),
        }
    }
}

// ============================================================
// 9. ПОДВОДНЫЙ МИР
// ============================================================

fn generate_underwater(b: &mut WorldBuilder, cx: usize, cz: usize, rx: usize, rz: usize) {
    for i in 0..85 {
        let x = (i * 29 + 7) % b.size_x;
        let z = (i * 41 + 17) % b.size_z;

        if is_land(x, z, cx, cz, rx, rz) {
            continue;
        }

        let y = 3.min(b.size_y - 1);

        match i % 4 {
            0 => sphere(b, x, y, z, 2 + i % 2, DARK_STONE),
            1 => {
                sphere(b, x, y, z, 2, CORAL);
                if y + 3 < b.size_y {
                    put(b, x, y + 3, z, CORAL);
                    put(b, x + 1, y + 2, z, CORAL);
                }
            }
            2 => {
                for h in 0..4 {
                    put(b, x, y + h, z, DARK_STONE);
                }
            }
            _ => {
                for h in 0..3 {
                    put(b, x, y + h, z, CORAL);
                }
                if x + 1 < b.size_x {
                    put(b, x + 1, y + 1, z, CORAL);
                }
            }
        }
    }
}

// ============================================================
// ГЛАВНЫЙ ГЕНЕРАТОР
// ============================================================

pub fn create_default_world(size_x: usize, size_y: usize, size_z: usize) -> VoxelWorld {
    let start = Instant::now();
    let mut builder = WorldBuilder::new(size_x, size_y, size_z);

    if size_x < 30 || size_y < 30 || size_z < 30 {
        return builder.build();
    }

    let cx = size_x / 2;
    let cz = size_z / 2;
    let min_dim = size_x.min(size_z);

    let rx = (min_dim * 42 / 100).min(cx.saturating_sub(2));
    let rz = (min_dim * 39 / 100).min(cz.saturating_sub(2));

    let sea_level = 8.min(size_y - 1);

    // 1. Океан и остров.
    generate_terrain_parallel(&mut builder, cx, cz, rx, rz, sea_level);

    // 2. Берег и скалы.
    generate_shore_foam(&mut builder, cx, cz, rx, rz, sea_level);
    generate_cliffs(&mut builder, cx, cz, rx, rz, sea_level);

    // 3. Маяк.
    let lighthouse_base =
        terrain_height(cx, cz, cx, cz, rx, rz, sea_level).min(size_y - 1);

    let light_y = generate_lighthouse(&mut builder, cx, cz, lighthouse_base)
                        .unwrap_or(lighthouse_base + 900);

    // 4. Дорожка, террасы, декор.
    generate_winding_path(&mut builder, cx, cz, rx, rz, sea_level, lighthouse_base);
    generate_lighthouse_props(&mut builder, cx, cz, lighthouse_base, rx, rz, sea_level);
    generate_path_to_annex(&mut builder, cx, cz, rx, rz, sea_level);

    // 5. Растительность и подводный мир.
    generate_vegetation(&mut builder, cx, cz, rx, rz, sea_level);
    generate_underwater(&mut builder, cx, cz, rx, rz);

    // ============================================================
    // ИСТОЧНИКИ СВЕТА
    // ============================================================
    let mut lights: Vec<Light> = Vec::new();
    
    let center_x = cx as f32 * VOXEL_SCALE;
    let center_z = cz as f32 * VOXEL_SCALE;
    
    // 1. Основной вращающийся прожектор маяка (теплый белый)
    lights.push(
        Light::new(
            Vec3::new(center_x, light_y as f32 * VOXEL_SCALE, center_z),
            Vec3::new(1.0, 0.92, 0.70),  // теплый белый
            2.0,                          // интенсивность
            40.0,                         // радиус 18 метров
            LIGHT_ROTATING,
        )
        .with_cone(0.5),
    );
    
    // 2. Мигающий красный фонарь на самой крыше (авиационный огонь)
    lights.push(
        Light::new(
            Vec3::new(center_x, (light_y + 35) as f32 * VOXEL_SCALE, center_z),
            Vec3::new(1.0, 0.15, 0.10),  // ярко-красный
            1.0,
            8.0,
            LIGHT_BLINKING,
        )
        .with_phase(0.0),
    );
    
    // 3. Габаритные красные огни под нижней галереей (4 штуки по сторонам света)
    let gallery_y = lighthouse_base + 4 + (900 * 58 / 100); // средняя галерея
    let gallery_radius = 1.30; // 1.3 метра
    for k in 0..4 {
        let angle = k as f32 * std::f32::consts::TAU / 4.0;
        let px = center_x + angle.cos() * gallery_radius;
        let pz = center_z + angle.sin() * gallery_radius;
        lights.push(
            Light::new(
                Vec3::new(px, (gallery_y - 1) as f32 * VOXEL_SCALE, pz),
                Vec3::new(1.0, 0.20, 0.10),
                1.2,
                4.0,
                LIGHT_BLINKING,
            )
            .with_phase(k as f32 * 1.5), // Сдвиг фазы — мигают по очереди
        );
    }
    
    // 4. Габаритные огни под верхней галереей (еще 4 штуки)
    let upper_gallery_y = lighthouse_base + 900 - 35 - 2;
    let upper_radius = 1.10;
    for k in 0..4 {
        let angle = k as f32 * std::f32::consts::TAU / 4.0 + std::f32::consts::FRAC_PI_4;
        let px = center_x + angle.cos() * upper_radius;
        let pz = center_z + angle.sin() * upper_radius;
        lights.push(
            Light::new(
                Vec3::new(px, (upper_gallery_y - 1) as f32 * VOXEL_SCALE, pz),
                Vec3::new(1.0, 0.25, 0.10),
                1.0,
                3.5,
                LIGHT_BLINKING,
            )
            .with_phase(k as f32 * 1.5 + 0.75),
        );
    }
    
    // 5. Лампочка над входной дверью (теплый желтый, постоянный свет)
    let door_z = (cz + 140).min(size_z - 1);
    lights.push(
        Light::new(
            Vec3::new(center_x, (lighthouse_base + 42) as f32 * VOXEL_SCALE, door_z as f32 * VOXEL_SCALE),
            Vec3::new(1.0, 0.85, 0.55),  // теплый желтый
            0.6,
            3.5,
            LIGHT_STATIC,
        ),
    );
    
    // 6. Внутреннее освещение фонарной комнаты (через стекло)
    lights.push(
        Light::new(
            Vec3::new(center_x, (light_y - 5) as f32 * VOXEL_SCALE, center_z),
            Vec3::new(1.0, 0.95, 0.80),
            0.6,
            5.0,
            LIGHT_STATIC,
        ),
    );

    let mut world = builder.build();
    world.lights = lights;

    log(&format!(
        "Остров с красно-белым маяком ({}x{}x{}) сгенерирован за {:.2?} | Активных чанков: {}",
        size_x,
        size_y,
        size_z,
        start.elapsed(),
        world.chunks.len()
    ));

    world
}