use crate::logger::log;
use crate::world::{Chunk, VoxelWorld};
use rayon::prelude::*;
use std::fs::File;
use std::io::{self, 
    BufReader, 
    // BufWriter, 
    Read,
    // Write
};
use std::time::Instant;

const MAGIC: &[u8; 4] = b"VXL2";

pub fn save_world(path: &str, world: &VoxelWorld) -> io::Result<()> {
    // let start = Instant::now();
    // let file = File::create(path)?;
    // let mut writer = BufWriter::new(file);

    // let active_chunks: Vec<(u16, u16, u16, &Chunk)> = world
    //     .grid
    //     .iter()
    //     .enumerate()
    //     .filter_map(|(idx, &slot)| {
    //         if slot == 0 {
    //             return None;
    //         }
    //         let cx = (idx % world.chunks_x) as u16;
    //         let rem = idx / world.chunks_x;
    //         let cz = (rem % world.chunks_z) as u16;
    //         let cy = (rem / world.chunks_z) as u16;
    //         Some((cx, cy, cz, &world.chunks[(slot - 1) as usize]))
    //     })
    //     .collect();

    // writer.write_all(MAGIC)?;
    // writer.write_all(&(world.size_x as u32).to_le_bytes())?;
    // writer.write_all(&(world.size_y as u32).to_le_bytes())?;
    // writer.write_all(&(world.size_z as u32).to_le_bytes())?;
    // writer.write_all(&(active_chunks.len() as u32).to_le_bytes())?;

    // for (cx, cy, cz, chunk) in &active_chunks {
    //     writer.write_all(&cx.to_le_bytes())?;
    //     writer.write_all(&cy.to_le_bytes())?;
    //     writer.write_all(&cz.to_le_bytes())?;
    //     writer.write_all(&chunk.lod0)?;
    // }

    // writer.flush()?;

    // let size_mb = (20 + active_chunks.len() * 4102) as f32 / (1024.0 * 1024.0);
    // log(&format!(
    //     "Мир сохранен в '{}' за {:.2?} ({} чанков, {:.2} МБ)",
    //     path,
    //     start.elapsed(),
    //     active_chunks.len(),
    //     size_mb
    // ));
    Ok(())
}

pub fn load_world(path: &str) -> io::Result<VoxelWorld> {
    let start = Instant::now();
    let file = File::open(path)?;
    let mut reader = BufReader::new(file);

    let mut header = [0u8; 20];
    reader.read_exact(&mut header)?;

    if &header[0..4] != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Неверный формат файла (ожидается VXL2)",
        ));
    }

    let sx = u32::from_le_bytes(header[4..8].try_into().unwrap()) as usize;
    let sy = u32::from_le_bytes(header[8..12].try_into().unwrap()) as usize;
    let sz = u32::from_le_bytes(header[12..16].try_into().unwrap()) as usize;
    let count = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;

    let mut raw_records = Vec::with_capacity(count);
    for _ in 0..count {
        let mut coord_buf = [0u8; 6];
        reader.read_exact(&mut coord_buf)?;
        let cx = u16::from_le_bytes(coord_buf[0..2].try_into().unwrap()) as usize;
        let cy = u16::from_le_bytes(coord_buf[2..4].try_into().unwrap()) as usize;
        let cz = u16::from_le_bytes(coord_buf[4..6].try_into().unwrap()) as usize;

        let mut lod0 = [0u8; 4096];
        reader.read_exact(&mut lod0)?;
        raw_records.push((cx, cy, cz, lod0));
    }

    let built_chunks: Vec<(usize, usize, usize, Chunk)> = raw_records
        .into_par_iter()
        .map(|(cx, cy, cz, lod0)| (cx, cy, cz, Chunk::from_lod0(lod0)))
        .collect();

    let mut world = VoxelWorld::new_empty(sx, sy, sz);
    for (cx, cy, cz, chunk) in built_chunks {
        if cx < world.chunks_x && cy < world.chunks_y && cz < world.chunks_z {
            world.insert_chunk(cx, cy, cz, chunk);
        }
    }

    log(&format!(
        "Мир {}x{}x{} загружен за {:.2?} ({} активных чанков)",
        sx,
        sy,
        sz,
        start.elapsed(),
        world.chunks.len()
    ));
    Ok(world)
}