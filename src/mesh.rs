use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Result, bail, ensure};
use mcubes::{MarchingCubes, MeshSide};
use serde_json::json;

const BOUND: f32 = 1.005;
const QUERY_BATCH: usize = 512;

pub(super) struct Part {
    positions: Vec<[f32; 3]>,
    faces: Vec<[u32; 3]>,
}

pub(super) fn extract(
    cells: usize,
    mut query: impl FnMut(&[[f32; 3]]) -> Result<Vec<f32>>,
) -> Result<Part> {
    let n = cells + 1;
    let step = 2. * BOUND / cells as f32;
    let count = n.pow(3);
    let mut field = Vec::with_capacity(count);
    // mcubes stores x fastest. Sample the inclusive endpoints for every part
    // in the same coordinate frame, without normalizing parts independently.
    for start in (0..count).step_by(QUERY_BATCH) {
        let points: Vec<_> = (start..count.min(start + QUERY_BATCH))
            .map(|i| [i % n, i / n % n, i / (n * n)].map(|j| j as f32 * step - BOUND))
            .collect();
        let values = query(&points)?;
        ensure!(values.len() == points.len(), "wrong number of decoder logits");
        ensure!(values.iter().all(|v| v.is_finite()), "non-finite decoder logit");
        field.extend(values);
    }
    // Ask mcubes for topology only. Unit signs preserve its < 0 test, and a
    // doubled grid puts every crossing at an exact integer edge midpoint.
    // This avoids comparing floats interpolated in opposite directions.
    let signs = field
        .iter()
        .map(|&v| if v < 0. { -1. } else { 1. })
        .collect();
    let grid = MarchingCubes::new(
        (n, n, n),
        (2., 2., 2.),
        (1., 1., 1.),
        [0.; 3].into(),
        signs,
        0.,
    )?;
    // Occupied points have positive logits, the opposite of mcubes' SDF convention.
    let surface = grid.generate(MeshSide::InsideOnly);
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut ids = HashMap::new();
    let sample = |[x, y, z]: [usize; 3]| field[x + n * (y + n * z)];
    for tri in surface.indices.chunks_exact(3) {
        let mut face = [0; 3];
        for (id, &index) in face.iter_mut().zip(tri) {
            let p = surface.vertices[index].posit;
            let mid = [p.x, p.y, p.z].map(|v| v as usize);
            let lo = mid.map(|v| v / 2);
            let hi = mid.map(|v| v.div_ceil(2));
            let a = f64::from(sample(lo));
            let b = f64::from(sample(hi));
            // Crossings exactly at a grid node also coincide across axes.
            let key = if a == 0. {
                lo.map(|v| 2 * v)
            } else if b == 0. {
                hi.map(|v| 2 * v)
            } else {
                mid
            };
            *id = *ids.entry(key).or_insert_with(|| {
                let t = a / (a - b);
                let world = |v: usize| f64::from(v as f32 * step - BOUND);
                positions.push(std::array::from_fn(|i| {
                    let start = world(lo[i]);
                    (start + (world(hi[i]) - start) * t) as f32
                }));
                (positions.len() - 1) as u32
            });
        }
        let [a, b, c] = face;
        if a != b && b != c && c != a {
            faces.push(face);
        }
    }
    if faces.is_empty() {
        let min = field.iter().copied().fold(f32::INFINITY, f32::min);
        let max = field.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        bail!("decoder field has no zero surface (field range [{min}, {max}])");
    }
    Ok(Part { positions, faces })
}

pub(super) enum Format {
    Obj,
    Glb,
}

impl Format {
    pub(super) fn from_path(path: &Path) -> Result<Self> {
        match path.extension().and_then(|s| s.to_str()) {
            Some(s) if s.eq_ignore_ascii_case("obj") => Ok(Self::Obj),
            Some(s) if s.eq_ignore_ascii_case("glb") => Ok(Self::Glb),
            _ => bail!("output must end in .obj or .glb"),
        }
    }

    pub(super) fn save(self, path: &Path, parts: &[Part]) -> Result<()> {
        let mut out = BufWriter::new(File::create(path)?);
        match self {
            Self::Obj => write_obj(&mut out, parts)?,
            Self::Glb => write_glb(&mut out, parts)?,
        }
        Ok(out.flush()?)
    }
}

fn write_obj(out: &mut impl Write, parts: &[Part]) -> Result<()> {
    let mut base = 1usize;
    for (i, part) in parts.iter().enumerate() {
        writeln!(out, "o part_{i}")?;
        for [x, y, z] in &part.positions {
            writeln!(out, "v {x} {y} {z}")?;
        }
        for face in &part.faces {
            let [a, b, c] = face.map(|j| base + j as usize);
            writeln!(out, "f {a} {b} {c}")?;
        }
        base += part.positions.len();
    }
    Ok(())
}

fn write_glb(out: &mut impl Write, parts: &[Part]) -> Result<()> {
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut meshes = Vec::new();
    let mut nodes = Vec::new();
    let mut offset = 0usize;
    for (i, part) in parts.iter().enumerate() {
        let mut min = part.positions[0];
        let mut max = min;
        for pos in &part.positions {
            for axis in 0..3 {
                min[axis] = min[axis].min(pos[axis]);
                max[axis] = max[axis].max(pos[axis]);
            }
        }
        let p = accessors.len();
        let indices = p + 1;
        // Both records are triples of 32-bit values, already 4-byte aligned.
        for (count, target) in [(part.positions.len(), 34962), (part.faces.len(), 34963)] {
            let bytes = count * 12;
            views.push(json!({"buffer":0,"byteOffset":offset,"byteLength":bytes,"target":target}));
            offset += bytes;
        }
        accessors.push(json!({"bufferView":p,"componentType":5126,"count":part.positions.len(),
                              "type":"VEC3","min":min,"max":max}));
        accessors.push(json!({"bufferView":indices,"componentType":5125,
                              "count":part.faces.len()*3,"type":"SCALAR"}));
        let name = format!("part_{i}");
        meshes.push(json!({"name":name,"primitives":[{"attributes":{"POSITION":p},"indices":indices}]}));
        nodes.push(json!({"name":name,"mesh":i}));
    }
    let scene = json!({
        "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":(0..parts.len()).collect::<Vec<_>>()}],
        "nodes":nodes, "meshes":meshes, "bufferViews":views, "accessors":accessors,
        "buffers":[{"byteLength":offset}]
    });
    let mut data = serde_json::to_vec(&scene)?;
    data.resize(data.len().next_multiple_of(4), b' ');
    let len = u32::try_from(28 + data.len() + offset)?;
    out.write_all(b"glTF")?;
    out.write_all(&2u32.to_le_bytes())?;
    out.write_all(&len.to_le_bytes())?;
    out.write_all(&(data.len() as u32).to_le_bytes())?;
    out.write_all(b"JSON")?;
    out.write_all(&data)?;
    out.write_all(&(offset as u32).to_le_bytes())?;
    out.write_all(b"BIN\0")?;
    for part in parts {
        for x in part.positions.iter().flatten() {
            out.write_all(&x.to_le_bytes())?;
        }
        for index in part.faces.iter().flatten() {
            out.write_all(&index.to_le_bytes())?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plane_in_world_space_with_outward_winding() -> Result<()> {
        let mut samples = 0;
        let part = extract(8, |points| {
            samples += points.len();
            assert!(points.len() <= QUERY_BATCH);
            Ok(points.iter().map(|p| 0.18 - p[0]).collect())
        })?;
        assert_eq!(samples, 9usize.pow(3));
        assert_eq!(part.faces.len(), 128);
        for p in &part.positions {
            assert!((p[0] - 0.18).abs() < 1e-5);
        }
        for face in part.faces {
            let [a, b, c] = face.map(|i| part.positions[i as usize]);
            assert!((b[1] - a[1]) * (c[2] - a[2]) > (c[1] - a[1]) * (b[2] - a[2]));
        }
        Ok(())
    }

    #[test]
    fn closed_surface_has_two_faces_per_edge() -> Result<()> {
        let part = extract(24, |points| {
            Ok(points
                .iter()
                .map(|&[x, y, z]| 0.45 - (x - 0.07).powi(2) - (y + 0.12).powi(2) - z * z)
                .collect())
        })?;
        let mut edges = HashMap::new();
        for [a, b, c] in part.faces {
            for (i, j) in [(a, b), (b, c), (c, a)] {
                *edges.entry((i.min(j), i.max(j))).or_insert(0) += 1;
            }
        }
        assert_eq!(edges.values().filter(|&&count| count != 2).count(), 0);
        Ok(())
    }

    #[test]
    fn empty_surface_reports_decoder_range() {
        let err = extract(8, |points| {
            Ok(points
                .iter()
                .map(|p| if p[0] < 0. { -4. } else { -1. })
                .collect())
        })
        .err()
        .unwrap();
        assert!(err.to_string().contains("field range [-4, -1]"));
    }

    #[test]
    fn invalid_fields_do_not_produce_placeholder_meshes() {
        for value in [1., f32::NAN] {
            assert!(extract(8, |p| Ok(vec![value; p.len()])).is_err());
        }
        assert!(extract(8, |_| Ok(Vec::new())).is_err());
    }

    #[test]
    fn multipart_glb_and_obj_indices() -> Result<()> {
        let parts = [0., 0.42].map(|z| {
            extract(8, |p| Ok(p.iter().map(|v| z - v[2]).collect())).unwrap()
        });
        let mut buf = Vec::new();
        write_glb(&mut buf, &parts)?;
        let word = |i: usize| u32::from_le_bytes(buf[i..i + 4].try_into().unwrap()) as usize;
        assert_eq!(&buf[..4], b"glTF");
        assert_eq!(word(4), 2);
        assert_eq!(word(8), buf.len());
        let end = 20 + word(12);
        assert_eq!(end % 4, 0);
        assert_eq!(&buf[16..20], b"JSON");
        let doc: serde_json::Value = serde_json::from_slice(&buf[20..end])?;
        assert_eq!(doc["scenes"][0]["nodes"], json!([0, 1]));
        assert_eq!(&buf[end + 4..end + 8], b"BIN\0");
        let bin = end + 8;
        assert_eq!(word(end), buf.len() - bin);
        assert_eq!(doc["buffers"][0]["byteLength"], word(end));
        for (i, part) in parts.iter().enumerate() {
            assert_eq!(doc["nodes"][i]["mesh"], i);
            let primitive = &doc["meshes"][i]["primitives"][0];
            let p = primitive["attributes"]["POSITION"].as_u64().unwrap() as usize;
            let f = primitive["indices"].as_u64().unwrap() as usize;
            let offset = |a: usize| {
                let view = doc["accessors"][a]["bufferView"].as_u64().unwrap() as usize;
                bin + doc["bufferViews"][view]["byteOffset"].as_u64().unwrap() as usize
            };
            assert_eq!(doc["accessors"][p]["count"], part.positions.len());
            assert_eq!(doc["accessors"][f]["count"], 3 * part.faces.len());
            for (j, v) in part.positions.iter().flatten().enumerate() {
                assert_eq!(word(offset(p) + j * 4), v.to_bits() as usize);
            }
            for (j, index) in part.faces.iter().flatten().enumerate() {
                assert_eq!(word(offset(f) + j * 4), *index as usize);
            }
        }
        let mut obj = Vec::new();
        write_obj(&mut obj, &parts)?;
        let text = String::from_utf8(obj)?;
        let second = text.split_once("o part_1\n").unwrap().1;
        let face = second.lines().find(|l| l.starts_with("f ")).unwrap();
        let [a, b, c] = parts[1].faces[0].map(|i| 1 + parts[0].positions.len() + i as usize);
        assert_eq!(face, format!("f {a} {b} {c}"));
        Ok(())
    }
}
