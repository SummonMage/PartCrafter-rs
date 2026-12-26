use crate::model::{heads, linear, norm, sdpa};
use anyhow::{ensure, Context, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use image::{imageops, Rgb, RgbImage};
use std::path::Path;

const WIDTH: usize = 1024;
const PATCH: usize = 14;
const SIDE: usize = 224;
const GRID: usize = SIDE / PATCH;

/// Center the masked object at 90% of a white square. Opaque inputs must
/// already have a clean background; no external segmentation service is used.
pub(super) fn prepare(path: &Path) -> Result<Tensor> {
    let rgba = image::open(path)
        .with_context(|| format!("reading image {}", path.display()))?
        .to_rgba8();
    let (mut left, mut top) = rgba.dimensions();
    let (mut right, mut bottom) = (0, 0);
    for (x, y, pixel) in rgba.enumerate_pixels() {
        if pixel[3] != 0 {
            left = left.min(x);
            top = top.min(y);
            right = right.max(x + 1);
            bottom = bottom.max(y + 1);
        }
    }
    ensure!(right > left && bottom > top, "image is fully transparent");
    let (w, h) = (right - left, bottom - top);
    let side = (w.max(h) as f64 / 0.9).round() as u32;
    ensure!(side <= 16384, "image too large to pad");
    let mut rgb = RgbImage::from_pixel(side, side, Rgb([255; 3]));
    for y in 0..h {
        for x in 0..w {
            let p = rgba.get_pixel(x + left, y + top);
            let a = u32::from(p[3]);
            let color = std::array::from_fn(|c| {
                ((u32::from(p[c]) * a + 255 * (255 - a) + 127) / 255) as u8
            });
            rgb.put_pixel(x + (side - w) / 2, y + (side - h) / 2, Rgb(color));
        }
    }
    let rgb = imageops::resize(&rgb, 256, 256, imageops::FilterType::CatmullRom);
    let crop = imageops::crop_imm(&rgb, 16, 16, SIDE as u32, SIDE as u32).to_image();
    let mut pixels = Vec::with_capacity(SIDE * SIDE * 3);
    for (c, (mean, std)) in [(0.485, 0.229), (0.456, 0.224), (0.406, 0.225)]
        .into_iter()
        .enumerate()
    {
        pixels.extend(crop.pixels().map(|p| (f32::from(p[c]) / 255. - mean) / std));
    }
    Ok(Tensor::from_vec(pixels, (1, 3, SIDE, SIDE), &Device::Cpu)?)
}

// PyTorch interpolate(bicubic, align_corners=false), coefficient -0.75.
fn interpolation() -> Result<Tensor> {
    let mut matrix = vec![0f32; GRID * 37];
    for i in 0..GRID {
        let src = (i as f32 + 0.5) * 37. / GRID as f32 - 0.5;
        for j in (src.floor() as i32 - 1)..=(src.floor() as i32 + 2) {
            let d = (src - j as f32).abs();
            let weight = if d < 1. {
                1. + d * d * (1.25 * d - 2.25)
            } else {
                -0.75 * (d - 1.) * (d - 2.).powi(2)
            };
            matrix[i * 37 + j.clamp(0, 36) as usize] += weight;
        }
    }
    Ok(Tensor::from_vec(matrix, (GRID, 37), &Device::Cpu)?)
}

fn positions(w: &VarBuilder) -> Result<Tensor> {
    let pos = w.get((1, 1370, WIDTH), "position_embeddings")?;
    let grid = pos.narrow(1, 1, 1369)?.reshape((37, 37 * WIDTH))?;
    let weights = interpolation()?;
    let rows = weights.matmul(&grid)?.reshape((GRID, 37, WIDTH))?;
    let cols = rows.transpose(0, 1)?.contiguous()?.reshape((37, GRID * WIDTH))?;
    let patches = weights.matmul(&cols)?.reshape((GRID, GRID, WIDTH))?
        .transpose(0, 1)?.contiguous()?.reshape((1, GRID * GRID, WIDTH))?;
    Ok(Tensor::cat(&[&pos.narrow(1, 0, 1)?, &patches], 1)?)
}

pub(super) fn encode(w: VarBuilder, pixels: &Tensor) -> Result<Tensor> {
    let embeddings = w.pp("embeddings");
    let patch = embeddings.pp("patch_embeddings.projection");
    let kernel = patch.get((WIDTH, 3, PATCH, PATCH), "weight")?;
    let patches = pixels.conv2d(&kernel, 0, PATCH, 1, 1)?
        .flatten_from(2)?.transpose(1, 2)?.contiguous()?
        .broadcast_add(&patch.get(WIDTH, "bias")?)?;
    let cls = embeddings.get((1, 1, WIDTH), "cls_token")?;
    let mut x = (Tensor::cat(&[cls, patches], 1)? + positions(&embeddings)?)?;
    for i in 0..24 {
        let block = w.pp(format!("encoder.layer.{i}"));
        let h = norm(block.pp("norm1"), &x, 1e-6)?;
        let attn = block.pp("attention.attention");
        let qkv = |name| heads(&linear(attn.pp(name), &h)?, 64);
        let values = sdpa(&qkv("query")?, &qkv("key")?, &qkv("value")?, 1)?;
        let h = linear(block.pp("attention.output.dense"), &values)?;
        x = (x + h.broadcast_mul(&block.get(WIDTH, "layer_scale1.lambda1")?)?)?;
        let h = norm(block.pp("norm2"), &x, 1e-6)?;
        let h = linear(block.pp("mlp.fc1"), &h)?.gelu_erf()?;
        let h = linear(block.pp("mlp.fc2"), &h)?;
        x = (x + h.broadcast_mul(&block.get(WIDTH, "layer_scale2.lambda1")?)?)?;
    }
    norm(w.pp("layernorm"), &x, 1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolation_preserves_constant_and_ramp() -> Result<()> {
        let m = interpolation()?.to_vec2::<f32>()?;
        for (i, row) in m.iter().enumerate() {
            assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-5);
            let ramp: f32 = row.iter().enumerate().map(|(j, w)| j as f32 * w).sum();
            assert!((ramp - ((i as f32 + 0.5) * 37. / 16. - 0.5)).abs() < 0.1);
        }
        Ok(())
    }
}
