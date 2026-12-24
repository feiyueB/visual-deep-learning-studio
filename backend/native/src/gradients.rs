use base64::{engine::general_purpose::STANDARD, Engine};
use numpy::PyReadonlyArray1;
use pyo3::{exceptions::PyRuntimeError, prelude::*, types::PyList};

const LIMIT: usize = 4096;
const SIZE: usize = 96;
const COLORS: [[f32; 3]; 5] = [
    [15., 23., 42.],
    [30., 64., 175.],
    [34., 211., 238.],
    [250., 204., 21.],
    [239., 68., 68.],
];

fn heatmap(values: &[f32]) -> Result<String, png::EncodingError> {
    let side = (values.len() as f64).sqrt().ceil().max(1.) as usize;
    let mut pixels: Vec<f32> = values
        .iter()
        .map(|v| if v.is_finite() { v.abs() } else { 0. })
        .collect();
    pixels.resize(side * side, 0.);
    // 与 NumPy 的线性百分位插值一致，包含为补齐方阵添加的零。
    let mut sorted = pixels.clone();
    sorted.sort_unstable_by(f32::total_cmp);
    let pos = (sorted.len() - 1) as f64 * 0.995;
    let lo = sorted[pos.floor() as usize] as f64;
    let hi = sorted[pos.ceil() as usize] as f64;
    let mut high = (lo + (hi - lo) * pos.fract()) as f32;
    if high <= 0. {
        high = *sorted.last().unwrap();
        if high == 0. {
            high = 1.;
        }
    }

    // 先给小方阵着色，再以最近邻方式放大，避免在放大图上重复插值。
    let palette: Vec<[u8; 3]> = pixels
        .into_iter()
        .map(|value| {
            let scale = (value / high).min(1.) * 4.;
            let i = (scale as usize).min(3);
            let t = scale - i as f32;
            std::array::from_fn(|c| (COLORS[i][c] * (1. - t) + COLORS[i + 1][c] * t) as u8)
        })
        .collect();
    // 与 Pillow 的最近邻采样一致，从首个像素中心逐步累加源坐标。
    let step = side as f64 / SIZE as f64;
    let mut center = step / 2.;
    let indices: [usize; SIZE] = std::array::from_fn(|_| {
        let pixel = center as usize;
        center += step;
        pixel
    });
    let mut rgb = Vec::with_capacity(SIZE * SIZE * 3);
    for y in indices {
        for x in indices {
            rgb.extend_from_slice(&palette[y * side + x]);
        }
    }
    let mut bytes = Vec::new();
    let mut png = png::Encoder::new(&mut bytes, SIZE as u32, SIZE as u32);
    png.set_color(png::ColorType::Rgb);
    png.set_compression(png::Compression::Fast);
    png.write_header()?.write_image_data(&rgb)?;
    Ok(format!("data:image/png;base64,{}", STANDARD.encode(bytes)))
}

#[pyfunction]
pub fn snapshots(gradients: &Bound<'_, PyList>) -> PyResult<Vec<(f32, String)>> {
    let py = gradients.py();
    if gradients.is_empty() {
        return Ok(vec![]);
    }
    let torch = py.import("torch")?;
    let chunks = PyList::empty(py);
    let mut lengths = Vec::with_capacity(gradients.len());
    // 范数由 PyTorch 在原设备批量归约，预览只取扁平视图的前 4096 项。
    let norms = torch.call_method1("_foreach_norm", (gradients,))?;
    chunks.append(torch.call_method1("stack", (norms,))?)?;
    for grad in gradients.iter() {
        let len = grad.call_method0("numel")?.extract::<usize>()?.min(LIMIT);
        lengths.push(len);
        chunks.append(
            grad.call_method1("reshape", (-1,))?
                .call_method1("narrow", (0, 0, len))?,
        )?;
    }
    // 一次读回本轮全部快照。CPU 编码期间释放 GIL，保留张量所有权。
    let packed = torch
        .call_method1("cat", (chunks,))?
        .call_method0("cpu")?
        .call_method0("numpy")?;
    let array: PyReadonlyArray1<'_, f32> = packed.extract()?;
    let data = array.as_slice()?;
    py.detach(|| {
        let mut offset = lengths.len();
        let mut result = Vec::with_capacity(lengths.len());
        for (i, len) in lengths.iter().enumerate() {
            let image = heatmap(&data[offset..offset + len])
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            offset += len;
            result.push((data[i], image));
        }
        Ok(result)
    })
}
