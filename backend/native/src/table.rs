use csv::{ReaderBuilder, StringRecord};
use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

#[derive(Default)]
struct Table {
    header: Option<Vec<String>>,
    values: Vec<f32>,
    labels: Option<Vec<String>>,
    width: usize,
}

fn number(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok().filter(|n| n.is_finite())
}

// 复用一个记录缓冲。遇到特殊方言或非法输入时，交给兼容路径提供原有的中文诊断。
fn parse(
    bytes: &[u8],
    delimiter: u8,
    mode: &str,
    expected: usize,
    limits: (usize, usize, usize),
) -> Option<Table> {
    let (max_rows, max_cols, max_values) = limits;
    let mut reader = ReaderBuilder::new()
        .has_headers(false)
        .flexible(true)
        .delimiter(delimiter)
        .from_reader(bytes);
    let mut record = StringRecord::new();
    let mut table = Table::default();
    let mut width = 0;
    let mut rows = 0;
    let mut last = Vec::new();
    while reader.read_record(&mut record).ok()? {
        if record.iter().all(|s| s.trim().is_empty()) {
            continue;
        }
        if width == 0 {
            width = record.len();
            if width > max_cols {
                return None;
            }
            if !record.iter().all(|s| number(s).is_some()) {
                // Python 还支持带下划线、非 ASCII 数字的浮点字面量。
                if record
                    .iter()
                    .all(|s| !s.is_ascii() || number(&s.replace('_', "")).is_some())
                {
                    return None;
                }
                table.header = Some(record.iter().map(|s| s.trim().to_owned()).collect());
                continue;
            }
        }
        rows += 1;
        if record.len() != width || rows > max_rows {
            return None;
        }
        let tail = record.get(width - 1)?;
        if rows == 1 {
            let label = mode == "last"
                || (mode == "auto"
                    && (expected == width - 1 && expected > 0 || number(tail).is_none()));
            table.width = width - usize::from(label);
            if table.width == 0 {
                return None;
            }
            table.values.reserve((bytes.len() / 4).min(max_values));
        }
        if rows * table.width > max_values {
            return None;
        }
        for field in record.iter().take(table.width) {
            table.values.push(number(field)? as f32);
        }
        if table.width < width {
            last.push(tail.trim().to_owned());
        }
    }
    if rows == 0 {
        return None;
    }
    if !last.is_empty() {
        table.labels = Some(last);
    }
    Some(table)
}

type Parsed<'py> = (
    Bound<'py, PyArray1<f32>>,
    usize,
    Option<Vec<String>>,
    Option<Vec<String>>,
);

#[pyfunction]
pub fn read_table<'py>(
    py: Python<'py>,
    bytes: &[u8],
    delimiter: u8,
    mode: &str,
    expected: usize,
    limits: (usize, usize, usize),
) -> Option<Parsed<'py>> {
    let table = py.detach(|| parse(bytes, delimiter, mode, expected, limits))?;
    // NumPy 接管 Vec 的内存，避免再复制整个特征矩阵。
    Some((
        table.values.into_pyarray(py),
        table.width,
        table.header,
        table.labels,
    ))
}
