//! 只在 Python 边界收发数组和最终结果，避免中间数据序列化。
mod gradients;
mod plan;
mod table;

use pyo3::prelude::*;

#[pymodule]
fn studio_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<plan::ExecutionPlan>()?;
    module.add_function(wrap_pyfunction!(table::read_table, module)?)?;
    module.add_function(wrap_pyfunction!(gradients::snapshots, module)?)?;
    Ok(())
}
