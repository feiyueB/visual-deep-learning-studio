use pyo3::{exceptions::PyValueError, prelude::*};

/// 第 0 个槽位是模型输入。构建一次执行计划，反复用于训练与评估。
#[pyclass(frozen)]
pub struct ExecutionPlan {
    steps: Vec<(Py<PyAny>, Vec<usize>)>,
    readers: Vec<usize>,
    output: usize,
}

#[pymethods]
impl ExecutionPlan {
    #[new]
    fn new(steps: Vec<(Py<PyAny>, Vec<usize>)>, output: usize) -> PyResult<Self> {
        if output > steps.len() {
            return Err(PyValueError::new_err("计算图输出不存在"));
        }
        let mut readers = vec![0; steps.len() + 1];
        readers[output] = 1;
        for (index, (_, inputs)) in steps.iter().enumerate() {
            if !(1..=2).contains(&inputs.len()) || inputs.iter().any(|&i| i > index) {
                return Err(PyValueError::new_err("节点输入或拓扑顺序无效"));
            }
            for &i in inputs {
                readers[i] += 1;
            }
        }
        Ok(Self {
            steps,
            readers,
            output,
        })
    }

    fn __call__<'py>(&self, x: Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let py = x.py();
        let mut remaining = self.readers.clone();
        let mut values = Vec::with_capacity(remaining.len());
        values.push(Some(x));
        for (op, inputs) in &self.steps {
            let first = values[inputs[0]].as_ref().unwrap();
            let result = if inputs.len() == 1 {
                op.bind(py).call1((first,))?
            } else {
                op.bind(py)
                    .call1((first, values[inputs[1]].as_ref().unwrap()))?
            };
            // 最后一个消费者完成后立即解除引用。反向传播所需张量仍由 PyTorch 自行保留。
            for &i in inputs {
                remaining[i] -= 1;
                if remaining[i] == 0 {
                    values[i] = None;
                }
            }
            values.push((remaining[values.len()] != 0).then_some(result));
        }
        Ok(values[self.output].take().unwrap())
    }
}
