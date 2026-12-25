# Third-party notices / 第三方声明

The MIT license in the root applies to the project's original work. Third-party works retain their own licenses.

## Data, fonts and artwork

- R. A. Fisher, [Iris](https://doi.org/10.24432/C56C76), 1936, and E. Alpaydin & C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), 1998. UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV and grayscale PNG are adapted from scikit-learn samples. See the README in the samples folder for changes.
- [WenQuanYi Micro Hei](https://sourceforge.net/projects/wqy/files/wqy-microhei/) is subsetted and converted to WOFF2. The font is distributed under Apache-2.0. Copyright notices and the full license are in the fonts folder.
- [Lucide](https://lucide.dev/license) supplies interface icons. Its distribution includes ISC and upstream artwork notices. The studio mark belongs to this project.

## Software

- UI dependencies include [React](https://github.com/facebook/react), [React Flow](https://github.com/xyflow/xyflow), Lucide and D3. The frontend lockfile records exact versions.
- Server dependencies include [FastAPI](https://github.com/fastapi/fastapi), Uvicorn, Pydantic, NumPy, Pillow and [PyTorch](https://github.com/pytorch/pytorch). The portable build includes the [CPython Windows embeddable distribution](https://docs.python.org/3/using/windows.html#the-embeddable-package) with a customized module search path.
- The Rust extension uses [PyO3](https://github.com/PyO3/pyo3), rust-numpy, csv, png and base64. See Cargo.lock for the dependency graph.
- Windows archives include frontend and Rust dependency licenses under `licenses/`, Python's `runtime/LICENSE.txt`, and wheel notices in `runtime/packages/*-dist-info/`. Font and sample credits ship in `frontend/dist/fonts/` and `frontend/dist/samples/`. NVIDIA drivers and CUDA wheels are not bundled.

## Design and educational references

- [Argus](https://github.com/ray-lea/argus) informed separation of data processing and presentation. [JetBrains IDE tool windows](https://www.jetbrains.com/help/idea/guided-tour-around-the-user-interface.html) informed the workspace layout.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) and [nanoGPT](https://github.com/karpathy/nanoGPT) are references for the teaching graphs. The examples use freshly initialized PyTorch modules and include no pretrained weights.

References do not imply sponsorship or endorsement.
