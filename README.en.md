# Visual Deep Learning Studio

[简体中文](README.md) · [Contributing](CONTRIBUTING.md) · [License](LICENSE)

Connect layers on a canvas, inspect tensor shapes, then run a real PyTorch model. Follow loss, accuracy and gradient heatmaps during training. The interface and detailed guides are currently in Chinese.

![Model editor](docs/screenshot.png)

## Windows x64

Extract the entire Windows archive to a writable folder and double-click **Start.cmd**. The CPU build runs offline. For optional NVIDIA support, close the app and run **Enable-CUDA.cmd** online. Stop the server with Ctrl+C. Personal data stays in `%LOCALAPPDATA%\VisualDeepLearningStudio\data`.

## Development

Use 64-bit Python 3.14 and Node.js 24. Rust is optional.

```sh
python backend/setup_backend.py
npm --prefix frontend ci
python scripts/dev.py
```

Open <http://127.0.0.1:5173>. Load the Iris sample in the bottom panel, select the training checkbox and press Ctrl+Enter. Metrics reflect the training set. Saving a graph saves its structure only.

The service is designed for local use and has no authentication. See [security notes](SECURITY.md), [third-party notices](THIRD_PARTY_NOTICES.md) and the [MIT license](LICENSE).
