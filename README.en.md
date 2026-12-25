# Visual Deep Learning Studio

[简体中文](README.md) · [User guide (Chinese)](docs/guide.md) · [Development (Chinese)](docs/development.md)

Build a neural network by dragging layers onto a canvas. Inspect tensor shapes, run predictions and watch training unfold. Try Iris classification, handwritten digits or next-token prediction. Everything runs locally.

## Your first model in five minutes

**Windows x64** — Download `visual-deep-learning-studio-0.1.0-windows-x64.zip` from **Releases → v0.1.0** on GitHub. Extract the entire archive and double-click **Start.cmd**. Your browser opens automatically. The CPU version works offline. Have the source files instead? [Start from source](#start-from-source).

Click the gear **设置** at the top right. Under **界面语言 / Language**, choose **English** and click **Done**. Your browser remembers this choice.

1. **Load data**. Keep the default Iris model and click **Load sample iris.csv** at the bottom. Open **Data** to see four measurements for each of 150 flowers.
2. **Run the model**. Click **Run** at the top right. Look for `[150, 3]` in the output. Each flower gets a score for each of three species.
3. **Watch it learn**. Check **Train & visualize**, set the epoch count to 30 and click the green button at the top right. A new tab shows loss, training accuracy and gradient heatmaps.

| Inspect a layer | Preview the data |
| --- | --- |
| [![Linear layer settings and tensor shapes](docs/en/screenshot.png)](docs/en/screenshot.png) | [![Iris measurements and labels](docs/en/data.png)](docs/en/data.png) |
| **Check the output** | **Follow training** |
| [![Output with 150 rows and 3 scores](docs/en/run.png)](docs/en/run.png) | [![Metrics and gradient heatmaps after 30 epochs](docs/en/visualization.png)](docs/en/visualization.png) |

Each run starts with random weights. Saving a model keeps its architecture only. Keep the app local and press `Ctrl+C` in the launch window to stop it.

## Start from source

With Python 3.14 and Node.js 24 installed, run these commands in the project root. The first download depends on your connection.

```sh
python backend/setup_backend.py --no-native
npm --prefix frontend ci
python scripts/dev.py
```

Open <http://127.0.0.1:5173>. Next time, run only the last command or use `bash start.sh` in Bash.

[Contributing](CONTRIBUTING.md) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Sample sources](frontend/public/samples/README.md)
