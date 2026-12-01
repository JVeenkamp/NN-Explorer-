# NN-Explorer-

**NN Explorer** — an interactive, dependency-free webapp for visually exploring how different neural network architectures differ.

## Features

- **Four architectures**, switchable from the top bar:
  - **MLP** — classic feed-forward network (dense layers)
  - **CNN** — convolutional network with feature maps, pooling and flatten
  - **Autoencoder / Decoder** — encoder compressing into a bottleneck, mirrored decoder reconstructing the input
  - **RNN** — recurrent network shown unrolled over time steps
- **Tunable parameters** per architecture (layer counts, widths, kernel size, channels, bottleneck size, sequence length, activation…). The diagram, shapes and parameter counts update live.
- **Pan & zoom** canvas: drag to pan, scroll to zoom, double-click to zoom in, `Fit` button to reset.
- **Click any layer** to inspect it: shape, weight/bias breakdown, exact parameter count, and a short educational explanation of what that component does.
- Architecture overview with "what to notice" notes, including explicit CNN-vs-decoder comparisons.

## Run

No build step and no dependencies — it is plain HTML/CSS/JS:

```bash
# either just open the file
open index.html

# or serve it
python3 -m http.server 8000
# then visit http://localhost:8000
```

## Structure

```
index.html      app shell (header, controls, canvas, inspector)
css/style.css   dark theme styling
js/model.js     architecture builders: layers, tensor shapes, parameter counts, explanations
js/render.js    SVG renderer: layouts, pan/zoom, selection
js/main.js      UI wiring: architecture tabs, parameter controls, inspector panel
```
