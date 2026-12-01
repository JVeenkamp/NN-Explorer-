window.NNModel = (() => {
  const ACTIVATION_INFO = {
    relu: "ReLU — f(x) = max(0, x): fast and sparse, but neurons can 'die' if they always output 0.",
    tanh: "Tanh — outputs in [-1, 1] and is zero-centered; still saturates for large |x|.",
    sigmoid: "Sigmoid — outputs in (0, 1); saturates easily, so it is mostly used at the output for probabilities.",
    gelu: "GELU — a smooth approximation of ReLU, popular in modern Transformer blocks.",
    linear: "Linear — no activation, f(x) = x; typical for regression outputs.",
  };

  const fmt = (n) => n.toLocaleString("en-US");
  const shapeStr = (s) => "[" + s.join(" × ") + "]";
  const denseParams = (inF, outF) => (inF + 1) * outF;
  const convParams = (k, inCh, outCh) => (k * k * inCh + 1) * outCh;
  const rnnParams = (inF, hidden) => (inF + hidden + 1) * hidden;

  function layer(partial) {
    return Object.assign(
      { id: "", kind: "dense", title: "", shape: [], params: 0, detail: "", rows: [], side: "" },
      partial
    );
  }

  function chainLinks(ids, labels) {
    const links = [];
    for (let i = 0; i < ids.length - 1; i++) {
      links.push({ from: ids[i], to: ids[i + 1], label: labels && labels[i] ? labels[i] : "" });
    }
    return links;
  }

  function finish(archKey, layout, description, notes, layers, links) {
    const totalParams = layers.reduce((s, l) => s + l.params, 0);
    return { archKey, layout, description, notes, layers, links, totalParams };
  }

  function buildMLP(p) {
    const layers = [];
    const ids = [];
    layers.push(layer({
      id: "input", kind: "input", title: "Input", shape: [p.inputDim], params: 0,
      detail: "The raw feature vector fed into the network — " + p.inputDim + " numbers (e.g. pixels, measurements, embeddings).",
      rows: [["Shape", shapeStr([p.inputDim])], ["Trainable params", "0"]],
    }));
    ids.push("input");
    let inF = p.inputDim;
    for (let i = 0; i < p.hiddenLayers; i++) {
      const outF = p.hiddenSize;
      layers.push(layer({
        id: "h" + i, kind: "dense", title: "Dense " + (i + 1), shape: [outF], params: denseParams(inF, outF),
        detail: "Fully-connected layer: each of the " + inF + " inputs connects to every one of the " + outF + " neurons, followed by " + p.activation.toUpperCase() + ".",
        rows: [
          ["Shape", shapeStr([outF])],
          ["Weights", inF + " × " + outF + " = " + fmt(inF * outF)],
          ["Biases", String(outF)],
          ["Trainable params", fmt(denseParams(inF, outF))],
          ["Activation", ACTIVATION_INFO[p.activation]],
        ],
      }));
      ids.push("h" + i);
      inF = outF;
    }
    layers.push(layer({
      id: "output", kind: "output", title: "Output", shape: [p.outputDim], params: denseParams(inF, p.outputDim),
      detail: "Final layer producing " + p.outputDim + " value(s) — e.g. class scores (with softmax) or a regression target.",
      rows: [
        ["Shape", shapeStr([p.outputDim])],
        ["Trainable params", fmt(denseParams(inF, p.outputDim))],
        ["Typical activation", "softmax for classes, linear for regression"],
      ],
    }));
    ids.push("output");
    return finish(
      "mlp", "columns",
      "A multilayer perceptron (MLP) is the simplest neural network: information flows in one direction, from the input through one or more fully-connected hidden layers to the output. Every neuron is connected to every neuron of the next layer.",
      [
        "Each connection has its own weight — that is why parameter counts grow quickly with layer width.",
        "More hidden layers let the network build increasingly abstract, hierarchical features.",
        "Compare with CNN: dense layers ignore spatial structure, so images are usually flattened or processed by convolutions first.",
      ],
      layers, chainLinks(ids)
    );
  }

  function buildCNN(p) {
    const S = p.inputSize, C = p.inChannels, ch = p.channels, k = p.kernel;
    const layers = [];
    const links = [];
    let h = S, w = S, c = C;
    layers.push(layer({
      id: "input", kind: "input", title: "Input image", shape: [S, S, C], params: 0,
      detail: S + "×" + S + " " + (C === 1 ? "grayscale" : "RGB") + " image. Each pixel is a number (or " + C + " numbers for RGB).",
      rows: [["Shape", shapeStr([S, S, C])], ["Trainable params", "0"]],
    }));
    let prevId = "input";
    for (let b = 0; b < p.convBlocks; b++) {
      const convId = "conv" + b;
      layers.push(layer({
        id: convId, kind: "conv", title: "Conv block " + (b + 1), shape: [h, w, ch], params: convParams(k, c, ch),
        detail: "Slides " + ch + " filters of " + k + "×" + k + " over the " + c + "-channel input (stride 1, 'same' padding), producing " + ch + " feature maps of " + h + "×" + w + ". Early filters detect edges and colors; deeper filters detect textures and object parts.",
        rows: [
          ["Shape (feature maps)", shapeStr([h, w, ch])],
          ["Filters", ch + " × " + k + "×" + k + "×" + c],
          ["Trainable params", fmt(convParams(k, c, ch))],
          ["Activation", ACTIVATION_INFO[p.activation]],
        ],
      }));
      links.push({ from: prevId, to: convId, label: "Conv2D " + k + "×" + k });
      prevId = convId;
      if (p.pool) {
        const ph = Math.ceil(h / 2), pw = Math.ceil(w / 2);
        layers.push(layer({
          id: "pool" + b, kind: "pool", title: "MaxPool " + (b + 1), shape: [ph, pw, ch], params: 0,
          detail: "2×2 max pooling with stride 2: keeps only the strongest response in each 2×2 window. Spatial size halves, channels stay the same, and there are no parameters — it adds translation invariance and grows the receptive field of later layers.",
          rows: [["Shape", shapeStr([ph, pw, ch])], ["Trainable params", "0"]],
        }));
        links.push({ from: convId, to: "pool" + b, label: "MaxPool 2×2 + " + p.activation.toUpperCase() });
        prevId = "pool" + b;
        h = ph; w = pw;
      }
      c = ch;
    }
    const flat = h * w * c;
    layers.push(layer({
      id: "flatten", kind: "flatten", title: "Flatten", shape: [flat], params: 0,
      detail: "Reshapes the " + h + "×" + w + "×" + c + " feature maps into one long vector of " + fmt(flat) + " numbers so a Dense layer can consume them.",
      rows: [["Shape", shapeStr([flat])], ["Trainable params", "0"]],
    }));
    links.push({ from: prevId, to: "flatten", label: "Flatten" });
    layers.push(layer({
      id: "dense", kind: "dense", title: "Dense", shape: [p.denseSize], params: denseParams(flat, p.denseSize),
      detail: "A fully-connected layer on top of the flattened features, combining all detected patterns into a final representation.",
      rows: [
        ["Shape", shapeStr([p.denseSize])],
        ["Trainable params", fmt(denseParams(flat, p.denseSize))],
        ["Activation", ACTIVATION_INFO[p.activation]],
      ],
    }));
    links.push({ from: "flatten", to: "dense", label: "Dense" });
    layers.push(layer({
      id: "output", kind: "output", title: "Output", shape: [p.classes], params: denseParams(p.denseSize, p.classes),
      detail: p.classes + " class scores, typically passed through softmax to get probabilities.",
      rows: [
        ["Shape", shapeStr([p.classes])],
        ["Trainable params", fmt(denseParams(p.denseSize, p.classes))],
        ["Typical activation", "softmax"],
      ],
    }));
    links.push({ from: "dense", to: "output", label: "Dense" });
    return finish(
      "cnn", "maps",
      "A convolutional neural network (CNN) processes images as grids instead of flat vectors. Convolutional filters slide over the image and detect local patterns; pooling shrinks the maps. Because each filter is reused at every position, CNNs need far fewer parameters than an equivalent MLP.",
      [
        "Convolution shares weights across space: the same " + k + "×" + k + " filter is applied everywhere — this is what makes CNNs efficient for images.",
        "Each pooling step halves the spatial size, so deeper layers 'see' larger regions of the original image (receptive field).",
        "Compare with the Autoencoder/Decoder: a CNN typically shrinks spatial information; a decoder expands a compact code back to full size.",
      ],
      layers, links
    );
  }

  function buildAutoencoder(p) {
    const n = p.encLayers;
    const dims = [p.inputDim];
    const ratio = Math.pow(Math.max(1, p.bottleneck) / p.inputDim, 1 / n);
    for (let i = 1; i <= n; i++) {
      dims.push(Math.max(p.bottleneck, Math.round(p.inputDim * Math.pow(ratio, i))));
    }
    const layers = [];
    const ids = [];
    layers.push(layer({
      id: "input", kind: "input", title: "Input", shape: [p.inputDim], params: 0, side: "encoder",
      detail: "The original data — " + p.inputDim + " numbers. The autoencoder's job is to reconstruct exactly this vector at the end.",
      rows: [["Shape", shapeStr([p.inputDim])], ["Trainable params", "0"]],
    }));
    ids.push("input");
    for (let i = 0; i < n; i++) {
      const inF = dims[i], outF = dims[i + 1];
      layers.push(layer({
        id: "enc" + i, kind: "dense", title: "Encoder " + (i + 1), shape: [outF], params: denseParams(inF, outF), side: "encoder",
        detail: "Encoder layer compressing " + inF + " values into " + outF + ". Stacked encoder layers learn an increasingly compact representation.",
        rows: [
          ["Shape", shapeStr([outF])],
          ["Trainable params", fmt(denseParams(inF, outF))],
          ["Activation", ACTIVATION_INFO[p.activation]],
        ],
      }));
      ids.push("enc" + i);
    }
    const bn = dims[n];
    layers.push(layer({
      id: "bottleneck", kind: "bottleneck", title: "Bottleneck (latent code)", shape: [bn], params: 0,
      detail: "The compressed 'latent' representation — only " + bn + " numbers for a " + p.inputDim + "-dimensional input. Everything the network knows about the input must fit through here. This is also the starting point of the decoder.",
      rows: [["Shape", shapeStr([bn])], ["Trainable params", "0"], ["Compression", p.inputDim + " → " + bn + " (" + (Math.round((1 - bn / p.inputDim) * 100)) + "% smaller)"]],
    }));
    ids.push("bottleneck");
    for (let i = n - 1; i >= 0; i--) {
      const inF = dims[i + 1], outF = dims[i];
      layers.push(layer({
        id: "dec" + i, kind: "dense", title: "Decoder " + (n - i), shape: [outF], params: denseParams(inF, outF), side: "decoder",
        detail: "Decoder layer expanding " + inF + " values back to " + outF + ", mirroring the encoder. The decoder learns to reconstruct the original input from the small latent code.",
        rows: [
          ["Shape", shapeStr([outF])],
          ["Trainable params", fmt(denseParams(inF, outF))],
          ["Activation", ACTIVATION_INFO[p.activation]],
        ],
      }));
      ids.push("dec" + i);
    }
    layers.push(layer({
      id: "output", kind: "output", title: "Reconstruction", shape: [p.inputDim], params: denseParams(dims[0], p.inputDim), side: "decoder",
      detail: "The reconstructed output, with the same shape as the input. Training minimizes the difference (e.g. MSE) between input and reconstruction.",
      rows: [
        ["Shape", shapeStr([p.inputDim])],
        ["Trainable params", fmt(denseParams(dims[0], p.inputDim))],
        ["Typical activation", "linear or sigmoid (matching input range)"],
      ],
    }));
    ids.push("output");
    return finish(
      "autoencoder", "columns",
      "An autoencoder has two mirrored halves: an encoder that compresses the input into a small bottleneck (the latent code), and a decoder that expands it back to the original size. It learns by reconstructing its own input — useful for compression, denoising and representation learning.",
      [
        "The encoder shrinks the representation step by step until the bottleneck.",
        "The decoder (orange) mirrors the encoder and grows the representation back to the input size.",
        "Compare with CNN: here information is compressed and re-expanded as a flat vector; in a CNN it is compressed spatially while keeping grid structure.",
      ],
      layers, chainLinks(ids)
    );
  }

  function buildRNN(p) {
    const T = p.seqLen, layers = [], links = [];
    const rows = p.rnnLayers;
    layers.push(layer({
      id: "input", kind: "input", title: "Inputs x₁…x" + T, shape: [T, p.inputDim], params: 0,
      detail: "A sequence of " + T + " input vectors, each with " + p.inputDim + " features — one per time step (e.g. words, sensor readings, audio frames).",
      rows: [["Shape", shapeStr([T, p.inputDim])], ["Trainable params", "0"]],
    }));
    const cellId = (l, t) => "cell-" + l + "-" + t;
    for (let l = 0; l < rows; l++) {
      const inF = l === 0 ? p.inputDim : p.hiddenSize;
      for (let t = 0; t < T; t++) {
        layers.push(layer({
          id: cellId(l, t), kind: "rnn", title: "RNN cell t=" + (t + 1), shape: [p.hiddenSize], params: rnnParams(inF, p.hiddenSize),
          detail: "At time step " + (t + 1) + " the cell combines the current input x" + (t + 1) + " with the previous hidden state h" + t + " to produce a new hidden state h" + (t + 1) + ". The same weights are reused at every time step (weight sharing).",
          rows: [
            ["Hidden state shape", shapeStr([p.hiddenSize])],
            ["Trainable params (shared over time)", fmt(rnnParams(inF, p.hiddenSize))],
            ["Recurrence", "h" + (t + 1) + " = tanh(W·x" + (t + 1) + " + U·h" + t + " + b)"],
          ],
        }));
      }
    }
    layers.push(layer({
      id: "output", kind: "output", title: "Outputs y₁…y" + T, shape: [T, p.hiddenSize], params: 0,
      detail: "A prediction per time step (e.g. next word, sentiment at each frame). Often only the last output is used.",
      rows: [["Shape", shapeStr([T, p.hiddenSize])], ["Trainable params", "0"]],
    }));
    links.push({ from: "input", to: cellId(0, 0), label: "x₁" });
    for (let l = 0; l < rows; l++) {
      for (let t = 0; t < T; t++) {
        if (t > 0) links.push({ from: cellId(l, t - 1), to: cellId(l, t), label: "h" + t });
        if (l > 0) links.push({ from: cellId(l - 1, t), to: cellId(l, t), label: "" });
      }
    }
    links.push({ from: cellId(rows - 1, T - 1), to: "output", label: "y" + T });
    return finish(
      "rnn", "unrolled",
      "A recurrent neural network (RNN) processes sequences step by step. The same cell is applied at every time step and passes a hidden state along, which acts as a 'memory' of what it has seen so far. Unrolling the recurrence makes the flow of information explicit.",
      [
        "Weights are shared across all time steps — the cell at t=" + T + " has exactly the same parameters as the one at t=1.",
        "The hidden state h(t) carries information from earlier steps; that is what makes the network 'recurrent'.",
        "Compare with MLP/CNN: those process a fixed-size input in one shot; an RNN handles variable-length sequences.",
      ],
      layers, links
    );
  }

  return { buildMLP, buildCNN, buildAutoencoder, buildRNN, shapeStr, fmt, ACTIVATION_INFO };
})();
