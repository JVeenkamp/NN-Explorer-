(() => {
  const ARCHS = [
    {
      key: "mlp", name: "MLP", fullName: "MLP (feed-forward)",
      build: (p) => window.NNModel.buildMLP(p),
      controls: [
        { key: "inputDim", label: "Input features", type: "range", min: 2, max: 64, step: 1, def: 16 },
        { key: "hiddenLayers", label: "Hidden layers", type: "range", min: 1, max: 5, step: 1, def: 3 },
        { key: "hiddenSize", label: "Neurons per hidden layer", type: "range", min: 2, max: 48, step: 1, def: 16 },
        { key: "outputDim", label: "Output units", type: "range", min: 1, max: 10, step: 1, def: 4 },
        { key: "activation", label: "Activation", type: "select", options: ["relu", "tanh", "sigmoid", "gelu"], def: "relu" },
      ],
    },
    {
      key: "cnn", name: "CNN", fullName: "Convolutional NN",
      build: (p) => window.NNModel.buildCNN(p),
      controls: [
        { key: "inputSize", label: "Input image size (px)", type: "range", min: 16, max: 64, step: 4, def: 32 },
        { key: "inChannels", label: "Input channels", type: "select", options: [{ v: 1, label: "1 (grayscale)" }, { v: 3, label: "3 (RGB)" }], def: 1 },
        { key: "convBlocks", label: "Conv blocks", type: "range", min: 1, max: 4, step: 1, def: 3 },
        { key: "channels", label: "Filters per conv", type: "range", min: 8, max: 128, step: 8, def: 32 },
        { key: "kernel", label: "Kernel size", type: "select", options: [3, 5, 7], def: 3 },
        { key: "pool", label: "Max pooling after each conv", type: "checkbox", def: true },
        { key: "denseSize", label: "Dense layer size", type: "range", min: 8, max: 256, step: 8, def: 64 },
        { key: "classes", label: "Output classes", type: "range", min: 2, max: 20, step: 1, def: 10 },
        { key: "activation", label: "Activation", type: "select", options: ["relu", "tanh", "gelu"], def: "relu" },
      ],
    },
    {
      key: "autoencoder", name: "Autoencoder / Decoder", fullName: "Autoencoder with decoder",
      build: (p) => window.NNModel.buildAutoencoder(p),
      controls: [
        { key: "inputDim", label: "Input dimension", type: "range", min: 16, max: 256, step: 8, def: 64 },
        { key: "encLayers", label: "Encoder layers", type: "range", min: 1, max: 4, step: 1, def: 3 },
        { key: "bottleneck", label: "Bottleneck (latent) size", type: "range", min: 2, max: 64, step: 1, def: 8 },
        { key: "activation", label: "Activation", type: "select", options: ["relu", "tanh", "sigmoid"], def: "relu" },
      ],
    },
    {
      key: "rnn", name: "RNN (unrolled)", fullName: "Recurrent NN, unrolled",
      build: (p) => window.NNModel.buildRNN(p),
      controls: [
        { key: "seqLen", label: "Sequence length", type: "range", min: 3, max: 10, step: 1, def: 6 },
        { key: "inputDim", label: "Input features per step", type: "range", min: 2, max: 16, step: 1, def: 8 },
        { key: "hiddenSize", label: "Hidden state size", type: "range", min: 4, max: 64, step: 2, def: 24 },
        { key: "rnnLayers", label: "Stacked RNN layers", type: "range", min: 1, max: 2, step: 1, def: 1 },
      ],
    },
  ];

  const state = { arch: ARCHS[0], params: {}, selectedId: null, model: null };

  const $ = (sel) => document.querySelector(sel);

  function defaultParams(arch) {
    const p = {};
    arch.controls.forEach((c) => { p[c.key] = c.def; });
    return p;
  }

  function currentArch() { return state.arch; }

  function buildTabs() {
    const nav = $("#arch-tabs");
    nav.innerHTML = "";
    ARCHS.forEach((a) => {
      const b = document.createElement("button");
      b.textContent = a.name;
      b.title = a.fullName;
      b.dataset.arch = a.key;
      if (a.key === state.arch.key) b.classList.add("active");
      b.addEventListener("click", () => {
        state.arch = a;
        state.params = defaultParams(a);
        state.selectedId = null;
        buildTabs();
        buildControls();
        rebuild(true);
      });
      nav.appendChild(b);
    });
  }

  function readControl(c, input) {
    if (c.type === "checkbox") return input.checked;
    if (c.type === "select") return parseInt(input.value, 10);
    if (c.type === "range") return parseInt(input.value, 10);
    return input.value;
  }

  function buildControls() {
    const list = $("#control-list");
    list.innerHTML = "";
    state.arch.controls.forEach((c) => {
      const wrap = document.createElement("div");
      wrap.className = "control";
      const label = document.createElement("label");
      label.textContent = c.label;
      wrap.appendChild(label);

      let input;
      if (c.type === "range") {
        input = document.createElement("input");
        input.type = "range";
        input.min = c.min; input.max = c.max; input.step = c.step;
        input.value = state.params[c.key];
        const val = document.createElement("span");
        val.className = "value";
        val.textContent = state.params[c.key];
        label.appendChild(val);
        input.addEventListener("input", () => {
          val.textContent = input.value;
          state.params[c.key] = parseInt(input.value, 10);
          onParamsChanged(c.key);
        });
      } else if (c.type === "checkbox") {
        input = document.createElement("input");
        input.type = "checkbox";
        input.checked = !!state.params[c.key];
        input.addEventListener("change", () => {
          state.params[c.key] = input.checked;
          onParamsChanged(c.key);
        });
      } else if (c.type === "select") {
        input = document.createElement("select");
        c.options.forEach((o) => {
          const opt = document.createElement("option");
          if (typeof o === "object") { opt.value = o.v; opt.textContent = o.label; }
          else { opt.value = o; opt.textContent = String(o); }
          if (String(state.params[c.key]) === String(opt.value)) opt.selected = true;
          input.appendChild(opt);
        });
        input.addEventListener("change", () => {
          state.params[c.key] = readControl(c, input);
          onParamsChanged(c.key);
        });
      }
      wrap.appendChild(input);
      list.appendChild(wrap);
    });
  }

  function onParamsChanged(changedKey) {
    const a = state.arch;
    if (a.key === "autoencoder") {
      if (changedKey === "inputDim" && state.params.bottleneck > Math.floor(state.params.inputDim / 2)) {
        state.params.bottleneck = Math.max(2, Math.floor(state.params.inputDim / 2));
        buildControls();
      }
      const bn = document.querySelectorAll("#control-list .control");
      bn.forEach((w) => {
        const label = w.querySelector("label");
        if (label && label.textContent.indexOf("Bottleneck") === 0) {
          const range = w.querySelector("input[type=range]");
          if (range) { range.max = Math.max(2, Math.floor(state.params.inputDim / 2)); range.value = state.params.bottleneck; }
          const val = w.querySelector(".value");
          if (val) val.textContent = state.params.bottleneck;
        }
      });
    }
    rebuild(false);
  }

  function rebuild(fitView) {
    state.model = state.arch.build(state.params);
    window.NNRender.render(state.model);
    $("#stat-layers").textContent = state.model.layers.length;
    $("#stat-params").textContent = window.NNModel.fmt(state.model.totalParams);
    renderInspector();
    if (fitView) window.NNRender.fit();
  }

  function renderInspector() {
    const m = state.model;
    const body = $("#inspector-body");
    const title = $("#inspector-title");
    const sel = m.layers.find((l) => l.id === state.selectedId);
    if (!sel) {
      title.textContent = "Overview — " + state.arch.fullName;
      let html = "<p class='arch-desc'>" + m.description + "</p>";
      html += "<ul class='notes'>" + m.notes.map((n) => "<li>" + n + "</li>").join("") + "</ul>";
      html += "<ul class='layer-list'>";
      m.layers.forEach((l) => {
        html += "<li data-layer='" + l.id + "'>" + l.title +
          "<span class='l-shape'>" + window.NNModel.shapeStr(l.shape) + "</span></li>";
      });
      html += "</ul>";
      body.innerHTML = html;
      body.querySelectorAll(".layer-list li").forEach((li) => {
        li.addEventListener("click", () => {
          state.selectedId = li.dataset.layer;
          window.NNRender.select(state.selectedId);
          renderInspector();
        });
      });
      return;
    }
    title.textContent = sel.title;
    const badgeCls = sel.side ? "kind-badge " + sel.side : "kind-badge";
    let html = "<h3>" + sel.title + "</h3>";
    html += "<span class='" + badgeCls + "'>" + sel.kind + (sel.side ? " · " + sel.side : "") + "</span>";
    html += "<p class='shape-line'>shape " + window.NNModel.shapeStr(sel.shape) + " · " +
      window.NNModel.fmt(sel.params) + " params</p>";
    if (sel.rows.length) {
      html += "<table>" + sel.rows.map((r) => "<tr><td>" + r[0] + "</td><td>" + r[1] + "</td></tr>").join("") + "</table>";
    }
    html += "<p class='detail'>" + sel.detail + "</p>";
    html += "<p style='margin-top:12px'><a href='#' id='back-to-overview' style='color:var(--accent)'>← Back to overview</a></p>";
    body.innerHTML = html;
    $("#back-to-overview").addEventListener("click", (e) => {
      e.preventDefault();
      state.selectedId = null;
      window.NNRender.select(null);
      renderInspector();
    });
  }

  function init() {
    state.params = defaultParams(state.arch);
    window.NNRender.init($("#canvas"), (id) => {
      state.selectedId = id;
      renderInspector();
    });
    buildTabs();
    buildControls();
    rebuild(true);
    $("#zoom-in").addEventListener("click", () => window.NNRender.zoomIn());
    $("#zoom-out").addEventListener("click", () => window.NNRender.zoomOut());
    $("#zoom-fit").addEventListener("click", () => window.NNRender.fit());
    window.addEventListener("resize", () => window.NNRender.fit());
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
