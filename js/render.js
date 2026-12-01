window.NNRender = (() => {
  const NS = "http://www.w3.org/2000/svg";
  const MAX_NODES = 14;
  const EDGE_NODE_LIMIT = 12;
  const NODE_SPACING = 24;
  const NODE_R = 9;

  let svg, viewport, defs, model, onSelect, selectedId = null;
  const t = { x: 0, y: 0, k: 1 };

  const el = (tag, attrs, parent) => {
    const n = document.createElementNS(NS, tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  };

  const text = (parent, x, y, str, cls) => {
    const n = el("text", { x, y, class: cls }, parent);
    n.textContent = str;
    return n;
  };

  function init(svgEl, selectCallback) {
    svg = svgEl;
    onSelect = selectCallback;
    viewport = svg.querySelector("#viewport");
    defs = el("defs", {}, svg);
    const marker = el("marker", {
      id: "arrowhead", viewBox: "0 0 10 10", refX: 9, refY: 5,
      markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse",
    }, defs);
    el("path", { d: "M 0 0 L 10 5 L 0 10 z", fill: "#3d4c6e" }, marker);
    bindPanZoom();
    svg.addEventListener("click", (e) => {
      if (e.target === svg || e.target === viewport) select(null);
    });
  }

  function applyTransform() {
    viewport.setAttribute("transform", "translate(" + t.x + " " + t.y + ") scale(" + t.k + ")");
  }

  function clientToSvg(e) {
    const pt = svg.createSVGPoint();
    pt.x = e.clientX;
    pt.y = e.clientY;
    const ctm = svg.getScreenCTM();
    if (!ctm) return { x: 0, y: 0 };
    return pt.matrixTransform(ctm.inverse());
  }

  function zoomAt(m, factor) {
    const k2 = Math.min(4, Math.max(0.15, t.k * factor));
    const ratio = k2 / t.k;
    t.x = m.x - (m.x - t.x) * ratio;
    t.y = m.y - (m.y - t.y) * ratio;
    t.k = k2;
    applyTransform();
  }

  function bindPanZoom() {
    svg.addEventListener("wheel", (e) => {
      e.preventDefault();
      zoomAt(clientToSvg(e), Math.exp(-e.deltaY * 0.0012));
    }, { passive: false });

    let dragging = false, lastX = 0, lastY = 0;
    svg.addEventListener("pointerdown", (e) => {
      if (e.target.closest(".layer")) return;
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
      svg.classList.add("panning");
      svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      t.x += e.clientX - lastX;
      t.y += e.clientY - lastY;
      lastX = e.clientX;
      lastY = e.clientY;
      applyTransform();
    });
    const stop = () => { dragging = false; svg.classList.remove("panning"); };
    svg.addEventListener("pointerup", stop);
    svg.addEventListener("pointercancel", stop);

    svg.addEventListener("dblclick", (e) => {
      if (e.target.closest(".layer")) return;
      zoomAt(clientToSvg(e), 1.6);
    });
  }

  function fit() {
    const bb = viewport.getBBox();
    const w = svg.clientWidth || 800, h = svg.clientHeight || 500;
    if (bb.width === 0 || bb.height === 0) return;
    const margin = 60;
    const k = Math.min((w - margin * 2) / bb.width, (h - margin * 2) / bb.height, 1.4);
    t.k = Math.max(0.15, k);
    t.x = (w - bb.width * t.k) / 2 - bb.x * t.k;
    t.y = (h - bb.height * t.k) / 2 - bb.y * t.k;
    applyTransform();
  }

  function zoomButton(factor) {
    const r = svg.getBoundingClientRect();
    zoomAt({ x: r.width / 2, y: r.height / 2 }, factor);
  }

  function select(id) {
    selectedId = id;
    viewport.querySelectorAll(".layer").forEach((g) => {
      g.classList.toggle("selected", g.dataset.id === id);
    });
    viewport.classList.toggle("has-selection", !!id);
    if (onSelect) onSelect(id);
  }

  function render(m) {
    model = m;
    viewport.innerHTML = "";
    const placed = layout(m);
    drawLinks(placed);
    placed.forEach((p) => drawLayer(p));
    select(selectedId && model.layers.some((l) => l.id === selectedId) ? selectedId : null);
  }

  function nodeCount(l) { return l.shape[0] || 1; }

  function layout(m) {
    if (m.layout === "unrolled") return layoutUnrolled(m);
    if (m.layout === "maps") return layoutMaps(m);
    return layoutColumns(m);
  }

  function placeLayer(l, x, y, w, h) {
    return { layer: l, x, y, w, h, nodes: null, shown: 0 };
  }

  function layoutColumns(m) {
    const margin = 80, top = 90, colW = 64, gap = 130;
    const counts = m.layers.map((l) => Math.min(nodeCount(l), MAX_NODES));
    const heights = counts.map((c) => Math.max(1, c) * NODE_SPACING);
    const maxH = Math.max.apply(null, heights);
    const placed = [];
    m.layers.forEach((l, i) => {
      const x = margin + i * (colW + gap);
      const h = heights[i];
      const y = top + (maxH - h) / 2;
      const p = placeLayer(l, x, y, colW, h);
      p.shown = counts[i];
      p.nodes = [];
      for (let j = 0; j < counts[i]; j++) {
        p.nodes.push({ x: x + colW / 2, y: y + NODE_SPACING / 2 + j * NODE_SPACING });
      }
      placed.push(p);
    });
    return placed;
  }

  function slabWidth(l) {
    if (l.shape.length === 3) {
      const spatial = Math.sqrt(l.shape[0] * l.shape[1]);
      return Math.min(150, Math.max(60, 46 + spatial * 22));
    }
    return 64;
  }

  function layoutMaps(m) {
    const top = 80, gap = 100, slabH = 110, depth = 12;
    let x = 80;
    const placed = [];
    m.layers.forEach((l) => {
      const w = l.kind === "flatten" ? 34 : slabWidth(l);
      const h = l.kind === "flatten" ? slabH : slabH;
      const p = placeLayer(l, x, top, w, h);
      if (l.kind === "dense" || l.kind === "output") {
        const c = Math.min(nodeCount(l), MAX_NODES);
        p.shown = c;
        p.nodes = [];
        for (let j = 0; j < c; j++) {
          p.nodes.push({ x: x + w / 2, y: top + h / 2 - ((c - 1) * NODE_SPACING) / 2 + j * NODE_SPACING });
        }
      }
      p.slabDepth = depth;
      placed.push(p);
      x += w + gap;
    });
    return placed;
  }

  function layoutUnrolled(m) {
    const cells = m.layers.filter((l) => l.kind === "rnn");
    const T = cells.length > 0 ? Math.max.apply(null, cells.map((c) => parseInt(c.id.split("-")[2], 10))) + 1 : 1;
    const rows = cells.length > 0 ? Math.max.apply(null, cells.map((c) => parseInt(c.id.split("-")[1], 10))) + 1 : 1;
    const cellW = 80, cellH = 54, gapX = 60, rowGap = 90, margin = 70;
    const placed = [];
    m.layers.forEach((l) => {
      if (l.kind === "rnn") {
        const parts = l.id.split("-");
        const li = parseInt(parts[1], 10), ti = parseInt(parts[2], 10);
        const x = margin + ti * (cellW + gapX);
        const y = margin + (rows - 1 - li) * (cellH + rowGap);
        placed.push(placeLayer(l, x, y, cellW, cellH));
      } else if (l.id === "input") {
        const x = margin - (cellW + gapX);
        const y = margin + (rows - 1) * (cellH + rowGap);
        placed.push(placeLayer(l, x, y, cellW, cellH));
      } else if (l.id === "output") {
        const x = margin + T * (cellW + gapX);
        const y = margin;
        placed.push(placeLayer(l, x, y, cellW, cellH));
      }
    });
    return placed;
  }

  function bboxEdge(p, towards) {
    const cx = p.x + p.w / 2, cy = p.y + p.h / 2;
    const dx = towards.x - cx, dy = towards.y - cy;
    if (dx === 0 && dy === 0) return { x: cx, y: cy };
    const sx = dx !== 0 ? (p.w / 2) / Math.abs(dx) : Infinity;
    const sy = dy !== 0 ? (p.h / 2) / Math.abs(dy) : Infinity;
    const s = Math.min(sx, sy);
    return { x: cx + dx * s, y: cy + dy * s };
  }

  function drawLinks(placed) {
    const byId = {};
    placed.forEach((p) => { byId[p.layer.id] = p; });
    const g = el("g", { class: "links" }, viewport);
    model.links.forEach((lk) => {
      const A = byId[lk.from], B = byId[lk.to];
      if (!A || !B) return;
      if (A.nodes && B.nodes && A.shown <= EDGE_NODE_LIMIT && B.shown <= EDGE_NODE_LIMIT) {
        A.nodes.forEach((a) => B.nodes.forEach((b) => {
          el("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, class: "edge" }, g);
        }));
        return;
      }
      const ac = { x: A.x + A.w / 2, y: A.y + A.h / 2 };
      const bc = { x: B.x + B.w / 2, y: B.y + B.h / 2 };
      const p1 = bboxEdge(A, bc);
      const p2 = bboxEdge(B, ac);
      el("line", { x1: p1.x, y1: p1.y, x2: p2.x, y2: p2.y, class: "link-line" }, g);
      if (lk.label) {
        text(g, (p1.x + p2.x) / 2, (p1.y + p2.y) / 2 - 7, lk.label, "link-label");
      }
    });
  }

  function drawLayer(p) {
    const l = p.layer;
    const g = el("g", { class: "layer " + l.kind + (l.side ? " " + l.side : ""), "data-id": l.id, transform: "translate(" + p.x + " " + p.y + ")" }, viewport);
    g.addEventListener("click", (e) => {
      e.stopPropagation();
      select(l.id);
    });

    if (p.nodes) {
      p.nodes.forEach((n) => {
        el("circle", { cx: n.x - p.x, cy: n.y - p.y, r: NODE_R, class: "node" }, g);
      });
      if (nodeCount(l) > p.shown) {
        text(g, p.w / 2, p.h + 4 + NODE_SPACING / 2, "+" + (nodeCount(l) - p.shown) + " more", "layer-shape");
      }
    } else if (l.kind === "conv" || l.kind === "pool" || (l.kind === "input" && l.shape.length === 3)) {
      const d = p.slabDepth || 12;
      for (let i = 2; i >= 0; i--) {
        el("rect", { x: i * d / 2, y: -i * d / 2, width: p.w, height: p.h, rx: 6, class: "slab-face" }, g);
      }
      text(g, p.w / 2, p.h / 2 + 4, l.shape[2] + " maps", "cell-label");
    } else if (l.kind === "flatten") {
      el("rect", { x: 0, y: 0, width: p.w, height: p.h, rx: 6, class: "slab-face" }, g);
    } else if (l.kind === "rnn") {
      el("rect", { x: 0, y: 0, width: p.w, height: p.h, rx: 10, class: "cell-box" }, g);
      text(g, p.w / 2, p.h / 2 + 4, "RNN", "cell-label");
    } else {
      el("rect", { x: 0, y: 0, width: p.w, height: p.h, rx: 10, class: "cell-box" }, g);
      text(g, p.w / 2, p.h / 2 + 4, l.kind === "input" ? "x" : "y", "cell-label");
    }

    text(g, p.w / 2, -14, l.title, "layer-label");
    text(g, p.w / 2, p.h + 20, window.NNModel.shapeStr(l.shape), "layer-shape");
  }

  return { init, render, fit, zoomIn: () => zoomButton(1.3), zoomOut: () => zoomButton(1 / 1.3), select };
})();
