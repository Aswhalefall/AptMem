(() => {
  const { methods, scenes } = window.APTMEM_EVIDENCE;
  const byId = Object.fromEntries(methods.map((m) => [m.id, m]));
  const $ = (id) => document.getElementById(id);
  const svg = $("efficiency-chart"),
    NS = "http://www.w3.org/2000/svg";
  const add = (tag, attrs, text, parent = svg) => {
    const n = document.createElementNS(NS, tag);
    Object.entries(attrs).forEach(([k, v]) => n.setAttribute(k, v));
    if (text !== undefined) n.textContent = text;
    parent.appendChild(n);
    return n;
  };
  const x = (v) => 75 + ((v - 65) / 105) * 685,
    y = (v) => 375 - ((v - 73) / 6.3) * 325;
  [74, 75, 76, 77, 78, 79].forEach((v) => {
    add("line", { x1: 75, x2: 760, y1: y(v), y2: y(v), class: "plot-grid" });
    add(
      "text",
      { x: 60, y: y(v) + 5, "text-anchor": "end", class: "plot-tick" },
      v,
    );
  });
  [80, 100, 120, 140, 160].forEach((v) => {
    add(
      "text",
      { x: x(v), y: 403, "text-anchor": "middle", class: "plot-tick" },
      v,
    );
  });
  add(
    "text",
    { x: 75, y: 28, class: "plot-axis" },
    "WBench Overall · higher is better",
  );
  add(
    "text",
    { x: 420, y: 438, "text-anchor": "middle", class: "plot-axis" },
    "Peak GPU memory (GiB) · lower is better",
  );
  add("line", { x1: 75, x2: 760, y1: 375, y2: 375, class: "plot-grid" });
  const full = byId.native_full;
  add("line", {
    x1: 75,
    x2: 760,
    y1: y(full.score),
    y2: y(full.score),
    class: "full-reference",
  });
  add(
    "text",
    {
      x: 520,
      y: y(full.score) - 10,
      "text-anchor": "middle",
      class: "reference-label",
    },
    "Full KV quality",
  );
  // Outer area is pi * 12² * (seconds / 120)³. Radius includes half the stroke.
  const labels = {
    native_full: [153, 79.05, "middle"],
    fifo: [88, 73.7, "start"],
    attention_sink: [86, 75.82, "start"],
    worldkv: [128, 76.02, "start"],
    relax: [157, 77.5, "middle"],
    deep_sink: [89, 77.52, "start"],
    deep_forcing: [90, 76.94, "start"],
    ngsafe: [99, 78.85, "start"],
  };
  const bubbles = {};
  methods.forEach((m) => {
    const g = add("g", { "data-method": m.id, class: "bubble-group" });
    bubbles[m.id] = g;
    const outer = 12 * Math.pow(m.latency_s / 120, 1.5),
      stroke = m.id === "ngsafe" ? 3 : 1.5;
    const [lx, ly, anchor] = labels[m.id];
    add(
      "line",
      {
        x1: x(m.peak_gpu_gib),
        y1: y(m.score),
        x2: x(lx),
        y2: y(ly),
        stroke: m.color,
        "stroke-width": 1,
        "stroke-opacity": 0.55,
      },
      undefined,
      g,
    );
    add(
      "circle",
      {
        cx: x(m.peak_gpu_gib),
        cy: y(m.score),
        r: outer - stroke / 2,
        fill: m.color,
        stroke: m.color,
        "fill-opacity": m.id === "ngsafe" ? 1 : 0.8,
        "stroke-width": stroke,
        tabindex: 0,
        role: "button",
        "aria-label": `${m.name}: ${m.score.toFixed(2)} Overall, ${m.peak_gpu_gib.toFixed(2)} GiB, ${m.latency_s.toFixed(2)} seconds`,
      },
      undefined,
      g,
    );
    add(
      "text",
      {
        x: x(lx),
        y: y(ly) + 5,
        "text-anchor": anchor,
        class: m.id === "ngsafe" ? "plot-label ours-label" : "plot-label",
      },
      m.name,
      g,
    );
    g.addEventListener("pointerenter", () => inspect(m.id));
    g.addEventListener("focusin", () => inspect(m.id));
    g.addEventListener("click", () => inspect(m.id));
    g.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        inspect(m.id);
      }
    });
    const btn = document.createElement("button");
    btn.textContent = m.name;
    btn.style.setProperty("--method-color", m.color);
    btn.dataset.method = m.id;
    btn.addEventListener("click", () => inspect(m.id));
    $("chart-methods").appendChild(btn);
  });
  function inspect(id) {
    const m = byId[id];
    Object.entries(bubbles).forEach(([key, g]) =>
      g.classList.toggle("selected", key === id),
    );
    $("chart-methods")
      .querySelectorAll("button")
      .forEach((b) =>
        b.setAttribute("aria-pressed", String(b.dataset.method === id)),
      );
    $("method-inspector").innerHTML =
      `<span class="mini-label">METHOD IN FOCUS</span><h3 style="color:${m.color}">${m.name}</h3><dl><div><dt>WBench Overall</dt><dd>${m.score.toFixed(2)}</dd></div><div><dt>Peak GPU memory</dt><dd>${m.peak_gpu_gib.toFixed(2)} <small>GiB</small></dd></div><div><dt>Warmed latency</dt><dd>${m.latency_s.toFixed(2)} <small>s</small></dd></div><div><dt>Retained KV / Full</dt><dd>${m.percent_full_pairs.toFixed(2)}<small>%</small></dd></div></dl><p>${id === "ngsafe" ? "42.60% less peak device memory and 1.41× faster generation than Full KV in this profile." : "Select any method to inspect its exact values. Quality and cost come from separate, matched-protocol experiments."}</p>`;
  }
  inspect("ngsafe");
  let sceneIndex = 0,
    frameIndex = scenes[0].selected;
  for (const [i, s] of scenes.entries()) {
    const button = document.createElement("button");
    button.textContent = s.title + (s.case === 88 ? " · limitation" : "");
    button.addEventListener("click", () => {
      sceneIndex = i;
      frameIndex = s.selected;
      renderScene();
    });
    $("scene-tabs").appendChild(button);
  }
  methods
    .filter((m) => m.id !== "ngsafe")
    .forEach((m) => {
      const o = document.createElement("option");
      o.value = m.id;
      o.textContent = m.name;
      $("baseline-select").appendChild(o);
    });
  $("baseline-select").addEventListener("change", renderImages);
  function renderImages() {
    const s = scenes[sceneIndex],
      id = $("baseline-select").value,
      frame = s.frames[frameIndex];
    const update = (image, method, index, label) => {
      image.src = s.images[method][index];
      image.alt = `${s.title}, ${label}, frame ${s.frames[index]}`;
    };
    update($("initial-frame"), "native_full", 0, "initial reference");
    update($("baseline-frame"), id, frameIndex, byId[id].name);
    update($("aptmem-frame"), "ngsafe", frameIndex, "AptMem");
    $("baseline-name").textContent = byId[id].name;
    document
      .querySelectorAll(".current-frame")
      .forEach((n) => (n.textContent = `frame ${frame}`));
    $("frame-tabs")
      .querySelectorAll("button")
      .forEach((b, i) =>
        b.setAttribute("aria-pressed", String(i === frameIndex)),
      );
  }
  function renderScene() {
    const s = scenes[sceneIndex];
    $("scene-tabs")
      .querySelectorAll("button")
      .forEach((b, i) =>
        b.setAttribute("aria-pressed", String(i === sceneIndex)),
      );
    $("scene-id").textContent = `CASE ${s.case} · ${s.title}`;
    $("scene-headline").textContent = s.headline;
    $("scene-note").textContent = s.note;
    $("frame-tabs").replaceChildren();
    s.frames.forEach((f, i) => {
      const b = document.createElement("button");
      b.textContent = f;
      b.setAttribute("aria-label", `Frame ${f}`);
      b.addEventListener("click", () => {
        frameIndex = i;
        renderImages();
      });
      $("frame-tabs").appendChild(b);
    });
    renderImages();
  }
  renderScene();
  const dialog = $("image-dialog");
  document.querySelectorAll(".image-open").forEach((b) =>
    b.addEventListener("click", () => {
      const im = b.querySelector("img");
      $("enlarged-frame").src = im.src;
      $("enlarged-frame").alt = im.alt;
      $("enlarged-caption").textContent = im.alt;
      dialog.showModal();
    }),
  );
  $("close-image").addEventListener("click", () => dialog.close());
  dialog.addEventListener("click", (e) => {
    if (e.target === dialog) dialog.close();
  });
})();
