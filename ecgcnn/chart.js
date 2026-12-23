// Line chart for explorer.py: draws itself in once per recording, then follows the pointer with exact values.
const NS = "http://www.w3.org/2000/svg";
const el = (tag, attrs, parent) => {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  parent.appendChild(e); return e;
};
const pct = (v) => (v === null || v === undefined || Number.isNaN(v) ? "n/a" : `${(v * 100).toFixed(1)}%`);

export default function (component) {
  const { data: d, parentElement } = component;
  let root = parentElement.querySelector(".chart");
  if (!root) {
    root = document.createElement("div"); root.className = "chart";
    root.innerHTML = '<div class="read"></div><svg tabindex="0" role="img"></svg>'; parentElement.appendChild(root);
  }
  const read = root.querySelector(".read"), svg = root.querySelector("svg"), H = 210, L = 38, B = 38, T = 6;
  svg.setAttribute("aria-label", `${d.label}. Use the left and right arrow keys to read values.`);
  const fresh = root._label !== d.label; root._label = d.label; // moving the threshold slider must not replay the intro
  let at = d.x.reduce((b, v, i) => (Math.abs(v - d.thr) < Math.abs(d.x[b] - d.thr) ? i : b), 0);
  const home = at;
  let X, cursor, dots;

  const show = (i) => {
    at = i; read.replaceChildren();
    const head = document.createElement("span"); head.className = "at";
    head.textContent = `Threshold ${d.x[i].toFixed(2)}${i === home ? " (current)" : ""}`; read.append(head);
    for (const s of d.series) {
      const line = document.createElement("i"), name = document.createElement("span"), val = document.createElement("b");
      line.style.background = s.color; name.textContent = s.name; val.textContent = pct(s.y[i]); read.append(line, name, val);
    }
    cursor.setAttribute("x1", X(d.x[i])); cursor.setAttribute("x2", X(d.x[i]));
    dots.forEach((c, k) => { const v = d.series[k].y[i]; c.style.display = v === null || v === undefined ? "none" : "";
      c.setAttribute("cx", X(d.x[i])); c.setAttribute("cy", Y(v ?? 0)); });
  };
  const Y = (v) => T + (1 - v) * (H - T - B);
  const draw = (animate) => {
    const w = svg.clientWidth || 400; X = (v) => L + v * (w - L - 8);
    svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 ${w} ${H}`);
    for (const v of [0, 0.5, 1]) {
      el("line", { x1: L, x2: w - 8, y1: Y(v), y2: Y(v), stroke: "#2b333b" }, svg);
      el("text", { x: L - 6, y: Y(v) + 4, "text-anchor": "end" }, svg).textContent = `${v * 100}%`;
      el("text", { x: X(v), y: H - 20, "text-anchor": v === 1 ? "end" : "middle" }, svg).textContent = v;
    }
    el("text", { x: (L + w) / 2, y: H - 3, "text-anchor": "middle" }, svg).textContent = d.xlabel;
    if (d.validated !== null) {
      el("line", { x1: X(d.validated), x2: X(d.validated), y1: T, y2: Y(0), stroke: "#a9b2b9", "stroke-dasharray": "4 4" }, svg);
      const left = d.thr > d.validated;  // keeps the label clear of the current threshold line
      el("text", { x: X(d.validated) + (left ? -5 : 5), y: Y(0) - 6, "text-anchor": left ? "end" : "start" }, svg).textContent = `validated ${d.validated.toFixed(2)}`;
    }
    d.series.forEach((s, k) => {
      let path = "", open = false;
      s.y.forEach((v, i) => { if (v === null) { open = false; return; } path += `${open ? "L" : "M"}${X(d.x[i])},${Y(v)}`; open = true; });
      const p = el("path", { d: path, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
      if (animate) {
        const n = p.getTotalLength();
        p.animate([{ strokeDasharray: `${n}`, strokeDashoffset: n }, { strokeDasharray: `${n}`, strokeDashoffset: 0 }],
          { duration: 1100, delay: 150 * k, easing: "cubic-bezier(.3,.7,.2,1)", fill: "backwards" });
      }
    });
    cursor = el("line", { y1: T, y2: Y(0), stroke: "#e8e4da", "stroke-width": 1 }, svg);
    dots = d.series.map((s) => el("circle", { r: 4.5, fill: s.color, stroke: "#161c22", "stroke-width": 2 }, svg));
    show(at);
  };
  svg.onpointerdown = svg.onpointermove = (e) => {
    const b = svg.getBoundingClientRect(), v = (e.clientX - b.left - L) / (b.width - L - 8);
    show(Math.max(0, Math.min(d.x.length - 1, Math.round(v * d.x.length) - 1)));
  };
  svg.onpointerleave = (e) => { if (e.pointerType === "mouse") show(home); }; // a tap keeps its reading
  svg.onkeydown = (e) => {
    const s = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (s) { e.preventDefault(); show(Math.max(0, Math.min(d.x.length - 1, at + s))); }
  };
  if (root._ro) root._ro.disconnect();
  let width = 0, first = fresh && !matchMedia("(prefers-reduced-motion: reduce)").matches;
  root._ro = new ResizeObserver(() => { if (svg.clientWidth !== width) { width = svg.clientWidth; draw(first); first = false; } });
  root._ro.observe(svg); draw(false);
  return () => root._ro.disconnect();
}
