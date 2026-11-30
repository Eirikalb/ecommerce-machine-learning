  const D = __DATA__;
  const clear = svg => { while (svg.firstChild) svg.removeChild(svg.firstChild); };
  const hov = (node, tip, html, x, y) => { const on = () => tip.show(html, x, y); node.addEventListener("mouseenter", on); node.addEventListener("focus", on); node.addEventListener("mouseleave", tip.hide); node.addEventListener("blur", tip.hide); };
  const barV = (x, y, w, y0) => { const r = Math.max(0, Math.min(3, (y0 - y) / 2, w / 2)); return `M${x},${y0} V${y + r} q0,-${r} ${r},-${r} H${x + w - r} q${r},0 ${r},${r} V${y0} Z`; };
  const barH = (x0, y, w, h) => { const r = Math.max(0, Math.min(3, w / 2, h / 2)); return `M${x0},${y} H${x0 + w - r} q${r},0 ${r},${r} V${y + h - r} q0,${r} -${r},${r} H${x0} Z`; };
  const eur = v => (v < 0 ? "−€" : "€") + Math.round(Math.abs(v)).toLocaleString("en");
  function seg(id, fn) {
    const bs = document.querySelectorAll("#" + CSS.escape(id) + " button");
    bs.forEach(b => b.addEventListener("click", () => { bs.forEach(o => o.setAttribute("aria-pressed", o === b)); fn(b.dataset.v); }));
  }
  function legend(id, items) {
    document.getElementById(id).innerHTML = items.map(([c, n]) => `<span><i class="sw" style="background:var(--${c})"></i>${n}</span>`).join("");
  }

  /* Generic line chart with a crosshair */
  function lineChart(svg, cfg) {
    clear(svg);
    const vb = svg.viewBox.baseVal, W = vb.width, H = vb.height, m = cfg.m, xv = cfg.xv;
    const xs = cfg.xlog ? (v => m.l + (Math.log(v) - Math.log(cfg.x[0])) / (Math.log(cfg.x[1]) - Math.log(cfg.x[0])) * (W - m.l - m.r)) : lin(cfg.x[0], cfg.x[1], m.l, W - m.r);
    const ys = lin(cfg.y[0], cfg.y[1], H - m.b, m.t), g = el("g", {}, svg), tip = tipFor(svg);
    if (cfg.band) {
      el("rect", { x: xs(cfg.band[0]), y: m.t, width: xs(cfg.band[1]) - xs(cfg.band[0]), height: H - m.b - m.t, class: "band" }, g);
      txt(g, (xs(cfg.band[0]) + xs(cfg.band[1])) / 2, m.t + 14, cfg.band[2], { "text-anchor": "middle", class: "lbl-ink" });
    }
    yAxis(g, ys, cfg.yt, m.l, W - m.r, cfg.fmt);
    cfg.xt.forEach(v => txt(g, xs(v), H - m.b + 16, cfg.xfmt ? cfg.xfmt(v) : v, { "text-anchor": "middle" }));
    if (cfg.xlabel) txt(g, (m.l + W - m.r) / 2, H - 4, cfg.xlabel, { "text-anchor": "middle" });
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, g);
    (cfg.vlines || []).forEach(r => { el("line", { x1: xs(r.x), x2: xs(r.x), y1: m.t, y2: H - m.b, class: "ref" }, g); txt(g, xs(r.x) + 6, m.t + 12, r.label, { class: "lbl" }); });
    (cfg.refs || []).forEach(r => { el("line", { x1: m.l, x2: W - m.r, y1: ys(r.y), y2: ys(r.y), class: "ref" }, g); txt(g, r.left ? m.l + 6 : W - m.r - 4, ys(r.y) - 6, r.label, { "text-anchor": r.left ? "start" : "end", class: "lbl" }); });
    cfg.series.forEach(s => {
      el("polyline", { points: s.v.map((v, i) => xs(xv[i]) + "," + ys(v)).join(" "), class: "s-" + s.c }, g);
      if (cfg.dots) s.v.forEach((v, i) => el("circle", { cx: xs(xv[i]), cy: ys(v), r: 4, class: "d-" + s.c }, g));
      if (s.label) txt(g, xs(xv[xv.length - 1]) + 8, ys(s.v[s.v.length - 1]) + 4 + (s.dy || 0), s.label, { class: "lbl" });
    });
    const cross = el("line", { class: "cross", y1: m.t, y2: H - m.b }, g); cross.style.display = "none";
    xv.forEach((x, i) => {
      const a = i ? (xs(xv[i - 1]) + xs(x)) / 2 : xs(x) - 12, b = i < xv.length - 1 ? (xs(x) + xs(xv[i + 1])) / 2 : xs(x) + 12;
      const r = el("rect", { x: a, y: m.t, width: Math.max(1, b - a), height: H - m.b - m.t, fill: "transparent", tabindex: 0 }, g);
      const on = () => {
        cross.style.display = ""; cross.setAttribute("x1", xs(x)); cross.setAttribute("x2", xs(x));
        tip.show(`<b>${cfg.tipTitle(i)}</b><br>` + cfg.series.map(s => `${s.name}: ${cfg.tipFmt(s.v[i])}`).join("<br>"), xs(x), ys(Math.max(...cfg.series.map(s => s.v[i]))));
      };
      const off = () => { cross.style.display = "none"; tip.hide(); };
      r.addEventListener("mouseenter", on); r.addEventListener("focus", on); r.addEventListener("mouseleave", off); r.addEventListener("blur", off);
    });
    return { xs, ys, g };
  }

  /* Horizontal bars */
  function hbars(svg, cfg) {
    clear(svg);
    const vb = svg.viewBox.baseVal, W = vb.width, m = cfg.m, n = cfg.rows.length, step = (vb.height - m.t - m.b) / n, bh = Math.min(26, step - 8);
    const xs = lin(0, cfg.max, m.l, W - m.r), g = el("g", {}, svg), tip = tipFor(svg);
    (cfg.xt || []).forEach(v => { el("line", { x1: xs(v), x2: xs(v), y1: m.t - 4, y2: vb.height - m.b, class: "grid" }, g); txt(g, xs(v), vb.height - m.b + 14, cfg.xfmt(v), { "text-anchor": "middle" }); });
    if (cfg.ref) { el("line", { x1: xs(cfg.ref.x), x2: xs(cfg.ref.x), y1: m.t - 4, y2: vb.height - m.b, class: "ref" }, g); txt(g, xs(cfg.ref.x) + 5, m.t - 8, cfg.ref.label, { class: "lbl" }); }
    cfg.rows.forEach((r, i) => {
      const y = m.t + i * step + (step - bh) / 2, w = Math.max(2, xs(r.v) - xs(0));
      txt(g, m.l - 10, y + bh / 2 + 4, r.label, { "text-anchor": "end", class: r.strong ? "lbl-ink" : "lbl" });
      const b = el("path", { d: barH(xs(0), y, w, bh), class: r.cls, tabindex: 0 }, g);
      txt(g, xs(0) + w + 8, y + bh / 2 + 4, r.text, { class: r.strong ? "lbl-ink" : "lbl" });
      if (r.tip) hov(b, tip, r.tip, xs(0) + w, y);
    });
    el("line", { x1: xs(0), x2: xs(0), y1: m.t - 4, y2: vb.height - m.b, class: "axis" }, g);
  }

  /* §2 Figure 2: Lorenz, top customers' share, with each group's share of revenue in a bar below */
  (function lorenz() {
    const L = D.lorenz.map(p => p[1]);                     // bottom-up, at 0..100%
    const top = x => 100 - L[100 - x];
    const X = []; for (let x = 0; x <= 100; x += 1) X.push(x);
    const svg = document.getElementById("c-lorenz"), W = 800, m = { l: 52, r: 16, t: 12 }, yb = 262;
    const xs = lin(0, 100, m.l, W - m.r), ys = lin(0, 100, yb, m.t), g = el("g", {}, svg), tip = tipFor(svg);
    yAxis(g, ys, [0, 25, 50, 75, 100], m.l, W - m.r, v => v + "%");
    [0, 25, 50, 75, 100].forEach(v => txt(g, xs(v), yb + 16, v + "%", { "text-anchor": "middle" }));
    txt(g, (m.l + W - m.r) / 2, yb + 34, "share of customers, biggest spenders first", { "text-anchor": "middle" });
    el("line", { x1: m.l, x2: W - m.r, y1: yb, y2: yb, class: "axis" }, g);
    el("line", { x1: xs(0), y1: ys(0), x2: xs(100), y2: ys(100), class: "ref" }, g);
    el("polyline", { points: X.map(x => xs(x) + "," + ys(top(x))).join(" "), class: "s-hm" }, g);
    const cuts = [1, 10, 20, 50], name = { 1: "top 1%", 10: "top 10%", 20: "top 20%", 50: "top half" };
    cuts.forEach(x => {
      const v = top(x), d = el("circle", { cx: xs(x), cy: ys(v), r: 4.5, class: "d-hm", tabindex: 0 }, g);
      hov(d, tip, `Top ${x}% of customers bring ${v.toFixed(0)}% of revenue`, xs(x), ys(v));
      if (x > 1) txt(g, xs(x) + 10, ys(v) + 18, `${name[x]} → ${v.toFixed(0)}%`, { class: "lbl-ink" });   // the top 1% is labelled in the bar below
    });

    // Each group's share of revenue: differences of the rounded cumulative shares, so the bar matches the labels above and sums to 100.
    const cum = [0, ...cuts.map(x => Math.round(top(x))), 100], groups = ["Top 1%", "Next 9%", "Next 10%", "Next 30%", "Bottom 50%"];
    const share = groups.map((_, i) => cum[i + 1] - cum[i]);
    const bx = lin(0, 100, m.l, W - m.r), by = 338, bh = 22, alpha = [1, 0.78, 0.58, 0.4, 0.24];
    txt(g, m.l, by - 10, "share of the year's revenue, by group of customers", {});
    const clip = el("clipPath", { id: "lz-clip" }, el("defs", {}, svg));
    el("rect", { x: bx(0), y: by, width: bx(100) - bx(0), height: bh, rx: 4 }, clip);
    const bars = el("g", { "clip-path": "url(#lz-clip)" }, g);
    let c = 0;
    groups.forEach((grp, i) => {
      const x0 = bx(c), x1 = bx(c + share[i]); c += share[i];
      const r = el("rect", { x: x0, y: by, width: x1 - x0, height: bh, tabindex: 0, style: `fill:var(--ds-hm);fill-opacity:${alpha[i]};stroke:var(--surface);stroke-width:2` }, bars);
      hov(r, tip, `<b>${grp} of customers</b><br>${share[i]}% of the year's revenue`, (x0 + x1) / 2, by);
      txt(g, (x0 + x1) / 2, by + bh + 17, grp, { "text-anchor": "middle", class: "lbl" });
      txt(g, (x0 + x1) / 2, by + bh + 33, share[i] + "%", { "text-anchor": "middle", class: "lbl-ink" });
    });
  })();

  /* §2 Figure 3: purchase days, customers vs revenue */
  (function pdays() {
    const svg = document.getElementById("c-pdays"), W = 800, H = 280, m = { l: 52, r: 16, t: 18, b: 48 };
    const g = el("g", {}, svg), tip = tipFor(svg), n = D.pdays.length, band = (W - m.l - m.r) / n, ys = lin(0, 40, H - m.b, m.t);
    yAxis(g, ys, [0, 10, 20, 30, 40], m.l, W - m.r, v => v + "%");
    D.pdays.forEach(([lab, cu, rv], i) => {
      const bw = Math.min(30, (band - 24) / 2), x0 = m.l + i * band + band / 2 - bw - 2;
      [[cu, "b-muted", "of customers"], [rv, "b-g1", "of revenue"]].forEach(([v, cls], j) => {
        const x = x0 + j * (bw + 4), y = ys(v);
        const b = el("path", { d: barV(x, y, bw, H - m.b), class: cls, tabindex: 0 }, g);
        txt(g, x + bw / 2, y - 6, v.toFixed(v < 10 ? 1 : 0) + "%", { "text-anchor": "middle", class: j ? "lbl-ink" : "lbl" });
        hov(b, tip, `<b>${lab} purchase day${lab === "1" ? "" : "s"}</b><br>${cu.toFixed(1)}% of customers<br>${rv.toFixed(1)}% of revenue`, x + bw / 2, y);
      });
      txt(g, m.l + i * band + band / 2, H - m.b + 18, lab, { "text-anchor": "middle", class: "lbl" });
    });
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, g);
    txt(g, (m.l + W - m.r) / 2, H - 6, "purchase days in the 12 months", { "text-anchor": "middle" });
  })();

  /* §2 Figure 4: return curves */
  const RET = {
    pre: { d: D.ret["pre-covid check"], keys: ["4+ in 180 days", "2–3 in 180 days", "first in 180 days"], names: ["4 or more purchase days in the 180 days before", "2–3", "First purchase in 180 days"], short: ["4+", "2–3", "first in 180 days"],
           cap: "Curves cover purchase days from 19 Mar to 24 Jun 2019, grouped by purchase days in the 180 days before: first in 180 days (192k), 2–3 (325k) and 4 or more (794k). Within 56 days 36%, 56% and 83% come back, and within 182 days 56%, 81% and 97%." },
    main: { d: D.ret["main"], keys: ["loyal (6+ a year)", "occasional (2–5 a year)", "one-time (first in a year)"], names: ["6 or more purchase days in the year before", "2–5", "First purchase in a year"], short: ["6+ a year", "2–5", "first in a year"],
            cap: "Curves cover purchase days from 20 Sep 2019 to 24 Mar 2020, grouped by purchase days in the year before: first in a year (203k), 2–5 (556k) and 6 or more (1.40M). The follow-up of later purchases runs into the spring 2020 lockdown, so the curves are lower: 26%, 43% and 75% at 56 days." }
  };
  function drawRet(k) {
    const r = RET[k], xv = []; for (let d = 7; d <= 182; d += 7) xv.push(d);
    const cs = ["g1", "g2", "g3"];
    legend("ret-legend", r.names.map((n, i) => [cs[i], n]));
    lineChart(document.getElementById("c-ret"), {
      m: { l: 52, r: 140, t: 14, b: 40 }, xv, x: [0, 182], xt: [0, 28, 56, 91, 182], y: [0, 100], yt: [0, 25, 50, 75, 100], fmt: v => v + "%",
      xlabel: "days after a purchase", vlines: [{ x: 56, label: "56 days" }], tipTitle: i => `Within ${xv[i]} days`, tipFmt: v => v.toFixed(0) + "%",
      series: r.keys.map((key, i) => ({ name: r.short[i], c: cs[i], v: r.d[key].slice(0, xv.length), label: r.short[i] }))
    });
    document.getElementById("cap-ret").textContent = r.cap;
  }
  seg("ret-win", drawRet); drawRet("pre");

  /* §2 Figure 5: churn by band, with range over dates */
  const CHURN_CAP = {
    frequency: "Whiskers show the range across the six pooled dates. Bands count purchase days in the 365 days before the date. The figure below each bar is its share of the active base.",
    tenure: "Whiskers show the range across the six pooled dates. Tenure counts from the first purchase in the data, so 365+ includes customers who were buying before the data starts."
  };
  function drawChurn(k) {
    const rows = D.churn[k], svg = document.getElementById("c-churn"); clear(svg);
    const W = 800, H = 300, m = { l: 52, r: 16, t: 18, b: 66 }, n = rows.length, band = (W - m.l - m.r) / n;
    const g = el("g", {}, svg), tip = tipFor(svg), ys = lin(0, 100, H - m.b, m.t);
    yAxis(g, ys, [0, 25, 50, 75, 100], m.l, W - m.r, v => v + "%");
    const lab = k === "frequency" ? (s => s + (s === "1" ? " day" : " days")) : (s => s.replace(" (incl. before the data)", "").replace(" days", " d"));
    rows.forEach(([b, share, ch, lo, hi], i) => {
      const w = Math.min(64, band - 30), x = m.l + i * band + (band - w) / 2, y = ys(ch);
      const p = el("path", { d: barV(x, y, w, H - m.b), class: "b-g2", tabindex: 0 }, g);
      el("line", { x1: x + w / 2, x2: x + w / 2, y1: ys(hi), y2: ys(lo), style: "stroke:var(--ink);stroke-width:1.5" }, g);
      el("line", { x1: x + w / 2 - 6, x2: x + w / 2 + 6, y1: ys(hi), y2: ys(hi), style: "stroke:var(--ink);stroke-width:1.5" }, g);
      el("line", { x1: x + w / 2 - 6, x2: x + w / 2 + 6, y1: ys(lo), y2: ys(lo), style: "stroke:var(--ink);stroke-width:1.5" }, g);
      txt(g, x + w / 2, ys(hi) - 7, ch.toFixed(0) + "%", { "text-anchor": "middle", class: "lbl-ink" });
      txt(g, x + w / 2, H - m.b + 18, lab(b), { "text-anchor": "middle", class: "lbl" });
      txt(g, x + w / 2, H - m.b + 34, share.toFixed(0) + "% of base", { "text-anchor": "middle" });
      hov(p, tip, `<b>${lab(b)}</b><br>${share.toFixed(1)}% of the base<br>Churn ${ch.toFixed(1)}% (dates: ${lo.toFixed(0)}–${hi.toFixed(0)}%)`, x + w / 2, y);
    });
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, g);
    txt(g, (m.l + W - m.r) / 2, H - 6, k === "frequency" ? "purchase days in the year before the date" : "days since the first purchase in the data", { "text-anchor": "middle" });
    document.getElementById("cap-churn").textContent = CHURN_CAP[k];
  }
  seg("churn-by", drawChurn); drawChurn("frequency");

  /* §2 Figure 6: weekly curves before the date */
  const WK_CAP = {
    "all active": "The chart compares 253,563 lapsed with 297,180 retained customers (who bought within 56 days), reweighted to the lapsed group's 12-month spend decile × purchase-day band. An index of 1 is the lapsed group's average week. The peak 14 weeks before is H&M's summer sale (mid-June 2019). Both groups have the same 12-month spend, so lower spend at the end must be balanced by higher spend at the start, and the early gap is partly due to the matching.",
    "top 20% by 12-month spend": "Among the top 20% by 12-month spend, 13,081 lapsed are compared with 102,948 retained, matched the same way. In the last 8 weeks they spent 0.58× and 0.75× their level of weeks 26–9. Of the lapsed, 52% made no purchase in the last 8 weeks, against 38% of the retained."
  };
  function drawWeek(k) {
    const d = D.weekly[k], xv = []; for (let i = 0; i < 52; i++) xv.push(i - 52);
    lineChart(document.getElementById("c-week"), {
      m: { l: 52, r: 16, t: 18, b: 40 }, xv, x: [-52.5, -0.5], xt: [-52, -39, -26, -13, -1], xfmt: v => -v, y: [0, 2.4], yt: [0, 0.5, 1, 1.5, 2], fmt: v => v.toFixed(1),
      xlabel: "weeks before 24 Sep 2019", band: [-8.5, -0.5, "last 8 weeks"], tipTitle: i => `${52 - i} week${52 - i === 1 ? "" : "s"} before`, tipFmt: v => v.toFixed(2),
      series: [{ name: "Lapsed", c: "naive", v: d["lapsed"].s }, { name: "Retained, matched", c: "model", v: d["retained (matched)"].s }]
    });
    document.getElementById("cap-week").textContent = WK_CAP[k];
  }
  seg("wk-grp", drawWeek); drawWeek("all active");

  /* §2 Figure 7: return rate by band, by flag */
  const FLAG = {
    news: { a: "Regularly", b: "NONE", an: "Newsletter subscribers", bn: "Not subscribed",
            cap: "Six dates are pooled. Subscribers return 45.9% of the time against 36.3% for non-subscribers, and 42.1% against 38.5% at the same purchase frequency. They are ahead by 3–4 points in every band, partly from intent (they opted in) and partly from H&M's emails reaching them. Nothing in the data separates the two." },
    club: { a: "ACTIVE", b: "PRE-CREATE", an: "Active club members", bn: "Pre-created accounts (3.5% of the base)",
            cap: "Six dates are pooled. Active members return 40.8% of the time against 11.4% for pre-created accounts, and 40.2% against 24.9% at the same frequency. The gap holds across the dates (+30.5 points in Oct 2019, +28.1 in Jul 2020), so it does not only reflect later lapses recorded in the September 2020 snapshot. The 466 customers who left the club are different: 75% of them last bought before March 2020, so their status probably follows their lapse." }
  };
  const FLAG_BY = { news: { a: [17.2, 29.9, 42.5, 58.3, 82.2], b: [12.6, 26.3, 39.5, 55.4, 78.6] }, club: { a: [14.4, 28.1, 40.9, 56.7, 80.5], b: [6.4, 13.1, 23.4, 35.6, 65.5] } };
  function drawFlag(k) {
    const f = FLAG[k], v = FLAG_BY[k], svg = document.getElementById("c-flag"); clear(svg);
    legend("flag-legend", [["g1", f.an], ["axis", f.bn]]);
    const W = 800, H = 280, m = { l: 52, r: 16, t: 18, b: 48 }, BK = ["1", "2–3", "4–5", "6–11", "12+"], band = (W - m.l - m.r) / BK.length;
    const g = el("g", {}, svg), tip = tipFor(svg), ys = lin(0, 100, H - m.b, m.t);
    yAxis(g, ys, [0, 25, 50, 75, 100], m.l, W - m.r, x => x + "%");
    BK.forEach((lab, i) => {
      const bw = Math.min(40, (band - 30) / 2), x0 = m.l + i * band + band / 2 - bw - 2;
      [[v.a[i], "b-g1"], [v.b[i], "b-muted"]].forEach(([val, cls], j) => {
        const x = x0 + j * (bw + 4), y = ys(val), b = el("path", { d: barV(x, y, bw, H - m.b), class: cls, tabindex: 0 }, g);
        txt(g, x + bw / 2, y - 6, val.toFixed(0) + "%", { "text-anchor": "middle", class: j ? "lbl" : "lbl-ink" });
        hov(b, tip, `<b>${lab} purchase day${lab === "1" ? "" : "s"} in the year</b><br>${f.an}: ${v.a[i].toFixed(1)}%<br>${f.bn}: ${v.b[i].toFixed(1)}%`, x + bw / 2, y);
      });
      txt(g, m.l + i * band + band / 2, H - m.b + 18, lab, { "text-anchor": "middle", class: "lbl" });
    });
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, g);
    txt(g, (m.l + W - m.r) / 2, H - 6, "purchase days in the year before the date", { "text-anchor": "middle" });
    document.getElementById("cap-flag").textContent = f.cap;
  }
  seg("flag-k", drawFlag); drawFlag("news");

  /* §2 Figure 8: model gain by group */
  (function gain() {
    const NAMES = { "recency, frequency, spend": "Recency, frequency, spend", "lifetime model (BG/NBD)": "Lifetime model (BG/NBD)", "assortment mix (incl. favourite department fading)": "Assortment mix, fading favourites",
      "H&M's club and newsletter flags": "Club and newsletter flags", "products' past buyers": "Co-buyers of their products", "postal code": "Postal-code neighbours", "channel": "Online or store",
      "market state": "Market state on the date", "age": "Age", "discount share and price level": "Discount share, price level", "same season last year": "Same season last year" };
    const HM = new Set(["H&M's club and newsletter flags", "assortment mix (incl. favourite department fading)", "products' past buyers", "market state", "discount share and price level", "same season last year"]);
    const rows = Object.entries(D.gain).sort((a, b) => b[1] - a[1]).map(([k, v]) => ({ label: NAMES[k] || k, v, text: v.toFixed(1) + "%", cls: HM.has(k) ? "b-naive" : "b-muted", strong: HM.has(k),
      tip: `<b>${NAMES[k] || k}</b><br>${v.toFixed(1)}% of the split gain${HM.has(k) ? "<br>shaped at least partly by H&amp;M" : ""}` }));
    hbars(document.getElementById("c-gain"), { m: { l: 250, r: 70, t: 8, b: 22 }, max: 60, xt: [0, 20, 40, 60], xfmt: v => v + "%", rows });
  })();

  /* §3 Table 3: toy ranking */
  (function toy() {
    const C = [["A", "One-off, first order three months ago", 0.92, 9], ["B", "One-off, bought on sale", 0.88, 14], ["C", "Occasional, three days a year", 0.70, 37],
               ["D", "Regular, slowing down", 0.45, 187], ["E", "Regular, steady", 0.15, 280], ["F", "Occasional", 0.60, 25]].map(r => ({ id: r[0], who: r[1], p: r[2], s: r[3], elv: r[2] * r[3] }));
    const tot = C.reduce((a, c) => a + c.elv, 0), tb = document.querySelector("#toy-table tbody"), out = document.getElementById("toy-out");
    function draw(k) {
      const order = [...C].sort((a, b) => k === "p" ? b.p - a.p : b.elv - a.elv), rank = new Map(order.map((c, i) => [c.id, i + 1])), pick = order.slice(0, 2);
      tb.innerHTML = C.map(c => `<tr class="${rank.get(c.id) <= 2 ? "hl-row" : ""}"><td><strong>${c.id}</strong></td><td>${c.who}</td><td class="num">${c.p.toFixed(2)}</td><td class="num">€${c.s}</td><td class="num">€${c.elv.toFixed(1)}</td><td class="num">${rank.get(c.id) <= 2 ? "<strong>" + rank.get(c.id) + " · contact</strong>" : rank.get(c.id)}</td></tr>`).join("");
      const val = pick.reduce((a, c) => a + c.elv, 0), ch = pick.reduce((a, c) => a + c.p, 0);
      out.innerHTML = `<div class="ro ${k === "elv" ? "win" : ""}"><span class="k">Expected lost value on the list</span><span class="v">€${val.toFixed(0)} · ${(100 * val / tot).toFixed(0)}%</span></div>` +
        `<div class="ro"><span class="k">Expected churners on the list</span><span class="v">${ch.toFixed(2)} of 2</span></div>` +
        `<div class="ro"><span class="k">Would buy anyway (would redeem a voucher)</span><span class="v">${(2 - ch).toFixed(2)} of 2</span></div>`;
    }
    seg("toy-rank", draw); draw("p");
  })();

  /* §4 Figure 10: PR-AUC dot plot */
  const LAD = {
    hm: { base: 0.59, rows: [["Recency rule", 0.725], ["RFM logistic regression (standard practice)", 0.770], ["BG/NBD lifetime model alone", 0.803], ["Gradient-boosted trees on basic RFM", 0.810], ["Final model", 0.830, 1]],
          cap: "Values are means of six dates on the full H&M data. A random ranking scores the churn rate, about 0.59. The model leads RFM by +0.049 to +0.092 on each date (paired intervals about ±0.001): 0.828 against 0.777 before COVID, and 0.830 against 0.767 during it. At the June 2020 reopening RFM fell to 0.717, while the model stayed at 0.810." },
    vl: { base: 0.68, rows: [["Recency rule", 0.774], ["RFM logistic regression (standard practice)", 0.814], ["BG/NBD lifetime model alone", 0.837], ["Final model", 0.852, 1]],
          cap: "Values are for the Villoid-sized copy (online only, 2% of customers, 10–12k in the base per date), where churn is higher, about 0.68. The model leads RFM by +0.037 (five samples: +0.036 to +0.042), and every date's interval is above zero. BG/NBD alone achieves most of the gain. Postal-code and co-buyer statistics add nothing at this size." }
  };
  function drawLad(k) {
    const d = LAD[k], svg = document.getElementById("c-ladder"); clear(svg);
    const W = 800, H = 290, m = { l: 300, r: 60, t: 16, b: 34 }, n = d.rows.length + 1, step = (H - m.t - m.b) / n;
    const xs = lin(0.55, 0.9, m.l, W - m.r), g = el("g", {}, svg), tip = tipFor(svg);
    [0.6, 0.7, 0.8, 0.9].forEach(v => { el("line", { x1: xs(v), x2: xs(v), y1: m.t, y2: H - m.b, class: "grid" }, g); txt(g, xs(v), H - m.b + 16, v.toFixed(1), { "text-anchor": "middle" }); });
    el("line", { x1: xs(d.base), x2: xs(d.base), y1: m.t, y2: H - m.b, class: "ref" }, g);
    const rows = [["Random ranking (= the churn rate)", d.base, 2]].concat(d.rows);
    rows.forEach(([lab, v, kind], i) => {
      const y = m.t + i * step + step / 2;
      txt(g, m.l - 12, y + 4, lab, { "text-anchor": "end", class: kind === 1 ? "lbl-ink" : "lbl" });
      if (kind !== 2) el("line", { x1: xs(d.base), x2: xs(v), y1: y, y2: y, style: "stroke:var(--axis);stroke-width:2" }, g);
      const c = el("circle", { cx: xs(v), cy: y, r: kind === 1 ? 8 : 6, class: kind === 1 ? "d-model" : kind === 2 ? "d-naive" : "d-g3", tabindex: 0 }, g);
      txt(g, xs(v) + 14, y + 4, (kind === 2 ? "≈ " : "") + v.toFixed(kind === 2 ? 2 : 3), { class: kind === 1 ? "lbl-ink" : "lbl" });
      hov(c, tip, `<b>${lab}</b><br>PR-AUC ${v.toFixed(3)}${kind === 2 ? "" : `<br>${(v - d.base >= 0 ? "+" : "") + (v - d.base).toFixed(3)} over random`}`, xs(v), y);
    });
    document.getElementById("cap-ladder").textContent = d.cap;
  }
  seg("lad-scale", drawLad); drawLad("hm");

  /* §4 Figure 11: list reach */
  const REACH = [["Expected lost value, final model", [20.5, 33.0], "b-model", 1], ["Expected lost value, BG/NBD", [20.5, 33.1], "b-g2"], ["Expected lost value, RFM regression", [19.9, 32.6], "b-g2"],
                 ["Top recent spend", [14.9, 27.2], "b-g3"], ["Random", [4.7, 9.9], "b-muted"], ["Recency", [3.6, 7.7], "b-muted"], ["P(churn) alone, final model", [2.6, 5.4], "b-naive"]];
  function drawReach(k) {
    const j = +k, size = j ? 10 : 5;
    hbars(document.getElementById("c-reach"), { m: { l: 260, r: 60, t: 8, b: 22 }, max: 40, xt: [0, 10, 20, 30, 40], xfmt: v => v + "%",
      rows: REACH.map(([lab, v, cls, s]) => ({ label: lab, v: v[j], text: v[j].toFixed(1) + "%", cls, strong: !!s, tip: `<b>${lab}</b><br>A ${size}% list reaches ${v[j].toFixed(1)}% of the value at risk<br>${(v[j] / size).toFixed(1)}× a random share` })) });
  }
  seg("reach-k", drawReach); drawReach("0");

  /* §5 Figure 12: money calculator */
  (function money() {
    const LISTS = { elv: [587, 74758, "expected lost value"], spend: [273, 54187, "top recent spend"], rand: [679, 18785, "random"], rec: [829, 13148, "recency"], p: [929, 9407, "P(churn)"] };
    let list = "elv", v = 0;
    const w = document.getElementById("m-w"), $ = id => document.getElementById(id), M = 0.5;
    function calc() {
      const [C, V] = LISTS[list], wr = +w.value / 100, rec = wr * V * M, cost = v * ((1000 - C) + wr * C), net = rec - cost;
      $("m-wv").textContent = w.value + "%";
      $("m-net").textContent = (net >= 0 ? "+" : "") + eur(net);
      $("m-c").textContent = C.toLocaleString("en"); $("m-v").textContent = eur(V); $("m-rec").textContent = eur(rec); $("m-cost").textContent = v ? eur(cost) : "€0";
      const den = V * M - v * C, be = v ? (den > 0 ? v * (1000 - C) / den : Infinity) : 0;
      $("m-be").textContent = !v ? "any win-back pays" : (be > 1 ? "never (above 100%)" : (100 * be).toFixed(1) + "%");
      $("m-wave").textContent = (net >= 0 ? "+" : "") + eur(net * 0.544);
      $("m-work").textContent = v ? `${wr.toFixed(2)} × ${V.toLocaleString("en")} × 0.5 − ${v} × (${1000 - C} + ${wr.toFixed(2)} × ${C}) = ${eur(net)}` : `${wr.toFixed(2)} × ${V.toLocaleString("en")} × 0.5 = ${eur(net)}`;
    }
    seg("m-list", k => { list = k; calc(); }); seg("m-offer", k => { v = +k; calc(); }); w.addEventListener("input", calc); calc();
  })();

  /* §6 Figure 13: weeks to detect a lift */
  const MEAS_ROWS = ["New (1,816 · churn 84%)", "One-off (1,900 · 88%)", "Loyal, full price (1,633 · 37%)", "Loyal, deal-seeking (872 · 35%)", "Occasional, lapsing (2,561 · 73%)", "Occasional, active (2,098 · 66%)", "Value list, weekly (~592 · 61%)"];
  const MEAS = { "2pt": [[64.5, 23.2], [48.4, 17.4], [124.3, 44.8], [227.3, 81.8], [67.0, 24.1], [93.2, 33.5], [87.5, 31.5]],
                 "5pt": [[10.3, 3.7], [7.7, 2.8], [19.9, 7.2], [36.4, 13.1], [10.7, 3.9], [14.9, 5.4], [14.0, 5.0]],
                 "10pt": [[2.6, 0.9], [1.9, 0.7], [5.0, 1.8], [9.1, 3.3], [2.7, 1.0], [3.7, 1.3], [3.5, 1.3]] };
  function drawMeas(k) {
    const d = MEAS[k], svg = document.getElementById("c-meas"); clear(svg);
    const W = 800, H = 330, m = { l: 250, r: 40, t: 22, b: 36 }, n = d.length, step = (H - m.t - m.b) / n;
    const lo = 0.5, hi = 260, xs = v => m.l + (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo)) * (W - m.l - m.r);
    const g = el("g", {}, svg), tip = tipFor(svg);
    [1, 4, 13, 52, 104, 208].forEach(v => { el("line", { x1: xs(v), x2: xs(v), y1: m.t, y2: H - m.b, class: v === 13 || v === 52 ? "ref" : "grid" }, g); txt(g, xs(v), H - m.b + 16, v, { "text-anchor": "middle" }); });
    txt(g, xs(13) + 4, m.t - 8, "a quarter", { class: "lbl" }); txt(g, xs(52) + 4, m.t - 8, "a year", { class: "lbl" });
    txt(g, (m.l + W - m.r) / 2, H - 4, "weeks until detectable (log scale)", { "text-anchor": "middle" });
    d.forEach(([h10, h50], i) => {
      const y = m.t + i * step + step / 2;
      if (i === n - 1) el("line", { x1: 20, x2: W - m.r, y1: y - step / 2, y2: y - step / 2, class: "grid" }, g);
      txt(g, m.l - 12, y + 4, MEAS_ROWS[i], { "text-anchor": "end", class: i === n - 1 ? "lbl-ink" : "lbl" });
      el("line", { x1: xs(h50), x2: xs(h10), y1: y, y2: y, style: "stroke:var(--axis);stroke-width:2" }, g);
      const a = el("circle", { cx: xs(h50), cy: y, r: 6, class: "d-model", tabindex: 0 }, g), b = el("circle", { cx: xs(h10), cy: y, r: 6, class: "d-naive", tabindex: 0 }, g);
      const html = `<b>${MEAS_ROWS[i]}</b><br>${k.replace("pt", "")}-point lift<br>50/50 test: ${h50.toFixed(1)} weeks<br>10% holdout: ${h10.toFixed(1)} weeks`;
      hov(a, tip, html, xs(h50), y); hov(b, tip, html, xs(h10), y);
    });
  }
  seg("meas-lift", drawMeas); drawMeas("5pt");

  /* §7 Figure 14: bidding */
  const BID = { c: { v: [1.58, 1.68, 3.00], hm: [1.44, 1.51, 2.98], cap: "With constant cost per acquisition, every audience costs the same per new customer. The Villoid-sized copy has 3,176 new customers from October 2019 to March 2020, and the value sent is a calibrated expected 6-month value per first-order band. Five samples give 1.51–1.63× at day 0 and 1.59–1.71× at day 7." },
                d: { v: [1.26, 1.29, 1.73], hm: [1.19, 1.22, 1.71], cap: "With diminishing returns, an audience's acquisitions grow with the square root of its spend, so shifting money to valuable audiences costs more per customer. Five samples give 1.26–1.29× at day 7. Even perfect foresight buys only 1.7×." } };
  function drawBid(k) {
    const d = BID[k], svg = document.getElementById("c-bid"); clear(svg);
    const W = 800, H = 280, m = { l: 52, r: 16, t: 18, b: 48 }, L = ["First order's value (day 0)", "Restated at day 7", "Perfect foresight"], band = (W - m.l - m.r) / 3;
    const g = el("g", {}, svg), tip = tipFor(svg), ys = lin(0, 3.2, H - m.b, m.t);
    yAxis(g, ys, [0, 1, 2, 3], m.l, W - m.r, v => v + "×");
    d.v.forEach((v, i) => {
      const w = Math.min(120, band - 80), x = m.l + i * band + (band - w) / 2, y = ys(v);
      const b = el("path", { d: barV(x, y, w, H - m.b), class: i === 2 ? "b-muted" : i === 1 ? "b-model" : "b-g2", tabindex: 0 }, g);
      txt(g, x + w / 2, y - 7, v.toFixed(2) + "×", { "text-anchor": "middle", class: "lbl-ink" });
      txt(g, x + w / 2, H - m.b + 18, L[i], { "text-anchor": "middle", class: "lbl" });
      hov(b, tip, `<b>${L[i]}</b><br>Villoid size: ${v.toFixed(2)}×<br>H&amp;M: ${d.hm[i].toFixed(2)}×`, x + w / 2, y);
    });
    el("line", { x1: m.l, x2: W - m.r, y1: ys(1), y2: ys(1), class: "ref" }, g);
    txt(g, m.l + 1.5 * band, ys(1) - 6, "flat bids = 1.0×", { "text-anchor": "middle", class: "lbl" });
    el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, g);
    txt(g, (m.l + W - m.r) / 2, H - 6, "conversion value sent to the ad platform", { "text-anchor": "middle" });
    document.getElementById("cap-bid").textContent = d.cap;
  }
  seg("bid-k", drawBid); drawBid("c");

  /* §7 Figure 15: payback */
  function drawPay(k) {
    const cac = +k, PB = { 100: [1, 1, 1], 200: [1, 1, 1], 400: [2, 3, 5] }[cac];
    lineChart(document.getElementById("c-pay"), {
      m: { l: 60, r: 80, t: 16, b: 40 }, xv: [1, 2, 3, 6, 9, 12], x: [0.5, 12.5], xt: [1, 2, 3, 6, 9, 12], y: [0, 1000], yt: [0, 250, 500, 750, 1000], fmt: v => v, dots: true,
      xlabel: "month since the first order", refs: [{ y: cac, label: `CAC ${cac} NOK` }], tipTitle: i => `Month ${[1, 2, 3, 6, 9, 12][i]}`, tipFmt: v => v + " NOK",
      series: [{ name: "2019 Q1", c: "g1", v: [352, 408, 472, 650, 808, 930], label: "Q1" }, { name: "2019 Q2", c: "g2", v: [363, 399, 451, 549, 639, 767], label: "Q2" }, { name: "2019 Q3", c: "g3", v: [297, 328, 362, 428, 515, 613], label: "Q3" }]
    });
    document.getElementById("cap-pay").textContent = (cac === 400 ? `At ${cac} NOK, Q1 pays back in month ${PB[0]}, Q2 in month ${PB[1]} and Q3 in month ${PB[2]}. ` : `At ${cac} NOK every cohort pays back in month 1. The first order's margin covers the cost. `) +
      "This uses the Villoid-sized copy at the same price scale and a 50% margin before returns and shipping, so real payback comes later. In five samples, Q1 pays back 400 NOK in month 2–3 (12-month margin 867–930 NOK), and Q3 in month 4–6 (593–668 NOK). The acquisition cost is assumed, not measured.";
  }
  seg("pay-cac", drawPay); drawPay("400");

  /* §8 Figure 16: engagement simulation */
  (function eng() {
    const E = { ap: [0.852, 0.866, 0.904, 0.949], r5: [20.5, 21.6, 23.3, 26.6], msg: [3738, 3940, 4251, 4851], be: [6.0, 5.2, 3.9, 2.2] }, R = ["none", "0.2", "0.4", "0.6"];
    function small(svg, vals, sel, max, ticks, fmt, title) {
      clear(svg); const W = 400, H = 240, m = { l: 44, r: 10, t: 30, b: 36 }, band = (W - m.l - m.r) / 4, ys = lin(0, max, H - m.b, m.t), g = el("g", {}, svg), tip = tipFor(svg);
      txt(g, m.l, 14, title, { class: "lbl-ink" });
      yAxis(g, ys, ticks, m.l, W - m.r, fmt);
      vals.forEach((v, i) => {
        const w = band - 26, x = m.l + i * band + 13, y = ys(v), b = el("path", { d: barV(x, y, w, H - m.b), class: i === sel ? "b-model" : "b-soft", tabindex: 0 }, g);
        txt(g, x + w / 2, y - 6, fmt(v), { "text-anchor": "middle", class: i === sel ? "lbl-ink" : "lbl" });
        txt(g, x + w / 2, H - m.b + 16, i ? "r = " + R[i] : "today", { "text-anchor": "middle", class: "lbl" });
        hov(b, tip, `<b>${i ? "r = " + R[i] : "No engagement signal"}</b><br>${title}: ${fmt(v)}`, x + w / 2, y);
      });
      el("line", { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: "axis" }, g);
    }
    function draw(k) {
      const i = +k, dd = (a, f) => i ? ` <span class="note">(${a[i] - a[0] >= 0 ? "+" : "−"}${f(Math.abs(a[i] - a[0]))})</span>` : "";
      document.getElementById("eng-out").innerHTML =
        `<div class="ro"><span class="k">Churn PR-AUC</span><span class="v">${E.ap[i].toFixed(3)}${dd(E.ap, v => v.toFixed(3))}</span></div>` +
        `<div class="ro"><span class="k">5% list reaches</span><span class="v">${E.r5[i].toFixed(1)}%${dd(E.r5, v => v.toFixed(1))}</span></div>` +
        `<div class="ro"><span class="k">Message at 10%, per 1,000</span><span class="v">€${(E.msg[i] / 1000).toFixed(1)}k${dd(E.msg, v => "€" + Math.round(v))}</span></div>` +
        `<div class="ro ${i ? "win" : ""}"><span class="k">€5 voucher break-even</span><span class="v">${E.be[i].toFixed(1)}%</span></div>`;
      small(document.getElementById("c-eng1"), E.r5, i, 30, [0, 10, 20, 30], v => v.toFixed(1).replace(".0", "") + "%", "Share of value at risk, 5% list");
      small(document.getElementById("c-eng2"), E.be, i, 7, [0, 2, 4, 6], v => v.toFixed(1) + "%", "Win-back a €5 voucher needs");
    }
    seg("eng-r", draw); draw("2");
  })();

  /* §8 Figure 17: uplift simulation */
  const UP = __UPLIFT__;
  const UP_CAP = {
    "mid-risk": "With mid-risk effects, today's list earns €2,095 per 1,000 contacts, 77% of the oracle's €2,717, and the best model on risk and value earns €2,421. In five samples, today's list earns €2,095–2,180, and the best model €304–339 more. A model of the right shape beats today's list after one wave. The flexible model needs about 8 waves (32 weeks).",
    "risk": "With effects that grow with risk, today's list is already as good as any model on risk and value: it earns €1,363, which is 87% of the oracle's €1,572. Learned models approach it from below. This is one sample.",
    "sleeping dogs": "In the sleeping-dogs case, effects are mid-risk, but 2.2% of customers, the most loyal, are put off by contact. Today's list earns €1,968 (81% of the oracle's €2,441), and the best model on risk and value earns €2,173. In five samples, today's list earns €1,929–2,025, and the best model €194–221 more. The right-shaped model closes most of the gap within four waves (16 weeks). The flexible model does not match today's list within 64 waves."
  };
  function niceTicks(a, b, n) { const span = b - a, step0 = span / n, p = Math.pow(10, Math.floor(Math.log10(step0))), step = [1, 2, 2.5, 5, 10].map(s => s * p).find(s => span / s <= n) || p * 10; const t = []; for (let v = Math.floor(a / step) * step; v <= Math.ceil(b / step) * step + 1e-9; v += step) t.push(Math.round(v)); return t; }
  function drawUp(k) {
    const u = UP[k], orc = u["true uplift (oracle)"];
    const R = [["P(churn) alone", u["P(churn)"], "b-naive"], ["Random", u["random"], "b-muted"], ["Expected lost value (today's list)", u["expected lost value"], "b-model", 1], ["Best model on risk and value", u["best model on risk and value"], "b-g2"], ["True uplift (oracle)", orc, "b-g3"]];
    hbars(document.getElementById("c-up1"), { m: { l: 260, r: 110, t: 8, b: 22 }, max: 3000, xt: [0, 1000, 2000, 3000], xfmt: v => "€" + v.toLocaleString("en"),
      rows: R.map(([lab, v, cls, s]) => ({ label: lab, v, cls, strong: !!s, text: `€${Math.round(v).toLocaleString("en")} · ${Math.round(100 * v / orc)}%`, tip: `<b>${lab}</b><br>€${Math.round(v).toLocaleString("en")} per 1,000 contacts<br>${Math.round(100 * v / orc)}% of the oracle` })) });
    const waves = [1, 2, 4, 8, 16, 32, 64], q = waves.map(w => u[`quadratic, ${w} waves`]), c = waves.map(w => u[`cells, ${w} waves`]);
    const today = u["expected lost value"], best = u["best model on risk and value"];
    const all = q.concat(c, [today, best]), lo = Math.min(...all), hi = Math.max(...all), pad = (hi - lo) * 0.12;
    const yt = niceTicks(lo - pad, hi + pad, 4);
    lineChart(document.getElementById("c-up2"), {
      m: { l: 64, r: 170, t: 14, b: 40 }, xv: waves, xlog: true, x: [0.8, 80], xt: waves, y: [yt[0], yt[yt.length - 1]], yt, fmt: v => "€" + v.toLocaleString("en"), dots: true,
      xlabel: "randomised 4-week waves of history (log scale)", refs: [{ y: today, label: "" }, { y: best, label: "" }], tipTitle: i => `${waves[i]} wave${waves[i] > 1 ? "s" : ""} (${waves[i] * 4} weeks)`, tipFmt: v => "€" + Math.round(v).toLocaleString("en"),
      series: [{ name: "Right shape", c: "g1", v: q }, { name: "Flexible", c: "g3", v: c }]
    });
    const svg = document.getElementById("c-up2"), vb = svg.viewBox.baseVal, ys = lin(yt[0], yt[yt.length - 1], vb.height - 40, 14), g2 = svg.querySelector("g");
    const close = Math.abs(ys(today) - ys(best)) < 14;
    txt(g2, vb.width - 165, ys(best) + 4 - (close ? 7 : 0), close ? "today's list = best" : "best on risk and value", { class: "lbl" });
    if (!close) txt(g2, vb.width - 165, ys(today) + 4, "today's list", { class: "lbl" });
    document.getElementById("cap-up").textContent = UP_CAP[k];
  }
  seg("up-shape", drawUp); drawUp("mid-risk");

  /* §9 Figure 18: worth to Villoid (PAGE_FIGURES rows 11, 12, 14; CASE_NUMBERS §9, §12) */
  (function worth() {
    const SH = { email: [0.43, 0.86, 1.73], social: [0.47, 1.31, 3.49], ceil: [1.20, 2.41, 4.82] };
    const EUR = { email: [7.4, 14.8, 29.6], social: [8.0, 22.5, 59.7], ceil: [31.7, 63.6, 127.3] };
    const NOTE = { email: "Two emails, net of an assumed 35% returns, consented customers only.",
                   social: "As before, plus paid social at €1 per reached customer for those without consent, only where it pays.",
                   ceil: "Upper bound: everyone emailable and no returns. A share of gross revenue, applied to reported revenue." };
    let wi = 1, reach = "email";
    const $ = id => document.getElementById(id), rev = $("v-rev"), gm = $("v-gm");
    const f1 = v => v.toLocaleString("en", { maximumFractionDigits: 1, minimumFractionDigits: 1 });
    function calc() {
      const R = Math.max(0, +rev.value || 0), m = Math.max(0, Math.min(100, +gm.value || 0)), sh = SH[reach][wi], out = R * sh / 100 * m / 50;
      $("v-out").textContent = f1(out) + " MNOK";
      $("v-share").textContent = sh.toFixed(2) + "%";
      $("v-eur").textContent = "€" + EUR[reach][wi].toFixed(1) + "k a year";
      $("v-ebit").textContent = Math.round(out / 47.6 * 100) + "%";
      $("v-form").textContent = `${f1(R)} × ${sh.toFixed(2)}% × ${m.toFixed(1)} ÷ 50`;
      $("v-note").textContent = NOTE[reach];
    }
    seg("v-w", k => { wi = +k; calc(); }); seg("v-reach", k => { reach = k; calc(); });
    [rev, gm].forEach(i => i.addEventListener("input", calc)); calc();
  })();
