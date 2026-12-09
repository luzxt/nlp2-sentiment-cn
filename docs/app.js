(function () {
  "use strict";

  var BASE = "model/";
  var MAX_LEN = 256;
  var OCCLUSION_CAP = 120;
  var BATCH_CAP = 500;
  var V = null;
  var B = null;

  /* ---------------- inference engine (mirrors src/models.py TextCNN) ---------------- */

  function softmax2(a, b) {
    var m = Math.max(a, b);
    var ea = Math.exp(a - m), eb = Math.exp(b - m);
    return [ea / (ea + eb), eb / (ea + eb)];
  }

  function encode(text) {
    var chars = Array.from(String(text || ""));
    if (chars.length > MAX_LEN) chars = chars.slice(0, MAX_LEN);
    var ids = new Int32Array(MAX_LEN);
    for (var i = 0; i < chars.length; i++) {
      var id = V.stoi.get(chars[i]);
      ids[i] = (id === undefined) ? V.meta.unk_id : id;
    }
    return { chars: chars, ids: ids };
  }

  function probsOf(ids, len) {
    var E = V.meta.embed_dim, F = V.meta.num_filters, K = V.meta.kernels;
    var emb = V.emb;
    var T = MAX_LEN - Math.max.apply(null, K) + 1;
    var pooled = new Float64Array(F * K.length);
    var x = new Float64Array(MAX_LEN * E);
    for (var i = 0; i < Math.min(len, MAX_LEN); i++) {
      var off = ids[i] * E;
      for (var e = 0; e < E; e++) x[i * E + e] = emb[off + e];
    }
    var gi = 0;
    for (var ki = 0; ki < K.length; ki++) {
      var k = K[ki], W = V.convs[ki].w, Bc = V.convs[ki].b;
      var tEnd = Math.min(T - 1, len + k - 2);
      for (var f = 0; f < F; f++) {
        var best = -Infinity;
        var wOff = f * E * k;
        for (var t = 0; t <= tEnd; t++) {
          var acc = Bc[f];
          for (var ee = 0; ee < E; ee++) {
            var wBase = wOff + ee * k, xBase = t * E + ee;
            for (var kk = 0; kk < k; kk++) {
              var wv = W[wBase + kk], xv = x[xBase + kk * E];
              if (wv !== 0 && xv !== 0) acc += wv * xv;
            }
          }
          if (acc > best) best = acc;
        }
        if (Bc[f] > best) best = Bc[f];
        pooled[gi++] = best > 0 ? best : 0;
      }
    }
    var s0 = V.fcB[0], s1 = V.fcB[1];
    for (var d = 0; d < pooled.length; d++) {
      s0 += V.fcW[d] * pooled[d];
      s1 += V.fcW[pooled.length + d] * pooled[d];
    }
    return softmax2(s0, s1);
  }

  function forward(text) {
    var enc = encode(text);
    var len = enc.chars.length;
    if (!len) return { chars: [], probs: [0.5, 0.5], attr: new Float64Array(0), maxAbs: 1 };
    var base = probsOf(enc.ids, len);
    var n = Math.min(len, OCCLUSION_CAP);
    var attr = new Float64Array(len);
    var maxAbs = 0;
    var probe = new Int32Array(enc.ids);
    for (var i = 0; i < n; i++) {
      var keep = probe[i];
      probe[i] = V.meta.unk_id;
      var p = probsOf(probe, len)[1];
      probe[i] = keep;
      attr[i] = base[1] - p;
      if (Math.abs(attr[i]) > maxAbs) maxAbs = Math.abs(attr[i]);
    }
    return { chars: enc.chars, probs: base, attr: attr, maxAbs: maxAbs || 1 };
  }

  function zones(p) {
    if (p < 0.35) return { key: "bad", name: "差评", line: "这条评价偏负面。" };
    if (p > 0.65) return { key: "good", name: "好评", line: "这条评价偏正面。" };
    return { key: "mid", name: "中评", line: "这条评论两边都像，模型拿不准。" };
  }

  function mergeRuns(chars, attr, maxAbs, limit) {
    var thr = maxAbs * 0.10;
    var runs = [], cur = null;
    for (var i = 0; i < chars.length; i++) {
      var a = attr[i];
      var usable = Math.abs(a) >= thr && /[^\s，。！？、,.!?;；:：()（）"']/.test(chars[i]);
      if (usable) {
        var sign = a >= 0 ? 1 : -1;
        if (cur && i === cur.end + 1 && cur.sign === sign) {
          cur.end = i; cur.sum += Math.abs(a); cur.text += chars[i];
        } else {
          cur = { start: i, end: i, sum: Math.abs(a), text: chars[i], sign: sign };
          runs.push(cur);
        }
      } else { cur = null; }
    }
    runs = runs.filter(function (r) { return r.text.length <= 8; });
    runs.sort(function (a, b) { return b.sum - a.sum; });
    var seen = {}, out = [];
    for (var j = 0; j < runs.length && out.length < limit; j++) {
      if (seen[runs[j].text]) continue;
      seen[runs[j].text] = 1; out.push(runs[j]);
    }
    return out;
  }

  function esc(s) {
    return String(s).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }

  function evidenceHTML(chars, attr, maxAbs) {
    var html = "";
    for (var i = 0; i < chars.length; i++) {
      var ch = esc(chars[i]);
      var ratio = Math.abs(attr[i]) / maxAbs;
      if (ratio < 0.12) { html += ch; continue; }
      var alpha = 0.12 + 0.55 * Math.min(1, ratio);
      var rgb = attr[i] >= 0 ? "4,120,87" : "185,28,28";
      html += '<span style="background:rgba(' + rgb + "," + alpha.toFixed(2) + ')">' + ch + "</span>";
    }
    return html;
  }

  function loadModel() {
    return fetch(BASE + "meta.json", { cache: "force-cache" })
      .then(function (r) { return r.json(); })
      .then(function (meta) {
        return Promise.all([
          fetch(BASE + "textcnn_char.bin", { cache: "force-cache" }).then(function (r) { return r.arrayBuffer(); }),
          fetch(BASE + "vocab.json", { cache: "force-cache" }).then(function (r) { return r.json(); })
        ]).then(function (res) {
          var buf = res[0], vocab = res[1].itos || res[1];
          var off = 0;
          function take(n) { var a = new Float32Array(buf, off, n); off += n * 4; return a; }
          var emb = take(meta.vocab_size * meta.embed_dim);
          var convs = meta.kernels.map(function (k) {
            var w = take(meta.num_filters * meta.embed_dim * k);
            var b = take(meta.num_filters);
            return { k: k, w: w, b: b };
          });
          var fcW = take(meta.num_classes * meta.num_filters * meta.kernels.length);
          var fcB = take(meta.num_classes);
          var stoi = new Map();
          for (var i = 0; i < vocab.length; i++) stoi.set(vocab[i], i);
          V = { meta: meta, stoi: stoi, emb: emb, convs: convs, fcW: fcW, fcB: fcB };
          return V;
        });
      });
  }

  /* ---------------- panel rendering ---------------- */

  function $(id) { return document.getElementById(id); }

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }

  function table(node, head, rows, rowClass) {
    node.innerHTML = "";
    var thead = el("thead"), tr = el("tr");
    head.forEach(function (h) { tr.appendChild(el("th", null, h)); });
    thead.appendChild(tr); node.appendChild(thead);
    var tb = el("tbody");
    rows.forEach(function (cells, i) {
      var r = el("tr");
      if (rowClass && rowClass(i)) r.className = rowClass(i);
      cells.forEach(function (c) {
        var td = el("td", null, null);
        if (c && typeof c === "object") {
          if (c.num !== undefined) { td.className = "num"; td.textContent = c.num; }
          else if (c.mono !== undefined) { td.className = "mono"; td.textContent = c.mono; }
          else td.textContent = c.text;
        } else td.textContent = c;
        r.appendChild(td);
      });
      tb.appendChild(r);
    });
    node.appendChild(tb);
  }

  function fmt(n) { return n === null || n === undefined ? "—" : String(n); }

  function renderStatic() {
    table($("files-table"), ["文件", "用途", "行数", "大小", "指纹"],
      B.files.map(function (f) { return [f.name, f.role, f.rows ? f.rows.toLocaleString("en-US") : "—", f.size, { mono: f.sha }]; }));

    table($("splits-table"), ["切分", "条数", "差评 / 好评", "长度分位（50/90/最大）", "截断率"],
      B.splits.map(function (s) {
        return [s.name, { num: s.rows.toLocaleString("en-US") }, s.neg.toLocaleString("en-US") + " / " + s.pos.toLocaleString("en-US"),
                s.p50 + " / " + s.p90 + " / " + s.max, s.trunc];
      }));
    $("splits-note").textContent = "长度按字符算；截断率是超过 256 字、训练时只读前 256 个字的比例。";

    table($("checks-table"), ["对比", "重复条数", "重复率"],
      [["训练 vs 验证", "0", "0%"], ["训练 vs 测试", "0", "0%"], ["验证 vs 测试", "0", "0%"]]);

    table($("epoch-table"), ["轮次", "训练损失", "验证准确率", "验证综合 F1", "耗时（秒）", "当轮最好"],
      B.main_run.epochs.map(function (e) {
        return ["第 " + e.epoch + " 轮", e.loss.toFixed(4), e.dev_acc.toFixed(4),
                e.dev_f1.toFixed(4), e.sec.toFixed(1), e.best ? "是" : ""];
      }), function (i) { return B.main_run.epochs[i].best; });
    $("epoch-note").textContent = "第 2 轮验证最好（0.9397），之后继续训练验证反而回落，所以最终取第 2 轮的权重。";

    table($("weights-table"), ["文件", "结构", "参数量", "测试准确率", "对应训练"],
      B.weights.map(function (w) {
        return [w.file, w.arch, { num: w.params.toLocaleString("en-US") }, w.acc.toFixed(4), w.run.split("/")[1]];
      }));

    B.weights.forEach(function (w, i) {
      var node = $("w-detail-" + i);
      if (!node) return;
      var rows = [
        ["文件大小", w.bytes], ["指纹", w.sha], ["结构", w.arch + (w.attn ? " + 注意力" : "")],
        ["参数量", w.params.toLocaleString("en-US")], ["词表大小", w.vocab.toLocaleString("en-US")],
        ["向量维度", String(w.dim)], ["最大长度", String(w.max_len)],
        ["测试准确率", w.acc.toFixed(4)], ["综合 F1", w.f1.toFixed(4)],
        ["验证综合 F1", w.dev.toFixed(4)], ["测试条数", String(w.n)]
      ];
      node.innerHTML = '<div class="cap">' + esc(w.id) + "</div>";
      var wrap = el("div", "tbl-wrap"), t = el("table", "tbl");
      var tb = el("tbody");
      rows.forEach(function (r) {
        var tr = el("tr");
        tr.appendChild(el("td", null, r[0]));
        var td = el("td", r[0] === "指纹" ? "mono" : null, null);
        td.textContent = r[1];
        tr.appendChild(td);
        tb.appendChild(tr);
      });
      t.appendChild(tb); wrap.appendChild(t); node.appendChild(wrap);
    });

    var tm = B.main_run.test;
    var pc = tm.per_class || {};
    table($("test-table"), ["类别", "精确率", "召回率", "综合 F1", "条数"],
      ["0", "1"].filter(function (k) { return pc[k]; }).map(function (k) {
        var d = pc[k];
        return [k === "0" ? "差评" : "好评", d.precision.toFixed(4), d.recall.toFixed(4),
                d.f1.toFixed(4), { num: String(d.support) }];
      }));

    var cm = tm.confusion_matrix || [[0, 0], [0, 0]];
    table($("cm-table"), ["", "判为差评", "判为好评"],
      [["真实差评", { num: String(cm[0][0]) }, { num: String(cm[0][1]) }],
       ["真实好评", { num: String(cm[1][0]) }, { num: String(cm[1][1]) }]]);

    var dsCN = { main: "主线", jd_3class: "京东三类", jd_3class_weighted: "京东三类（加权）" };
    table($("compare-table"), ["对应训练", "结构", "种子", "最佳轮", "验证 F1", "测试准确率", "综合 F1", "数据集"],
      B.compare.map(function (r) {
        return [r.run, r.model, r.seed, r.best, r.dev.toFixed(4), r.acc.toFixed(4), r.test.toFixed(4),
                dsCN[r.dataset] || r.dataset];
      }));
  }

  /* ---------------- navigation ---------------- */

  function route() {
    var idx = parseInt((location.hash || "").replace("#", ""), 10);
    if (isNaN(idx) || idx < 0 || idx > 5) idx = 5;
    var panels = document.querySelectorAll(".panel");
    for (var i = 0; i < panels.length; i++) panels[i].classList.toggle("active", i === idx);
    var btns = document.querySelectorAll(".nav-btn");
    for (var j = 0; j < btns.length; j++) btns[j].classList.toggle("active", Number(btns[j].dataset.panel) === idx);
    window.scrollTo({ top: 0, behavior: "instant" in window ? "instant" : "auto" });
  }

  /* ---------------- single review ---------------- */

  var els = {};

  function renderEmpty() {
    els.result.innerHTML =
      '<div class="placeholder"><div class="big">结果会显示在这里</div>' +
      "<div>点「判断」后会显示一条红黄绿刻度，指针越靠右越像好评</div></div>";
  }

  function render(r) {
    var p = r.probs[1];
    var z = zones(p);
    var pct = Math.round(p * 100);
    var runs = mergeRuns(r.chars, r.attr, r.maxAbs, 4);
    var want = z.key === "good" ? 1 : (z.key === "bad" ? -1 : 0);
    var picked = runs.filter(function (x) { return want === 0 || x.sign === want; });
    if (!picked.length) picked = runs;
    runs = picked;
    var tags = runs.map(function (x) { return '<span class="tag-item">' + esc(x.text) + "</span>"; }).join("");
    if (!tags) tags = '<span class="small">这句话没有哪一个字特别关键。</span>';
    els.result.innerHTML =
      '<span class="badge ' + z.key + '">' + z.name + "</span>" +
      '<div class="sentence">' + esc(z.line) + "</div>" +
      '<div class="small">好评概率 <span class="score">' + pct + "%</span> · 差评概率 <span class=\"score\">" + (100 - pct) + "%</span></div>" +
      '<div class="gauge-block"><div class="gauge"><div class="pointer" id="pointer" style="left:50%"></div></div>' +
      '<div class="scale"><span>差评</span><span>中评</span><span>好评</span></div></div>' +
      '<div class="sub">关键词</div>' +
      '<div class="tags">' + tags + "</div>" +
      '<details><summary>模型看的是哪几个字</summary><div class="body">' +
      '<div class="evidence">' + evidenceHTML(r.chars, r.attr, r.maxAbs) + "</div>" +
      '<div class="note">绿色偏好评、红色偏差评；颜色越深，去掉这个字后判断变化越大。</div>' +
      "</div></details>";
    var pointer = $("pointer");
    if (pointer) requestAnimationFrame(function () { pointer.style.left = pct + "%"; });
  }

  function judge() {
    var text = els.input.value.trim();
    if (!text) { els.result.innerHTML = '<div class="err">先写一句评论再点判断。</div>'; return; }
    if (!V) { els.result.innerHTML = '<div class="err">模型还在加载，稍等一下。</div>'; return; }
    var t0 = performance.now();
    var r = forward(text);
    var ms = performance.now() - t0;
    render(r);
    els.timing.textContent = "本机浏览器推理，用时 " + (ms < 1 ? "不到 1" : Math.round(ms)) + " 毫秒。";
  }

  /* ---------------- batch ---------------- */

  function batchJudge() {
    if (!V) { $("batch-note").textContent = "模型还在加载，稍等一下。"; return; }
    var lines = $("batch-text").value.split(/\r?\n/).map(function (s) { return s.trim(); })
      .filter(function (s) { return s.length > 0; });
    var out = $("batch-out");
    if (!lines.length) { out.innerHTML = '<div class="err">先粘贴几条评论，一行一条。</div>'; return; }
    var limited = lines.length > BATCH_CAP;
    if (limited) lines = lines.slice(0, BATCH_CAP);
    var t0 = performance.now();
    var rows = lines.map(function (t) {
      var r = forward(t);
      var z = zones(r.probs[1]);
      return [t, z.name, Math.round(r.probs[1] * 100) + "%"];
    });
    var ms = Math.round(performance.now() - t0);
    var counts = { 好评: 0, 中评: 0, 差评: 0 };
    rows.forEach(function (r) { counts[r[1]] += 1; });
    out.innerHTML = '<div class="sub">共 ' + rows.length + " 条：好评 " + counts["好评"] +
      " 条，中评 " + counts["中评"] + " 条，差评 " + counts["差评"] + " 条</div>";
    var wrap = el("div", "tbl-wrap"), t = el("table", "tbl");
    table(t, ["评论内容", "判断", "偏向"], rows);
    wrap.appendChild(t); out.appendChild(wrap);
    $("batch-note").textContent = "已判断 " + rows.length + " 条，用时 " + (ms < 1 ? "不到 1" : ms) + " 毫秒。" +
      (limited ? "（超出的部分没有判断）" : "");
    window.__batchRows = rows;
    $("batch-dl").disabled = false;
  }

  function downloadBatch() {
    var rows = window.__batchRows || [];
    if (!rows.length) return;
    var csv = "\ufeff评论内容,判断,偏向\n" + rows.map(function (r) {
      return '"' + r[0].replace(/"/g, '""') + '",' + r[1] + "," + r[2];
    }).join("\n");
    var blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    var a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "batch_result.csv";
    document.body.appendChild(a); a.click(); a.remove();
  }

  /* ---------------- boot ---------------- */

  var EXAMPLES = [
    "包装很严实，物流也快，就是容量比想象中小一点",
    "质量很好，下次还会买",
    "质量差，用两天就坏了",
    "客服态度太敷衍了，退货还推来推去",
    "还行吧，一般般，凑合用",
    "这个价位不能要求太多，凑合看看"
  ];

  function boot() {
    els.input = $("text");
    els.result = $("result");
    els.timing = $("timing");
    if (!els.input) { loadModel().catch(function () {}); return; }
    var navs = document.querySelectorAll(".nav-btn");
    for (var i = 0; i < navs.length; i++) {
      navs[i].addEventListener("click", function () {
        location.hash = "#" + this.dataset.panel;
      });
    }
    window.addEventListener("hashchange", route);
    route();

    renderEmpty();
    var box = $("examples");
    EXAMPLES.forEach(function (t) {
      var b = el("button", "chip", t);
      b.type = "button";
      b.addEventListener("click", function () { els.input.value = t; judge(); });
      box.appendChild(b);
    });
    $("judge").addEventListener("click", judge);
    $("clear").addEventListener("click", function () { els.input.value = ""; renderEmpty(); els.input.focus(); });
    els.input.addEventListener("keydown", function (e) {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") judge();
    });
    $("batch-run").addEventListener("click", batchJudge);
    $("batch-clear").addEventListener("click", function () {
      $("batch-text").value = ""; $("batch-out").innerHTML = "";
      $("batch-note").textContent = "一次最多 500 条；全部在你的浏览器里算，不联网。";
      $("batch-dl").disabled = true; window.__batchRows = null;
    });
    $("batch-dl").addEventListener("click", downloadBatch);

    fetch("data/bundle.json", { cache: "force-cache" })
      .then(function (r) { return r.json(); })
      .then(function (b) { B = b; renderStatic(); })
      .catch(function (err) {
        var t = $("files-table");
        if (t) t.innerHTML = '<tbody><tr><td class="err">清单加载失败：' + esc(err.message || err) + "</td></tr></tbody>";
      });

    loadModel().then(function () {
      els.timing.textContent = "模型就绪，全部在浏览器里跑。";
      if (!els.input.value) { els.input.value = EXAMPLES[0]; judge(); }
    }).catch(function (err) {
      els.timing.innerHTML = '<span class="err">模型加载失败：' + esc(err && err.message || err) +
        "。请确认 model/ 目录里的三个文件都在。</span>";
    });
  }

  document.addEventListener("DOMContentLoaded", boot);
  window.__sentiment = { forward: forward, ready: function () { return !!V; }, load: loadModel };
})();
