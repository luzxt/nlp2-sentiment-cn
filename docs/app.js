(function () {
  "use strict";

  var BASE = "model/";
  var MAX_LEN = 256;
  var OCCLUSION_CAP = 120;
  var V = null;   // { meta, stoi, emb, convs, fcW, fcB }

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

  // Embedding -> 3 x Conv1d -> relu -> global max pool -> FC -> softmax.
  // Mirrors src/models.py TextCNN exactly, including the zero-padded tail.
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
      var k = K[ki], W = V.convs[ki].w, B = V.convs[ki].b;
      var tEnd = Math.min(T - 1, len + k - 2);
      for (var f = 0; f < F; f++) {
        var best = -Infinity;
        var wOff = f * E * k;
        for (var t = 0; t <= tEnd; t++) {
          var acc = B[f];
          for (var ee = 0; ee < E; ee++) {
            var wBase = wOff + ee * k, xBase = t * E + ee;
            for (var kk = 0; kk < k; kk++) {
              var wv = W[wBase + kk], xv = x[xBase + kk * E];
              if (wv !== 0 && xv !== 0) acc += wv * xv;
            }
          }
          if (acc > best) best = acc;
        }
        if (B[f] > best) best = B[f];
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

  // leave-one-character-out: how much p(positive) drops when a char is replaced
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
        if (cur && i === cur.end + 1 && cur.sign === sign) { cur.end = i; cur.sum += Math.abs(a); cur.text += chars[i]; }
        else { cur = { start: i, end: i, sum: Math.abs(a), text: chars[i], sign: sign }; runs.push(cur); }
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

  var els = {};
  function $(id) { return document.getElementById(id); }

  function renderEmpty() {
    els.result.innerHTML =
      '<div class="placeholder"><div class="big">结果会显示在这里</div>' +
      '<div>点「判断」后会显示一条红黄绿刻度，指针越靠右越像好评</div></div>';
  }

  function render(text, r) {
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
      '<h2 style="margin-top:24px;font-size:17px">关键词</h2>' +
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
    render(text, r);
    els.timing.textContent = "本机浏览器推理，用时 " + (ms < 1 ? "不到 1" : ms.toFixed(0)) + " 毫秒。";
  }

  async function loadModel(progress) {
    var say = progress || function () {};
    say("正在加载模型（约 2.6 MB）…");
    var meta = await fetch(BASE + "meta.json").then(function (r) { return r.json(); });
    var vocab = await fetch(BASE + "vocab.json").then(function (r) { return r.json(); });
    var buf = await fetch(BASE + "textcnn_char.bin").then(function (r) { return r.arrayBuffer(); });
    var all = new Float32Array(buf);
    var stoi = new Map();
    for (var i = 0; i < vocab.itos.length; i++) stoi.set(vocab.itos[i], i);
    var off = 0, convs = [], embSize = 0, fcW = null, fcB = null;
    var layout = meta.layout;
    for (var j = 0; j < layout.length; j++) {
      var it = layout[j], n = it.floats;
      var view = all.subarray(off, off + n);
      off += n;
      if (it.name === "embedding.weight") embSize = n;
      else if (/^convs\.(\d+)\.weight$/.test(it.name)) convs[+it.name.match(/\d+/)[0]] = { w: view, b: null };
      else if (/^convs\.(\d+)\.bias$/.test(it.name)) convs[+it.name.match(/\d+/)[0]].b = view;
      else if (it.name === "fc.weight") fcW = view;
      else if (it.name === "fc.bias") fcB = view;
    }
    V = { meta: meta, stoi: stoi, emb: all.subarray(0, embSize), convs: convs, fcW: fcW, fcB: fcB };
    say("模型已就绪（" + (buf.byteLength / 1048576).toFixed(1) + " MB，全部在浏览器里跑）。");
    return V;
  }

  var EXAMPLES = [
    "包装很严实，物流也快，就是容量比想象中小一点",
    "质量很好，下次还会买",
    "质量差，用两天就坏了",
    "客服态度太敷衍了，退货还推来推去",
    "还行吧，一般般，凑合用",
    "这个价位不能要求太多，凑合看看"
  ];

  document.addEventListener("DOMContentLoaded", function () {
    window.__sentiment = { forward: forward, ready: function () { return !!V; }, load: loadModel };
    els.input = $("text");
    els.result = $("result");
    els.timing = $("timing");
    if (!els.input) { loadModel().catch(function () {}); return; }
    renderEmpty();
    var box = $("examples");
    EXAMPLES.forEach(function (t) {
      var b = document.createElement("button");
      b.className = "chip"; b.type = "button"; b.textContent = t;
      b.addEventListener("click", function () { els.input.value = t; judge(); });
      box.appendChild(b);
    });
    $("judge").addEventListener("click", judge);
    $("clear").addEventListener("click", function () { els.input.value = ""; renderEmpty(); els.input.focus(); });
    els.input.addEventListener("keydown", function (e) {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") judge();
    });
    loadModel(function (msg) { els.timing.textContent = msg; }).then(function () {
      els.input.value = EXAMPLES[0];
      judge();
    }).catch(function (err) {
      els.timing.innerHTML = '<span class="err">模型加载失败：' + esc(err && err.message || err) +
        "。请确认 model/ 目录里的三个文件都在。</span>";
    });
  });
})();
