"use strict";
/* neuralnet.cpp Web UI —— 前端
*
* 结构（与 gui_web/schema.py 对应）：
*   S.boot      服务端下发的页面/字段/决策域定义（唯一真源）
*   S.values    当前页面的取值（按字段 name 存；localStorage 持久化）
*   S.layouts   每个训练页的逐层排布（arch_layout 的层列表视图）
*
* 原则：
*   · 参数语义只写在 schema.py；这里只负责"渲染 / 摘要 / 派生量 / 校验"；
*   · 折叠态 summary 显示**当前取值摘要**（折叠=压缩信息，不是隐藏）；
*   · 命令预览一律问服务端（_build_command 是语义真源，前端不复制）。
*/

const TOKEN = new URLSearchParams(location.search).get("token") || "";
const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, cls, text) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
};

const S = {
  boot: null,
  pages: {},
  page: null,
  values: {},          // page -> {field: value}
  layouts: {},         // page -> [{share, kv}]
  device: "CPU",
  running: false,
  es: null,
  charts: [],
  metrics: new Map(),
  chat: { turns: [], pending: null, system: "" },
  experimental: {},
  artifact: null,
  previewTimer: 0,
  resync: { id: "", tries: 0 },   // 断流重连计数（同一个 run 反复失败就停手）
  resumed: false,                 // 当前这次显示是"重开页面接上"的，不是本页发起的
};

/* ════════════════════════════════════════════════════════════
*  API
* ════════════════════════════════════════════════════════════ */
async function api(path, body) {
  const url = path + (path.includes("?") ? "&" : "?") + "token=" + encodeURIComponent(TOKEN);
  const opt = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  const res = await fetch(url, opt);
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { data = null; }
  if (!res.ok) throw new Error((data && data.error) || res.status + " " + res.statusText);
  return data;
}

/* ════════════════════════════════════════════════════════════
*  取值
* ════════════════════════════════════════════════════════════ */
function pageValues(key) {
  if (!S.values[key]) {
    const copy = {};
    for (const f of S.pages[key].fields) copy[f.name] = f.default;
    // 从本地存储恢复上次的取值（配方不丢）
    try {
      const saved = JSON.parse(localStorage.getItem("nn.values." + key) || "{}");
      for (const k of Object.keys(saved)) if (k in copy) copy[k] = saved[k];
      if (key === "text_train" && saved.model_type === "rapt" && !copy.arch_layout) {
        copy.arch_layout = Array(Math.max(1, Math.min(64, Number(copy.num_layers) || 4))).fill("rla").join(",");
        copy.positional_encoding = "rope";
      }
    } catch { /* 忽略损坏的缓存 */ }
    S.values[key] = copy;
  }
  return S.values[key];
}
function saveValues(key) {
  try { localStorage.setItem("nn.values." + key, JSON.stringify(S.values[key])); } catch { /* 配额满就放弃 */ }
}
function fieldOf(name) {
  return S.page.fields.find((f) => f.name === name) || null;
}
function val(name, fallback = "") {
  const v = pageValues(S.page.key)[name];
  return v === undefined || v === null ? fallback : v;
}
function numVal(name, fallback = 0) {
  const n = Number(String(val(name)).trim());
  return Number.isFinite(n) && String(val(name)).trim() !== "" ? n : fallback;
}
function setVal(name, value) {
  pageValues(S.page.key)[name] = value;
  saveValues(S.page.key);
  schedulePreview();
  refreshSummaries();
}

/* ════════════════════════════════════════════════════════════
*  显隐 / 独占锁（规则与 schema.PageSpec.is_active 同构）
* ════════════════════════════════════════════════════════════ */
function isActive(f) {
  if (f.mode && S.page.mode && f.mode !== S.page.mode) return false;
  const g = f.group;
  if (!g) return true;
  const arch = String(val("arch", ""));
  const sched = String(val("lr_schedule", ""));
  const manual = !!val("precision_manual", false);
  switch (g) {
    case "mlp": return arch === "mlp";
    case "tf": return arch === "transformer";
    case "cnn": return arch === "cnn";
    case "place": return arch === "transformer" || arch === "cnn";
    case "sched": return sched !== "fixed";
    case "cosine": return sched === "cosine";
    case "step_cosine": return sched === "step_cosine";
    case "prec_slots": return manual;
    case "input_single": return String(val("input_method", "单个文件")) === "单个文件";
    case "input_dir": return String(val("input_method")) === "目录";
    default: return true;
  }
}

/** 独占锁：某字段有值 ⇒ 它决定的行失效（禁用 + 给出理由） */
function locks() {
  const out = new Map();
  for (const f of S.page.fields) {
    if (!f.excludes.length) continue;
    const raw = val(f.name);
    const filled = typeof raw === "boolean" ? raw : String(raw ?? "").trim() !== "";
    if (!filled) continue;
    for (const name of f.excludes) if (!out.has(name)) out.set(name, f.label || f.name);
  }
  // 断点续训：形状/配方/计数器由断点决定
  if (S.page.key === "text_train") {
    const role = S.values.text_train.__resumeRole;
    if (role === "checkpoint") {
      // ckptForbidden 是「页面键 → 字段名列表」的字典：必须按当前页取，
      // 直接迭代对象会抛 TypeError，令此后每次 setVal/refreshSummaries 全部失败
      const forb = (S.boot.ckptForbidden || {})[S.page.key] || [];
      for (const name of forb) {
        if (!out.has(name)) out.set(name, "断点续训（.nnckpt）");
      }
    }
  }
  return out;
}

/* ════════════════════════════════════════════════════════════
*  摘要（折叠态显示当前取值，而不是只显示标题）
* ════════════════════════════════════════════════════════════ */
const base = (p) => String(p || "").split(/[\\/]/).pop() || "";

function summaryFor(domainId) {
  const k = S.page.key;
  const v = (n, d = "") => val(n, d);
  if (k === "text_train") {
    switch (domainId) {
      case "io": {
        const data = base(v("text_file")) || "未选数据集";
        const epochs = numVal("epochs", 0), steps = numVal("max_steps", 0);
        return `${data} · 存到 ${base(v("save_path")) || "未指定"} · ${epochs || "不限"} 轮${steps ? " / 封顶 " + steps + " 步" : ""}`;
      }
      case "arch": {
        const layers = layoutFor(k);
        const rla = layers.filter((l) => l.rla).length;
        const share = layers.filter((l) => l.share).length;
        const gqa = layers.filter((l) => !l.share && l.kv).length;
        const win = layers.filter((l) => l.win).length;
        return `${layers.length} 层 · d${numVal("d_model", 0)} · ${numVal("num_heads", 0)} 头 · d_ff ${numVal("d_ff", 0)}`
          + ` · seq ${numVal("seq_len", 0)} · ${v("positional_encoding")} · ${v("activation")}`
          + (rla ? ` · RLA ${rla} 层` : "") + (share ? ` · CLA ${share} 层` : "") + (gqa ? ` · GQA ${gqa} 层` : "")
          + (win ? ` · 窗 ${win} 层` : "");
      }
      case "batch": {
        const b = numVal("batch_size", 0), a = numVal("accum_steps", 1) || 1;
        return `batch ${b} = micro ${Math.floor(b / a)} × accum ${a} · 每步 ${(b * numVal("seq_len", 0)).toLocaleString()} token`;
      }
      case "optim": {
        const clip = numVal("max_norm", 0);
        return `${v("optimizer")} · lr ${v("lr")} · ${v("lr_schedule")}${clip ? " · 裁剪 " + clip : ""}`;
      }
      case "vram":
        return `${v("precision_preset")} · 检查点 ${numVal("checkpoint_every", 0) || "关"}`
          + ` · offload ${v("activation_offload_var") ? "开" : "关"}`;
      case "debug":
        return `日志 ${v("log_interval")} 步 · 存断点 ${v("save_interval")} 步${v("grad_log_var") ? " · 梯度日志" : ""}`;
    }
  }
  if (k === "mnist_train") {
    const arch = String(v("arch"));
    switch (domainId) {
      case "io": return `${base(v("dataset")) || "未选目录"} · 存到 ${base(v("save_path")) || "未指定"} · ${numVal("epochs", 0)} 轮`;
      case "arch":
        if (arch === "mlp") return `MLP · ${v("layer_dims")} · 归一化 ${v("norm")}`;
        if (arch === "cnn") return `CNN · 通道 ${v("cnn_channels")} · 核 ${v("cnn_kernels")} → FC ${v("cnn_fc")}`;
        return `ViT · d${numVal("d_model", 0)} · ${numVal("num_heads", 0)} 头 · ${numVal("num_layers", 0)} 层 · patch ${v("patch_size")}`;
      case "batch": return `batch ${v("batch_size")} · ${v("shuffle_steps") ? "每轮打乱" : "顺序固定"}`;
      case "optim": {
        const clip = numVal("max_norm", 0);
        return `${v("optimizer")} · lr ${v("lr")} · ${v("lr_schedule")}${clip ? " · 裁剪 " + clip : ""}`;
      }
      case "vram": return `${v("precision_preset")}`;
      case "debug": return "实验性选项";
    }
  }
  // 单域页面：拼一条通用摘要（只列已填的非默认项）
  const filled = S.page.fields
    .filter((f) => f.domain === domainId && !f.uiOnly && f.kind !== "virtual")
    .filter((f) => {
      const cur = val(f.name);
      return String(cur ?? "").trim() !== "" && String(cur) !== String(f.default);
    })
    .slice(0, 4)
    .map((f) => `${f.label} ${String(val(f.name)).slice(0, 28)}`);
  if (filled.length) return filled.join(" · ");
  const pick = S.page.fields.find((f) => f.kind === "file" || f.kind === "dir");
  return pick ? (base(val(pick.name)) || "未选择") : "";
}

/* ════════════════════════════════════════════════════════════
*  渲染：导航 / 页面 / 卡片
* ════════════════════════════════════════════════════════════ */
function renderNav() {
  const nav = $("#nav");
  nav.innerHTML = "";
  for (const group of S.boot.nav) {
    nav.append(el("div", "group", group.group));
    for (const key of group.pages) {
      const btn = el("button", "", S.boot.pages.find((p) => p.key === key).title.replace(/^[^·]*·\s*/, ""));
      btn.dataset.key = key;
      btn.onclick = () => showPage(key);
      nav.append(btn);
    }
  }
}

function renderDevice() {
  const box = $("#device");
  box.innerHTML = "";
  for (const d of S.boot.devices) {
    const b = el("button", d === S.device ? "on" : "", d);
    b.onclick = async () => {
      S.device = d;
      await api("/api/device", { device: d });
      renderDevice();
      schedulePreview(0);
    };
    box.append(b);
  }
}

async function showPage(key) {
  S.page = S.boot.pages.find((p) => p.key === key);
  pageValues(key);
  for (const btn of document.querySelectorAll("nav button")) btn.classList.toggle("on", btn.dataset.key === key);
  $("#page-title").textContent = S.page.title;
  $("#page-sub").textContent = S.page.subtitle;
  renderCards();
  renderRunPanel();
  await refreshResumeRole();
  refreshSummaries(true);
}

function cardShell(domain) {
  const card = el("details", "card");
  card.open = domain.open;
  const sum = el("summary");
  sum.append(el("span", "ctitle", domain.title));
  const csum = el("span", "csum", "");
  sum.append(csum);
  card.append(sum);
  const body = el("div", "cbody");
  card.append(body);
  card.dataset.domain = domain.id;
  card.title = domain.blurb;
  return { card, body, csum };
}

function renderCards() {
  const host = $("#cards");
  host.innerHTML = "";
  const doms = S.page.domains;
  for (const d of doms) {
    const { card, body, csum } = cardShell(d);
    card.dataset.sum = "";
    if (d.id === "arch") {
      renderArchCard(body);
    } else {
      renderFields(body, d.id);
    }
    if (d.id === "debug") renderExperimental(body);
    const derBox = el("div", "derived");
    derBox.dataset.role = "derived";
    body.append(derBox);
    host.append(card);
  }
  if (S.page.key === "text_infer") host.append(chatCard());
  if (S.page.key === "mnist_infer") host.append(boardCard());
}

/* ── 普通字段 ── */
function renderFields(host, domainId) {
  const rows = S.page.fields.filter((f) => f.domain === domainId && f.owner === "page"
    && f.kind !== "virtual" && f.name !== "arch_layout");
  const main = rows.filter((f) => !f.advanced);
  const adv = rows.filter((f) => f.advanced);
  for (const f of main) host.append(fieldRow(f));
  if (adv.length) {
    const det = el("details", "subcollapse");
    det.append(el("summary", "", `更多（${adv.length} 项罕改）`));
    for (const f of adv) det.append(fieldRow(f));
    host.append(det);
  }
}

function fieldRow(f) {
  const row = el("div", "row");
  row.dataset.name = f.name;
  const label = el("label", "", f.label);
  label.htmlFor = "f_" + f.name;
  row.append(label);

  const ctl = el("div", "ctl");
  ctl.append(control(f));
  row.append(ctl);

  if (f.hint) {
    const q = el("span", "q", "?");
    q.onmouseenter = (e) => showTip(e, f.hint);
    q.onmouseleave = hideTip;
    row.append(q);
  } else {
    row.append(el("span", ""));
  }
  return row;
}

function control(f) {
  const id = "f_" + f.name;
  const v = val(f.name);
  if (f.kind === "check") {
    const wrap = el("label");
    const box = el("input");
    box.type = "checkbox";
    box.id = id;
    box.checked = !!v;
    box.onchange = () => setVal(f.name, box.checked);
    wrap.append(box);   // 文案已在左侧行标签里，这里不再重复
    const boxRow = el("div", "ctl check");
    boxRow.append(wrap);
    return boxRow;
  }
  if (f.kind === "option" || f.kind === "segment") {
    const sel = el("select");
    sel.id = id;
    for (const o of f.options) {
      const opt = el("option", "", o);
      opt.value = o;
      if (String(v) === String(o)) opt.selected = true;
      sel.append(opt);
    }
    sel.onchange = () => {
      setVal(f.name, sel.value);
    };
    if (f.kind === "segment") sel.dataset.segment = "1";
    return sel;
  }
  if (f.kind === "text") {
    const ta = el("textarea");
    ta.id = id;
    ta.value = v ?? "";
    ta.oninput = () => setVal(f.name, ta.value);
    const wrap = el("div");
    wrap.style.width = "100%";
    wrap.append(ta);
    return wrap;
  }
  if (f.kind === "file" || f.kind === "dir" || f.kind === "save") {
    const wrap = el("div");
    wrap.style.display = "flex";
    wrap.style.width = "100%";
    wrap.style.gap = "6px";
    const inp = el("input");
    inp.type = "text";
    inp.id = id;
    inp.value = v ?? "";
    inp.oninput = () => {
      setVal(f.name, inp.value);
      clearTimeout(inp._roleTimer);
      inp._roleTimer = setTimeout(() => refreshResumeRole(), 400);
    };
    const btn = el("button", "ghost browse", "…");
    btn.type = "button";
    btn.onclick = () => openBrowse(f, inp);
    wrap.append(inp, btn);
    return wrap;
  }
  const inp = el("input");
  inp.type = "text";
  inp.id = id;
  inp.value = v ?? "";
  if (f.kindTypes === "int") inp.inputMode = "numeric";
  inp.oninput = () => setVal(f.name, inp.value);
  if (f.name === "num_layers") inp.onchange = () => syncLayers();
  if (f.name === "num_heads") inp.onchange = () => renderLayers();   // 头数变了要重建 GQA 候选项与描述
  return inp;
}

/* ════════════════════════════════════════════════════════════
*  架构卡片：形状 + 逐层排布（接管模型尺寸）
* ════════════════════════════════════════════════════════════ */
const HIDDEN_IN_GRID = new Set(["arch_layout"]);

function renderArchCard(host) {
  const archFields = S.page.fields.filter((f) => f.owner === "arch" && f.kind !== "virtual");
  const seg = archFields.find((f) => f.kind === "segment");
  if (seg) host.append(fieldRow(seg));

  const grid = el("div", "shapegrid");
  for (const f of archFields) {
    if (f === seg || HIDDEN_IN_GRID.has(f.name)) continue;
    if (f.name === "cla_group" && S.page.key === "text_train") continue;   // 由层列表决定
    const box = el("div", "fld");
    box.dataset.name = f.name;
    box.append(el("span", "", f.label));
    box.append(control(f));
    if (f.hint) {
      const q = el("span", "q hintq", "?");
      q.onmouseenter = (e) => showTip(e, f.hint);
      q.onmouseleave = hideTip;
      box.append(q);
    }
    grid.append(box);
  }
  host.append(grid);

  if (S.page.key === "text_train") {
    host.append(layerEditor());
    const cla = fieldOf("cla_group");
    if (cla) host.append(fieldRow(cla));   // 层列表空着时才可编辑（见 locks()）
  }
}

function mkLayer(base) {
  return Object.assign({ rla: false, share: false, kv: 0, win: 0, pre: 0, str: 0 }, base || {});
}

function layerEditor() {
  const wrap = el("div");
  const bar = el("div", "layerbar");
  const allOwn = el("button", "ghost", "全部 own");
  allOwn.type = "button";
  allOwn.title = "所有层设为 Full 自持 K/V（MHA）；各层的上下文窗口保留";
  allOwn.onclick = () => {
    setLayout(layoutFor(S.page.key).map((l) => mkLayer({ ...l, rla: false, share: false, kv: 0 })));
  };
  const cla = el("button", "ghost", "示例：CLA 2:1");
  cla.type = "button";
  cla.onclick = () => {
    setLayout(layoutFor(S.page.key).map((l, i) => mkLayer({ ...l, rla: false, share: i % 2 === 1, kv: 0 })));
  };
  const info = el("span", "", "左键拖动 ⠿ 重排；每层可选 Full / CLA / RLA（RLA 需要 RoPE）；可逐层设置上下文范围");
  info.style.color = "var(--faint)";
  info.style.fontSize = "11.5px";
  const hybrid = el("button", "ghost", "示例：3 RLA + 1 Full");
  hybrid.type = "button";
  hybrid.onclick = () => {
    const layers = layoutFor(S.page.key);
    setLayout(layers.map((l, i) => mkLayer({ ...l, rla: i % 4 !== 3 && i < layers.length - 1, share: false, kv: 0 })));
  };
  const linear = el("button", "ghost", "全部 RLA");
  linear.type = "button";
  linear.onclick = () => setLayout(layoutFor(S.page.key).map((l) => mkLayer({ ...l, rla: true, share: false, kv: 0 })));
  bar.append(allOwn, hybrid, cla, linear, info);
  wrap.append(bar);

  const list = el("div", "layers");
  list.id = "layerlist";
  wrap.append(list);

  const code = el("div", "derived");
  code.id = "layouttext";
  wrap.append(code);
  return wrap;
}

function normalizeLayout(layers) {
  layers.forEach((layer, i) => {
    if (layer.rla) layer.kv = 0;
    if (!layer.win) { layer.pre = 0; layer.str = 0; }
    if (layer.rla || i === 0 || layers[i - 1].rla) layer.share = false;
  });
  return layers;
}

function setLayout(layers) {
  normalizeLayout(layers);
  setVal("arch_layout", formatLayout(layers));
  renderLayers();
}

function syncLayers() {
  const n = numVal("num_layers", 4);
  const cur = layoutFor(S.page.key);
  const next = cur.slice(0, Math.max(1, Math.min(n, 64)));
  while (next.length < Math.max(1, Math.min(n, 64))) next.push(mkLayer());
  next[0].share = false;
  setVal("arch_layout", formatLayout(next));
  renderLayers();
}

function renderLayers() {
  const list = $("#layerlist");
  if (!list) return;
  const layers = layoutFor(S.page.key);
  const heads = numVal("num_heads", 4) || 4;
  list.innerHTML = "";
  layers.forEach((layer, i) => {
    const row = el("div", "layer" + (layer.share ? " share" : ""));
    row.dataset.idx = i;
    row.append(el("span", "idx", "L" + i));
    const handle = el("span", "handle", "⠿");
    handle.title = "按住拖动，重排这一层";
    row.append(handle);
    const desc = el("span", "desc", "");
    row.append(desc);

    const kindSel = el("select");
    const optOwn = el("option", "", "Full（自持 K/V）");
    optOwn.value = "own";
    const optShare = el("option", "", "Full · CLA（共享 K/V）");
    optShare.value = "share";
    optShare.disabled = i === 0 || layers[i - 1].rla;
    const optRla = el("option", "", "RLA（线性注意力）");
    optRla.value = "rla";
    kindSel.append(optOwn, optShare, optRla);
    kindSel.value = layer.rla ? "rla" : layer.share ? "share" : "own";
    kindSel.title = "本层注意力机制（RLA 需要 rope、偶数每头维、非三值）";
    kindSel.onchange = () => {
      layers[i].rla = kindSel.value === "rla";
      layers[i].share = kindSel.value === "share";
      if (i === 0) layers[i].share = false;
      setLayout(layers);
    };

    const kvSel = el("select");
    const optAll = el("option", "", `全部 ${heads} 头`);
    optAll.value = "0";
    kvSel.append(optAll);
    const cand = [];
    for (let k = 1; k < 8; k++) {
      const v = Math.floor(heads / 2 ** k);
      if (v >= 1 && heads % v === 0 && !cand.includes(v)) cand.push(v);
    }
    if (layer.kv && !cand.includes(layer.kv)) cand.push(layer.kv);   // 当前值永远有选项：下拉框不会空显
    for (const v of cand.sort((a, b) => b - a)) {
      const o = el("option", "", `${v} 个 KV 头（GQA ${v}:${heads}）`);
      o.value = String(v);
      kvSel.append(o);
    }
    kvSel.value = String(layer.kv || 0);
    kvSel.disabled = layer.share || layer.rla;
    kvSel.title = "Full 层的 KV 头数（share 继承组长；RLA 无独立 K/V）";
    kvSel.onchange = () => {
      layers[i].kv = Number(kvSel.value) || 0;
      setLayout(layers);
    };
    const box = el("div", "ctlrow");
    const ctx = el("div", "ctxbox");
    const mode = el("select", "context-mode");
    mode.title = "上下文范围";
    for (const [value, label] of [["full", "全上下文"], ["window", "滑动窗口"], ["custom", "自定义"]]) {
      const opt = el("option", "", label);
      opt.value = value;
      mode.append(opt);
    }
    mode.value = !layer.win ? "full" : layer.custom || layer.pre || layer.str ? "custom" : "window";
    const winInp = el("input", "win");
    winInp.type = "text";
    winInp.inputMode = "numeric";
    winInp.value = layer.win ? String(layer.win) : "";
    winInp.placeholder = "窗口";
    winInp.title = "滑动窗口：只看最近 N 个 token（N < seq_len 才生效；空 = 全局因果注意力）";
    const preInp = el("input", "pre");
    preInp.type = "text";
    preInp.inputMode = "numeric";
    preInp.value = layer.pre ? String(layer.pre) : "";
    preInp.placeholder = "前缀";
    preInp.title = "开头永久保留的 token 数（Attention Sink，0 = 无）";
    const strInp = el("input", "str");
    strInp.type = "text";
    strInp.inputMode = "numeric";
    strInp.value = layer.str ? String(layer.str) : "";
    strInp.placeholder = "步长";
    strInp.title = "每隔 S 个 token 保留一个全局锚点（S>=2；0 = 无锚点，1 = 全部）";
    for (const input of [winInp, preInp, strInp]) input.ariaLabel = input.placeholder;
    const commitCtx = () => {
      const custom = mode.value === "custom";
      const win = mode.value === "full" ? 0 : Number(winInp.value);
      const pre = custom ? Number(preInp.value) : 0;
      const str = custom ? Number(strInp.value) : 0;
      if (![win, pre, str].every((n) => Number.isSafeInteger(n) && n >= 0)
          || (mode.value !== "full" && !win)) return false;
      Object.assign(layer, {win, pre, str, custom});
      setVal("arch_layout", formatLayout(layers));
      return true;
    };
    const showMode = () => {
      winInp.style.display = mode.value === "full" ? "none" : "";
      preInp.style.display = strInp.style.display = mode.value === "custom" ? "" : "none";
    };
    mode.onchange = () => {
      if (mode.value !== "full" && !Number(winInp.value))
        winInp.value = String(Math.max(1, Math.floor(numVal("seq_len", 256) / 2)));
      showMode();
      if (commitCtx()) setLayout(layers);
    };
    for (const input of [winInp, preInp, strInp]) {
      input.oninput = () => { input.style.borderColor = commitCtx() ? "" : "var(--bad)"; };
      input.onchange = () => { if (!commitCtx()) renderLayers(); else setLayout(layers); };
    }
    showMode();
    ctx.append(mode, winInp, preInp, strInp);
    box.append(kindSel, kvSel, ctx);
    row.append(box);

    const del = el("button", "del", "✕");
    del.type = "button";
    del.title = "删除这一层";
    del.onclick = () => {
      if (layers.length <= 1) return;
      layers.splice(i, 1);
      setVal("num_layers", String(layers.length));
      const nl = $("#f_num_layers");
      if (nl) nl.value = String(layers.length);   // 输入框跟状态同步：否则下次层数 onchange 会把删掉的层"复活"
      setLayout(layers);
    };
    row.append(del);

    const ctxTag = layer.win
      ? ` · 窗 ${layer.win}` + (layer.pre || layer.str ? `:${layer.pre}:${layer.str}` : "")
      : "";
    desc.textContent = layer.rla ? (layer.win ? "RLA" + ctxTag : "RLA · 独立递归状态") : layer.share
      ? `share → L${nearestOwn(layers, i)} 的 K/V（无独立 cache）` + ctxTag
      : `own · ${layer.kv ? "GQA " + layer.kv + "/" + heads : "MHA " + heads + " 头"}` + ctxTag;

    // HTML5 拖拽重排：只有 ⠿ 把手可拖 —— 整行 draggable 会在 Chromium 里
    // 抢走下拉框/输入框的点击手势（点下拉反而变成拖行）
    handle.onmousedown = () => {
      row.draggable = true;
      document.addEventListener("mouseup", () => { row.draggable = false; }, { once: true });
    };
    row.ondragstart = (e) => { row.classList.add("dragging"); e.dataTransfer.setData("text/plain", String(i)); };
    row.ondragend = () => { row.draggable = false; row.classList.remove("dragging"); };
    row.ondragover = (e) => e.preventDefault();
    row.ondrop = (e) => {
      e.preventDefault();
      const from = Number(e.dataTransfer.getData("text/plain"));
      if (Number.isNaN(from) || from === i) return;
      const [moved] = layers.splice(from, 1);
      layers.splice(i, 0, moved);
      layers[0].share = false;
      setLayout(layers);
    };
    list.append(row);
  });

  const code = $("#layouttext");
  if (code) {
    const text = formatLayout(layers);
    code.innerHTML = text
      ? `--arch-layout <b>${text}</b>`
      : "逐层排布 = 同构（全 own、全 MHA、无窗口）→ 由「CLA 分组」决定；改动任意层后本项才非空";
  }
}

/* ════════════════════════════════════════════════════════════
*  运行面板：状态 / 命令预览 / 图表 / 日志 / 运行
* ════════════════════════════════════════════════════════════ */
function renderRunPanel() {
  const host = $("#charts");
  host.innerHTML = "";
  S.charts = [];
  const cfgs = S.page.charts || [];
  host.classList.toggle("one", cfgs.length <= 1);
  for (const cfg of cfgs) {
    const box = el("div", "chart");
    const cv = el("canvas");
    box.append(cv);
    host.append(box);
    S.charts.push({ cfg, cv, series: new Map() });
  }
  if (!cfgs.length) host.style.display = "none";
  else host.style.display = "";
  S.metrics.clear();
  $("#metrics").innerHTML = "";
  S.charts.forEach((c) => drawChart(c));
  schedulePreview(0);
}

function schedulePreview(delay = 300) {
  S.memory = null;
  clearTimeout(S.previewTimer);
  S.previewTimer = setTimeout(updatePreview, delay);
}

async function updatePreview() {
  if (!S.page) return;
  try {
    const page = S.page.key;
    const values = pageValues(page);
    const snapshot = JSON.stringify(values);
    const res = await api("/api/preview", { page, values });
    if (S.page.key !== page || snapshot !== JSON.stringify(pageValues(page))) return;
    S.memory = res.memory;
    if (page === "text_train") refreshSummaries();
    $("#cmd").textContent = res.command;
    $("#cmd").title = res.command;
  } catch (err) {
    $("#cmd").textContent = "（参数尚不完整：" + err.message + "）";
  }
}

/* ── 图表 ── */
function drawChart(ch) {
  const cv = ch.cv;
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 180, h = cv.clientHeight || 118;
  if (cv.width !== w * dpr || cv.height !== h * dpr) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const padL = 42, padR = 8, padT = 16, padB = 12;
  const pw = Math.max(1, w - padL - padR), ph = Math.max(1, h - padT - padB);

  g.fillStyle = "#9aa4b8";
  g.font = "10px ui-monospace, Consolas, monospace";
  g.fillText(ch.cfg.title, 6, 11);

  let lo = Infinity, hi = -Infinity, n = 0;
  for (const arr of ch.series.values()) {
    if (arr.length > n) n = arr.length;
    for (const v of arr) { if (v < lo) lo = v; if (v > hi) hi = v; }
  }
  if (!Number.isFinite(lo)) { lo = 0; hi = 1; }
  if (hi - lo < 1e-9) { hi = lo + 1; }
  const span = hi - lo;

  g.strokeStyle = "#242a36";
  g.beginPath();
  for (let i = 0; i <= 4; i++) {
    const y = padT + ph - (ph * i) / 4;
    g.moveTo(padL, y); g.lineTo(w - padR, y);
  }
  g.stroke();
  g.fillStyle = "#5d6675";
  for (let i = 0; i <= 4; i++) {
    const y = padT + ph - (ph * i) / 4;
    g.fillText((lo + (span * i) / 4).toFixed(3), 2, y + 3);
  }

  const colors = ["#4c8dff", "#ef5350", "#35c46a", "#f0b429", "#a06bff", "#22c5d8"];
  let ci = 0;
  for (const [name, arr] of ch.series) {
    if (arr.length < 2) { ci++; continue; }
    const color = colors[ci++ % colors.length];
    g.strokeStyle = color;
    g.lineWidth = 1.6;
    g.beginPath();
    arr.forEach((v, i) => {
      const x = padL + (pw * i) / Math.max(1, n - 1);
      const y = padT + ph - ((v - lo) / span) * ph;
      i ? g.lineTo(x, y) : g.moveTo(x, y);
    });
    g.stroke();
    // 图例 + 当前值
    const last = arr[arr.length - 1];
    g.fillStyle = color;
    const lx = w - padR - 4;
    g.textAlign = "right";
    g.fillText(`${name} ${last.toFixed(4)}`, lx, padT + 10 + ci * 12);
    g.textAlign = "left";
  }
}

function addPoint(metric, value) {
  for (const ch of S.charts) {
    if (!ch.cfg.metrics.includes(metric)) continue;
    if (!ch.series.has(metric)) ch.series.set(metric, []);
    const arr = ch.series.get(metric);
    arr.push(value);
    if (arr.length > 400) arr.splice(0, arr.length - 400);
    drawChart(ch);
    break;
  }
}

/* ── 日志 ── */
const LOG_MAX = 3000;
function logLine(text, cls) {
  const pre = $("#log");
  const line = el("div", cls || "", text);
  pre.append(line);
  while (pre.childElementCount > LOG_MAX) pre.firstElementChild.remove();
  if ($("#autoscroll").checked) pre.scrollTop = pre.scrollHeight;
}

function setStatus(text, cls) {
  $("#run-status").textContent = text;
  $("#run-dot").className = "statusdot " + (cls || "");
}

function setMetricChip(name, value) {
  let chip = S.metrics.get(name);
  if (!chip) {
    if (S.metrics.size >= 4) return;
    chip = el("span");
    S.metrics.set(name, chip);
    $("#metrics").append(chip);
  }
  chip.textContent = `${name} ${value}`;
  chip.title = name;
}

/* ── 运行 / 停止 ── */
function setRunning(running) {
  S.running = !!running;
  $("#btn-run").disabled = S.running;
  $("#btn-stop").disabled = !S.running;
}

function clearRunView() {
  $("#log").innerHTML = "";
  S.metrics.clear();
  $("#metrics").innerHTML = "";
  S.charts.forEach((c) => { c.series.clear(); drawChart(c); });
}

function elapsedText(started) {
  const s = Math.max(0, Math.round(Date.now() / 1000 - Number(started || 0)));
  if (s < 60) return s + " 秒";
  if (s < 3600) return Math.floor(s / 60) + " 分 " + (s % 60) + " 秒";
  return Math.floor(s / 3600) + " 时 " + Math.floor((s % 3600) / 60) + " 分";
}

async function doRun() {
  if (S.running) {
    logLine("[系统] 已有任务在运行：等它结束，或点「停止」", "sys");
    return;
  }
  const values = { ...pageValues(S.page.key) };
  if (S.page.key === "mnist_infer" && String(values.input_method) === "画板绘制") {
    try {
      const res = await api("/api/canvas", { pixels: boardPixels() });
      values.canvas_csv = res.path;
    } catch (err) { logLine("[画板] 导出失败：" + err.message, "err"); return; }
  }
  await startRun(values, null);
}

async function startRun(values, onDone) {
  clearRunView();
  setStatus("启动中…", "run");
  setRunning(true);
  S.resumed = false;
  try {
    const res = await api("/api/run", { page: S.page.key, values });
    streamRun(res.run_id, onDone);
  } catch (err) {
    logLine("[系统] 启动失败：" + err.message, "err");
    setRunning(false);
    // 服务端说"已有任务在运行"时别把 UI 卡死：接上那个任务（顺带重放它的日志）
    if (await syncRunState()) return;
    setStatus("启动失败", "bad");
  }
}

/* 接上服务端已有的运行：清空面板后按服务端历史重放，等于"页面从没关过" */
async function adoptRun(run) {
  if (run.page && S.pages[run.page] && (!S.page || S.page.key !== run.page)) await showPage(run.page);
  clearRunView();
  setRunning(!!run.running);
  S.resumed = !!run.running;      // 回放的 start 事件据此显示"已接上"
  $("#cmd").textContent = run.command || "";
  $("#cmd").title = run.command || "";
  if (run.running) {
    setStatus(`运行中（已接上，已跑 ${elapsedText(run.started)}）`, "run");
    logLine("[系统] 已接上服务端正在运行的任务，下面重放此前的日志", "sys");
  } else {
    const ok = run.exit_code === 0;
    setStatus(ok ? "上次运行完成" : `上次运行失败（退出码 ${run.exit_code}）`, ok ? "ok" : "bad");
    logLine(`[系统] 这是上一次运行的记录（${run.page}），下面是它的完整日志`, "sys");
  }
  streamRun(run.id, null);
}

/* 问服务端"现在到底有没有任务在跑"，据此恢复按钮与日志 */
async function syncRunState() {
  let st;
  try { st = await api("/api/state"); } catch { return null; }
  const run = st && st.run;
  if (!run) { setRunning(false); return null; }
  if (S.resync.id === run.id) S.resync.tries += 1;
  else S.resync = { id: run.id, tries: 1 };
  if (S.resync.tries > 3) {           // 反复重连也接不上：停手，别刷屏
    setRunning(!!run.running);
    setStatus("日志流已断开", "bad");
    logLine("[系统] 多次接日志流失败，可刷新页面重试", "err");
    return run;
  }
  await adoptRun(run);
  return run;
}

function streamRun(runId, onDone) {
  if (S.es) S.es.close();
  const url = `/api/stream?token=${encodeURIComponent(TOKEN)}&run_id=${encodeURIComponent(runId)}`;
  const es = new EventSource(url);
  S.es = es;
  const mine = () => S.es === es;      // 旧连接的迟到事件不要影响新连接
  es.onmessage = (ev) => {
    if (!mine()) return;
    let e;
    try { e = JSON.parse(ev.data); } catch { return; }
    if (e.type === "start") {
      setStatus(S.resumed ? "运行中（已接上）" : "运行中", "run");
      setRunning(true);
      if (e.command) { $("#cmd").textContent = e.command; $("#cmd").title = e.command; }
      logLine("$ " + e.command, "sys");
    } else if (e.type === "out") {
      logLine(e.line);
    } else if (e.type === "err") {
      logLine(e.line, "err");
    } else if (e.type === "metric") {
      setMetricChip(e.name, fmtMetric(e.name, e.value));
      addPoint(e.name, e.value);
    } else if (e.type === "done") {
      es.close();
      S.es = null;
      S.resumed = false;
      setRunning(false);
      setStatus(e.code === 0 ? "完成" : `失败（退出码 ${e.code}）`, e.code === 0 ? "ok" : "bad");
      logLine(`--- 进程退出，退出码: ${e.code} ---`, "sys");
      if (onDone) onDone(e.code);
      else if (e.code === 0) offerArtifact();
    }
  };
  // 流断了但任务可能还在跑（刷新页面 / 网络抖动 / 只是重放了已结束的历史）：
  // 问一次服务端真实状态，还在跑就带历史重放重连。
  es.onerror = () => {
    if (!mine()) return;
    es.close();
    S.es = null;
    if (!S.running) return;             // done 已收到 = 正常结束
    setTimeout(() => { if (!S.es) syncRunState(); }, 600);
  };
}

function fmtMetric(name, v) {
  if (/accuracy|progress/.test(name)) return v.toFixed(1) + "%";
  if (/learning_rate/.test(name)) return v.toFixed(6);
  if (/speed/.test(name)) return v.toFixed(1) + " tok/s";
  if (/vocab|tokens|prediction|generated/.test(name)) return String(Math.round(v));
  if (/perplexity|time/.test(name)) return v.toFixed(2);
  if (/loss|grad_norm/.test(name)) return v.toFixed(4);
  return String(v);
}

/* ── 训练产物 → 推理（接力） ── */
function offerArtifact() {
  if (!S.page.artifactKind) return;
  const path = String(val(S.page.artifactField) || "").trim();
  if (!path) return;
  S.artifact = { path, kind: S.page.artifactKind };
  const btn = $("#artifact");
  btn.hidden = false;
  btn.textContent = `刚训练：${base(path)} → 去推理`;
  btn.onclick = () => {
    const target = S.artifact.kind === "mnist" ? "mnist_infer" : "text_infer";
    showPage(target).then(() => {
      setVal("model_path", S.artifact.path);
      const input = $("#f_model_path");
      if (input) input.value = S.artifact.path;
      btn.hidden = true;
      logLine(`[接力] 已把 ${base(S.artifact.path)} 填进本页模型路径`, "sys");
    });
  };
}

/* ════════════════════════════════════════════════════════════
*  断点角色识别（.nnckpt → 锁配方）
* ════════════════════════════════════════════════════════════ */
async function refreshResumeRole() {
  if (S.page.key !== "text_train") return;
  const values = pageValues("text_train");
  const path = String(values.resume_path || "");
  if (!path) { values.__resumeRole = null; return; }
  try {
    const res = await api("/api/role?path=" + encodeURIComponent(path));
    values.__resumeRole = res.role;
  } catch { values.__resumeRole = null; }
}


function nearestOwn(layers, i) {
  for (let j = i - 1; j >= 0; j--) if (!layers[j].share) return j;
  return "?";
}

/* ════════════════════════════════════════════════════════════
*  刷新：摘要 / 锁 / 派生量 / 校验
* ════════════════════════════════════════════════════════════ */
function refreshSummaries(full = false) {
  if (!S.page) return;
  const lockMap = locks();
  const probs = problems();

  for (const card of document.querySelectorAll(".card")) {
    const dom = card.dataset.domain;
    if (!dom) continue;
    card.querySelector(".csum").textContent = summaryFor(dom);
    const own = probs.filter((p) => problemDomain(p) === dom);
    card.classList.toggle("has-error", own.length > 0);
    const der = card.querySelector('[data-role="derived"]');
    if (der) {
      const extra = dom === "arch" ? derivedText() : "";
      der.innerHTML = extra || "";
      der.style.display = extra ? "" : "none";
    }
  }

  // 逐行：显隐 / 锁定 / 改动标记
  for (const row of document.querySelectorAll(".row, .shapegrid .fld")) {
    const name = row.dataset.name;
    if (!name) continue;
    const f = fieldOf(name);
    if (!f) continue;
    row.classList.toggle("hidden", !isActive(f));
    const input = $("#f_" + name);
    if (!input) continue;
    const locked = lockMap.get(name);
    const active = isActive(f);
    if (locked && active) {
      input.disabled = true;
      input.title = `由「${locked}」决定，本项不生效`;
    } else {
      input.disabled = !active;
      input.title = locked ? "" : (f.hint || "");
    }
    const changed = String(val(name)) !== String(f.default);
    row.classList.toggle("changed", changed && (row.classList.contains("row") || true));
  }

  const notice = problemsNotice();
  const ioCard = document.querySelector('.card[data-domain="io"]');
  if (ioCard) {
    let box = ioCard.querySelector(".notice");
    if (notice) {
      if (!box) { box = el("div", "notice"); const body = ioCard.querySelector(".cbody"); body.prepend(box); }
      box.className = "notice" + (probs.length ? " bad" : "");
      box.innerHTML = notice;
    } else if (box) box.remove();
  }

  if (full) renderLayers();
}

function problemDomain(p) {
  if (/d_model|头数|GQA|归一化|RLA|排布/.test(p)) return "arch";
  if (/batch|累积|序列长度/.test(p)) return "batch";
  if (/lr/.test(p)) return "optim";
  return "io";
}

function problemsNotice() {
  const probs = problems();
  const role = S.values.text_train && S.values.text_train.__resumeRole;
  const parts = [];
  if (role === "checkpoint") {
    parts.push("断点续训模式：形状 / 配方 / 计数器由断点状态段决定 —— 灰掉的项不会被发送。要改配方请从 .nnmodel 开新一轮。");
  }
  if (probs.length) parts.push("需要先处理：" + probs.map((p) => `<b>${p}</b>`).join("；"));
  return parts.join("<br>");
}

/* ════════════════════════════════════════════════════════════
*  提示气泡
* ════════════════════════════════════════════════════════════ */
function showTip(ev, text) {
  const tip = $("#tip");
  tip.textContent = text;
  tip.hidden = false;
  const r = ev.target.getBoundingClientRect();
  let x = r.right + 10;
  if (x + 350 > window.innerWidth) x = Math.max(8, r.left - 350);
  tip.style.left = x + "px";
  tip.style.top = Math.max(8, r.top - 4) + "px";
}
function hideTip() { $("#tip").hidden = true; }

function layoutFor(key) {
  // 每次从 arch_layout 现解析：界面显示的层列表永远不会与"将要发送的参数"漂移
  return parseLayout(pageValues(key).arch_layout, numVal("num_layers", 4));
}
function parseContext(text) {
  // "@" 后的部分：window 或 window:prefix:stride → {win, pre, str}；
  // 形态非法 = null（该层退化为全局，不丢层、不改变层数）
  const parts = String(text).split(":");
  if (parts.length !== 1 && parts.length !== 3) return null;
  const nums = [];
  for (const p of parts) {
    if (!/^\d+$/.test(p)) return null;
    nums.push(Number(p));
  }
  if (parts.length === 1) return { win: nums[0], pre: 0, str: 0 };
  if (!nums[0]) return null;                       // C++ 口径：window 必须为正
  return { win: nums[0], pre: nums[1], str: nums[2], custom: true };
}
function parseLayout(text, count) {
  const layers = [];
  for (const part of String(text || "").split(",")) {
    const t = part.trim().toLowerCase();
    if (!t) continue;
    const at = t.indexOf("@");
    const tok = at < 0 ? t : t.slice(0, at);
    const ctx = at < 0 ? null : parseContext(t.slice(at + 1));
    if (tok === "rla") layers.push(mkLayer({ ...ctx, rla: true }));
    else if (tok === "share") layers.push(mkLayer(Object.assign({ share: true }, ctx)));
    else {
      const m = /^own:?([0-9]*)$/.exec(tok);
      if (m) layers.push(mkLayer(Object.assign({ share: false, kv: Number(m[1] || 0) || 0 }, ctx)));
    }
  }
  const n = Math.max(1, Math.min(count || 4, 64));
  while (layers.length < n) layers.push(mkLayer());
  layers.length = n;
  layers[0].share = false;
  return layers;
}
function formatLayout(layers) {
  // 全 own + 全 MHA ⇒ 空串（把"逐层排布"让回给 CLA 分组，避免两处表达同一件事）
  if (layers.every((l) => !l.rla && !l.share && !l.kv && !l.win)) return "";
  return layers.map((l) => {
    let s = l.rla ? "rla" : l.share ? "share" : "own:" + (l.kv || 0);
    if (l.win) {
      s += "@" + l.win;
      if (l.custom || l.pre || l.str) s += ":" + (l.pre || 0) + ":" + (l.str || 0);
    }
    return s;
  }).join(",");
}

function problems() {
  const out = [];
  const key = S.page.key;
  if (key === "text_train" || key === "mnist_train") {
    const heads = numVal("num_heads", 0);
    const d = numVal("d_model", 0);
    if (key === "text_train" || String(val("arch")) === "transformer") {
      if (heads > 0 && d > 0 && d % heads !== 0) out.push(`d_model (${d}) 不能被注意力头数 (${heads}) 整除`);
      if (d <= 0 || heads <= 0) out.push("d_model / 注意力头数必须为正");
      const layers = layoutFor(key);
      if (layers.some((l) => l.rla)) {
        if (val("positional_encoding") !== "rope") out.push("RLA 需要将位置编码设为 rope");
        if ((d / heads) % 2) out.push("RLA 需要偶数每头维度");
        if (/t1_58/.test(val("precision_manual") ? val("precision_param") : val("precision_preset"))) out.push("RLA 暂不支持三值权重");
      }
      layers.forEach((l, i) => {
        if (!l.share && l.kv && (heads % l.kv !== 0 || l.kv > heads)) out.push(`L${i} 的 GQA KV 头数 ${l.kv} 不能整除 ${heads} 头`);
      });
      const seqLen = numVal("seq_len", 0);
      layers.forEach((l, i) => {
        if (!l.win) return;
        if (seqLen > 0 && l.win >= seqLen) out.push(`L${i} 窗口 ${l.win} ≥ 序列长度 ${seqLen}，等同全局上下文（不施加限制）`);
        if (l.str === 1) out.push(`L${i} 步长 1 使每个位置都是锚点，滑窗不生效`);
      });
    }
    const batch = numVal("batch_size", 0);
    const accum = numVal("accum_steps", 1) || 1;
    if (key === "text_train" && batch > 0 && batch % accum !== 0) out.push(`global batch (${batch}) 不是累积次数 (${accum}) 的整数倍`);
    if (key === "text_train" && numVal("seq_len", 0) <= 0) out.push("序列长度必须为正");
    const lrPer = String(val("lr_per_epoch", "")).trim();
    if (lrPer) {
      const bad = lrPer.split(",").map((s) => s.trim()).filter((s) => s && !Number.isFinite(Number(s)));
      if (bad.length) out.push(`每轮 lr 里有非法数字：${bad.join(", ")}`);
    }
  }
  return out;
}

function derivedText() {
  const key = S.page.key;
  const lines = [];
  if (key === "text_train") {
    const batch = numVal("batch_size", 0), accum = numVal("accum_steps", 1) || 1;
    const seq = numVal("seq_len", 0);
    const micro = accum > 0 ? Math.floor(batch / accum) : batch;
    lines.push(`micro batch = <b>${batch}</b> / ${accum} = <b>${micro}</b> · 每步 <b>${(batch * seq).toLocaleString()}</b> token`);
    if (val("__resumeRole") === "checkpoint") lines.push("断点续训以文件内配置为准");
    else if (S.memory) lines.push(...S.memory);
    else lines.push("正在估算显存…");
    return lines.join("<br>");
  }
  if (key === "mnist_train") {
    const arch = String(val("arch"));
    if (arch === "mlp") {
      const dims = String(val("layer_dims", "")).split(",").map((s) => Number(s.trim())).filter((n) => n > 0);
      let p = 0;
      for (let i = 1; i < dims.length; i++) p += dims[i - 1] * dims[i] + dims[i];
      lines.push(`MLP 结构 ${dims.join(" → ")}`);
      lines.push(`参数 ≈ <b>${p.toLocaleString()}</b>`);
    } else if (arch === "cnn") {
      lines.push(`CNN 通道 ${val("cnn_channels")} · 核 ${val("cnn_kernels")} · 池化 ${val("cnn_pool")} → FC ${val("cnn_fc")}`);
    } else {
      const d = numVal("d_model", 64), heads = numVal("num_heads", 4) || 1;
      const patch = numVal("patch_size", 7) || 7;
      const tokens = Math.ceil(28 / patch) ** 2 + 1;
      lines.push(`ViT：patch ${patch} → <b>${tokens}</b> 个 token（含 cls）· d_model ${d} · ${heads} 头`
        + (d % heads ? ` <span class="bad">（d_model 不能被头数整除）</span>` : ""));
    }
    lines.push(`每步样本 <b>${numVal("batch_size", 64)}</b> · 轮数 ${numVal("epochs", 0) || "不限"}`);
    return lines.join("<br>");
  }
  return "";
}

/* ════════════════════════════════════════════════════════════
*  实验性选项（环境变量注入，不是命令行参数）
* ════════════════════════════════════════════════════════════ */
function renderExperimental(host) {
  const det = el("details", "subcollapse");
  det.append(el("summary", "", "实验性选项（环境变量注入，非命令行参数）"));
  const body = el("div");
  for (const opt of S.boot.experimental) {
    const row = el("div", "row");
    row.dataset.exp = opt.key;
    row.append(el("label", "", opt.label));
    const ctl = el("div", "ctl");
    if (opt.kind === "int") {
      const inp = el("input");
      inp.type = "text";
      inp.value = opt.default;
      inp.oninput = () => pushExperimental(opt.key, inp.value);
      ctl.append(inp);
    } else {
      const wrap = el("label");
      const box = el("input");
      box.type = "checkbox";
      box.onchange = () => pushExperimental(opt.key, box.checked);
      wrap.append(box, el("span", "", opt.desc));
      ctl.append(wrap);
    }
    row.append(ctl);
    const q = el("span", "q", "?");
    q.onmouseenter = (e) => showTip(e, opt.desc);
    q.onmouseleave = hideTip;
    row.append(q);
    body.append(row);
  }
  det.append(body);
  host.append(det);
}

function pushExperimental(key, value) {
  const opt = S.boot.experimental.find((o) => o.key === key);
  if (!opt) return;
  if (opt.kind === "int") {
    let n = Number(value);
    if (!Number.isFinite(n)) n = 0;
    n = Math.max(opt.min ?? 0, Math.min(opt.max ?? 64, Math.trunc(n)));
    S.experimental[key] = n;
  } else {
    S.experimental[key] = !!value;
  }
  api("/api/experimental", { selections: S.experimental }).catch(() => {});
}

/* ════════════════════════════════════════════════════════════
*  多轮对话（文本生成页）
* ════════════════════════════════════════════════════════════ */
function chatCard() {
  const card = el("details", "card");
  card.open = true;
  card.dataset.domain = "chat";
  const sum = el("summary");
  sum.append(el("span", "ctitle", "多轮对话"));
  const csum = el("span", "csum", "");
  csum.textContent = S.chat.turns.length ? `${S.chat.turns.length} 轮（每轮带上全部历史）` : "尚无对话";
  sum.append(csum);
  card.append(sum);

  const body = el("div", "cbody chat");
  const log = el("div", "chatlog");
  log.id = "chatlog";
  body.append(log);

  const bar = el("div", "chatbar");
  const ta = el("textarea");
  ta.id = "chatinput";
  ta.placeholder = "说点什么…（Ctrl+Enter 发送）";
  ta.onkeydown = (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) sendTurn(); };
  const send = el("button", "primary", "发送这一轮");
  send.type = "button";
  send.onclick = sendTurn;
  const clear = el("button", "ghost", "清空对话");
  clear.type = "button";
  clear.onclick = () => { S.chat.turns = []; renderChat(); };
  bar.append(ta, send, clear);
  body.append(bar);
  card.append(body);
  renderChat();
  return card;
}

function renderChat() {
  const box = $("#chatlog");
  if (!box) return;
  box.innerHTML = "";
  const sys = String(val("system_prompt") || "").trim();
  if (sys) box.append(el("div", "msg sys", "系统：" + sys));
  for (const t of S.chat.turns) {
    const [role, ...rest] = t.split(":");
    box.append(el("div", "msg " + (role === "user" ? "user" : "assistant"), rest.join(":")));
  }
  if (S.chat.pending) box.append(el("div", "msg user", S.chat.pending));
  box.scrollTop = box.scrollHeight;
  const card = box.closest(".card");
  if (card) card.querySelector(".csum").textContent = S.chat.turns.length
    ? `${S.chat.turns.length / 2} 轮（每轮带上全部历史）` : "尚无对话";
}

async function sendTurn() {
  if (S.running) return;
  const ta = $("#chatinput");
  const text = (ta?.value || "").trim();
  if (!text) return;
  const values = { ...pageValues(S.page.key) };
  delete values.prompt_box;
  values.prompt = undefined;
  values.turns = [...S.chat.turns, "user:" + text];
  try {
    const tmp = await api("/api/tempfile", { prefix: "nn_chat_", suffix: ".txt" });
    values.reply_out = tmp.path;
    S.chat.pending = text;
    renderChat();
    await startRun(values, async (code) => {
      let reply = "";
      if (code === 0) {
        try { reply = (await api("/api/text?path=" + encodeURIComponent(tmp.path))).text || ""; } catch { /* 读不到就当空回复 */ }
      }
      S.chat.pending = null;
      if (code === 0) {
        S.chat.turns.push("user:" + text, "assistant:" + reply.trim());
        ta.value = "";
      } else {
        logLine(`[对话] 本轮失败（退出码 ${code}）：历史未变，可重发`, "err");
      }
      renderChat();
    });
  } catch (err) {
    logLine("[对话] 无法创建回复文件：" + err.message, "err");
  }
}

/* ════════════════════════════════════════════════════════════
*  画板（图像推理）
* ════════════════════════════════════════════════════════════ */
const BOARD = { size: 280, grid: new Float32Array(784), brush: 14, drawing: false, dirty: false };

function boardCard() {
  const card = el("details", "card");
  card.open = true;
  card.dataset.domain = "board";
  const sum = el("summary");
  sum.append(el("span", "ctitle", "画板（28×28）"));
  const csum = el("span", "csum", "");
  csum.textContent = "按住鼠标书写；运行时自动导出 784 值 CSV";
  sum.append(csum);
  card.append(sum);

  const body = el("div", "cbody");
  const wrap = el("div", "board");
  const cv = el("canvas");
  cv.id = "board";
  cv.width = BOARD.size;
  cv.height = BOARD.size;
  const side = el("div", "side");
  const pv = el("canvas");
  pv.id = "boardpreview";
  pv.className = "preview";
  pv.width = 112;
  pv.height = 112;
  const btns = el("div", "ctlrow");
  const clear = el("button", "ghost", "清空");
  clear.type = "button";
  clear.onclick = () => { BOARD.grid.fill(0); paintBoard(); paintPreview(); };
  const bMinus = el("button", "ghost", "笔刷 −");
  bMinus.type = "button";
  bMinus.onclick = () => { BOARD.brush = Math.max(4, BOARD.brush - 2); };
  const bPlus = el("button", "ghost", "笔刷 +");
  bPlus.type = "button";
  bPlus.onclick = () => { BOARD.brush = Math.min(40, BOARD.brush + 2); };
  btns.append(clear, bMinus, bPlus);
  side.append(pv, btns);
  wrap.append(cv, side);
  body.append(wrap);
  card.append(body);

  setTimeout(() => {
    const c = $("#board");
    if (!c) return;
    const pos = (e) => {
      const r = c.getBoundingClientRect();
      const x = ((e.clientX - r.left) / r.width) * 28;
      const y = ((e.clientY - r.top) / r.height) * 28;
      return [Math.max(0, Math.min(27, Math.floor(x))), Math.max(0, Math.min(27, Math.floor(y)))];
    };
    const stroke = (e) => {
      const [cx, cy] = pos(e);
      const rad = Math.max(1, Math.round(BOARD.brush / (BOARD.size / 28) / 2));
      for (let dy = -rad; dy <= rad; dy++) {
        for (let dx = -rad; dx <= rad; dx++) {
          const x = cx + dx, y = cy + dy;
          if (x < 0 || y < 0 || x > 27 || y > 27) continue;
          const d = Math.hypot(dx, dy) / Math.max(1, rad);
          BOARD.grid[y * 28 + x] = Math.max(BOARD.grid[y * 28 + x], Math.max(0, 1 - d * 0.55));
        }
      }
      paintBoard(); paintPreview();
    };
    c.onpointerdown = (e) => { BOARD.drawing = true; c.setPointerCapture(e.pointerId); stroke(e); };
    c.onpointermove = (e) => { if (BOARD.drawing) stroke(e); };
    c.onpointerup = () => { BOARD.drawing = false; };
    c.onpointercancel = () => { BOARD.drawing = false; };
    paintBoard(); paintPreview();
  }, 0);
  return card;
}

function paintBoard() {
  const c = $("#board");
  if (!c) return;
  const g = c.getContext("2d");
  const cell = BOARD.size / 28;
  g.fillStyle = "#0b0d12";
  g.fillRect(0, 0, BOARD.size, BOARD.size);
  g.strokeStyle = "#1d2330";
  g.lineWidth = 1;
  for (let i = 0; i <= 28; i++) {
    g.beginPath(); g.moveTo(i * cell, 0); g.lineTo(i * cell, BOARD.size); g.stroke();
    g.beginPath(); g.moveTo(0, i * cell); g.lineTo(BOARD.size, i * cell); g.stroke();
  }
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = BOARD.grid[y * 28 + x];
      if (v <= 0.01) continue;
      const s = Math.round(v * 255);
      g.fillStyle = `rgb(${s},${s},${s})`;
      g.fillRect(x * cell, y * cell, cell, cell);
    }
  }
}

function paintPreview() {
  const pv = $("#boardpreview");
  if (!pv) return;
  const g = pv.getContext("2d");
  g.fillStyle = "#0b0d12";
  g.fillRect(0, 0, 28, 28);
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const v = BOARD.grid[y * 28 + x];
      const s = Math.round(v * 255);
      g.fillStyle = `rgb(${s},${s},${s})`;
      g.fillRect(x, y, 1, 1);
    }
  }
}

function boardPixels() {
  return Array.from(BOARD.grid, (v) => Number(v.toFixed(4)));
}

/* ════════════════════════════════════════════════════════════
*  文件浏览（浏览器拿不到本地路径）
* ════════════════════════════════════════════════════════════ */
let browseState = { field: null, input: null, cwd: "" };

async function openBrowse(field, input) {
  browseState = { field, input, cwd: input.value || "" };
  $("#modal").hidden = false;
  $("#modal-title").textContent = field.kind === "dir" ? "选择目录" : "选择文件";
  await loadBrowse(browseState.cwd);
}

async function loadBrowse(path) {
  try {
    const res = await api("/api/browse?path=" + encodeURIComponent(path) + "&kind=" + (browseState.field.kind === "dir" ? "dir" : "file"));
    browseState.cwd = res.cwd;
    $("#modal-path").textContent = res.cwd;
    const list = $("#modal-list");
    list.innerHTML = "";
    for (const e of res.entries) {
      const btn = el("button", e.dir ? "dir" : "", (e.dir ? "📁 " : "📄 ") + e.name);
      if (!e.dir && e.size) btn.append(el("span", "size", humanSize(e.size)));
      btn.onclick = async () => {
        if (e.dir) return loadBrowse(e.path);
        browseState.input.value = e.path;
        browseState.input.dispatchEvent(new Event("input"));
        closeBrowse();
      };
      list.append(btn);
    }
    $("#modal-manual").value = res.cwd;
    $("#modal-up").onclick = () => res.parent && loadBrowse(res.parent);
    $("#modal-root").onclick = () => loadBrowse(res.root);
  } catch (err) {
    $("#modal-list").textContent = "读取失败：" + err.message;
  }
}

function closeBrowse() { $("#modal").hidden = true; }

function humanSize(n) {
  if (n > 1024 ** 3) return (n / 1024 ** 3).toFixed(1) + " GiB";
  if (n > 1024 ** 2) return (n / 1024 ** 2).toFixed(1) + " MiB";
  if (n > 1024) return (n / 1024).toFixed(0) + " KiB";
  return n + " B";
}

/* ════════════════════════════════════════════════════════════
*  启动
* ════════════════════════════════════════════════════════════ */
async function init() {
  S.boot = await api("/api/bootstrap");
  S.device = S.boot.device;
  for (const p of S.boot.pages) S.pages[p.key] = p;
  renderNav();
  renderDevice();

  $("#btn-run").onclick = doRun;
  $("#btn-stop").onclick = async () => {
    $("#btn-stop").disabled = true;
    setStatus("正在停止…", "run");
    try {
      const res = await api("/api/stop", {});
      if (res.stopped) logLine("[系统] 已请求停止（等进程退出）", "sys");
      else {
        logLine("[系统] 服务端没有运行中的任务，重新同步状态", "sys");
        await syncRunState();
      }
    } catch (err) {
      logLine("[系统] 停止失败：" + err.message, "err");
      $("#btn-stop").disabled = !S.running;
    }
  };
  $("#copy").onclick = async () => {
    const text = $("#cmd").textContent || "";
    try { await navigator.clipboard.writeText(text); $("#copy").textContent = "已复制"; }
    catch { $("#copy").textContent = "复制失败"; }
    setTimeout(() => { $("#copy").textContent = "复制"; }, 1200);
  };
  $("#clear-log").onclick = () => { $("#log").innerHTML = ""; };
  $("#pack").onclick = async () => {
    try {
      const res = await api("/api/pack", { page: S.page.key, values: pageValues(S.page.key) });
      logLine("[训练包] 已生成：" + res.path, "sys");
    } catch (err) { logLine("[训练包] 失败：" + err.message, "err"); }
  };
  $("#modal-close").onclick = closeBrowse;
  $("#modal").onclick = (e) => { if (e.target.id === "modal") closeBrowse(); };
  $("#modal-ok").onclick = () => {
    const path = $("#modal-manual").value.trim();
    if (path && browseState.input) {
      browseState.input.value = path;
      browseState.input.dispatchEvent(new Event("input"));
    }
    closeBrowse();
  };
  $("#modal-manual").onkeydown = (e) => { if (e.key === "Enter") $("#modal-ok").click(); };
  document.addEventListener("keydown", (e) => {
    if (e.key === "F5") { e.preventDefault(); doRun(); }
    if (e.key === "Escape") { closeBrowse(); hideTip(); }
  });

  await showPage(S.boot.nav[0].pages[0]);
  // 页面是"重开"的（关标签页/刷新）时，把服务端真实状态接回来：
  // 任务还在跑 → 接上并重放日志；已经跑完 → 回放上一次运行的完整日志
  await syncRunState();
}

init().catch((err) => {
  document.body.innerHTML = `<pre style="padding:20px;color:#ff9a9a">启动失败：${err.message}</pre>`;
});
