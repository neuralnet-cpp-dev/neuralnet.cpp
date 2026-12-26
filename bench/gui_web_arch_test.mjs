// bench/gui_web_arch_test.mjs — 网页端架构编辑器回归门禁
//
// 复现：在仓库根目录运行  node bench/gui_web_arch_test.mjs   （退出码 0 = 全过）
// 零依赖：最小 DOM shim + node:vm 直接跑真实的 gui_web/static/app.js。
//
// 覆盖：
//   [1] @window[:prefix:stride] 解析/格式化往返（rla 忽略 @；坏后缀退化为全局、不丢层）
//   [2] 「全部 own / CLA 2:1」按钮保留各层上下文窗口
//   [3] normalizeLayout：RLA 清上下文；窗=0 清 prefix/stride
//   [4] 上下文输入框：oninput 实时写 arch_layout（不重建列表）；onchange 重建；RLA 行禁用
//   [5] GQA 头数变化：当前值永远有选项（下拉框不空显）、描述同步
//   [6] 删除层同步 num_layers 输入框（不会在下次层数变更时"复活"）
//   [7] locks() 在断点角色下不抛（ckptForbidden 是字典，按页面键取）
//   [8] problems()：窗 ≥ seq_len / 步长 1 提示
//   [9] 拖拽仅由 ⠿ 把手武装（行默认不可拖 —— 不抢下拉框点击手势）
//  [10] 单一排布入口
//
import vm from "node:vm";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const APP_JS = path.resolve(HERE, "..", "gui_web", "static", "app.js");

/* ── 最小 DOM ── */
class TextNode {
  nodeType = 3; _text = ""; parentElement = null;
  constructor(t) { this._text = String(t); }
  get textContent() { return this._text; }
}
const ctxStub = new Proxy({}, {
  get: (t, p) => (p in t ? t[p] : () => {}),
  set: (t, p, v) => { t[p] = v; return true; },
});
class El {
  nodeType = 1; children = []; dataset = {}; style = {}; _classes = new Set();
  _text = ""; parentElement = null; value = ""; checked = false; disabled = false;
  hidden = false; title = ""; id = ""; type = ""; placeholder = ""; _innerHTML = "";
  scrollTop = 0; draggable = false; tagName = "";
  constructor(tag) { this.tagName = String(tag).toUpperCase(); }
  get innerHTML() { return this._innerHTML; }
  set innerHTML(v) { this._innerHTML = String(v); if (v === "") this.children = []; }
  get classList() {
    const s = this._classes;
    return {
      add: (...c) => c.forEach((x) => s.add(x)),
      remove: (...c) => c.forEach((x) => s.delete(x)),
      contains: (c) => s.has(c),
      toggle: (c, f) => { const on = f === undefined ? !s.has(c) : !!f; if (on) s.add(c); else s.delete(c); return on; },
    };
  }
  get className() { return [...this._classes].join(" "); }
  set className(v) { this._classes = new Set(String(v || "").split(/\s+/).filter(Boolean)); }
  get textContent() { return this.children.length ? this.children.map((c) => c.textContent).join("") : this._text; }
  set textContent(v) { this.children = []; this._text = String(v); }
  append(...ns) { for (let n of ns) { if (typeof n === "string") n = new TextNode(n); n.parentElement = this; this.children.push(n); } }
  prepend(...ns) { for (let n of ns.reverse()) { if (typeof n === "string") n = new TextNode(n); n.parentElement = this; this.children.unshift(n); } }
  remove() { if (this.parentElement) { const i = this.parentElement.children.indexOf(this); if (i >= 0) this.parentElement.children.splice(i, 1); this.parentElement = null; } }
  get childElementCount() { return this.children.filter((c) => c.nodeType === 1).length; }
  get firstElementChild() { return this.children.find((c) => c.nodeType === 1) || null; }
  querySelector(s) { return qsa(this, s)[0] || null; }
  querySelectorAll(s) { return qsa(this, s); }
  closest(s) { let n = this; while (n) { if (matches(n, s)) return n; n = n.parentElement; } return null; }
  getBoundingClientRect() { return { left: 0, top: 0, right: 100, bottom: 20, width: 100, height: 20 }; }
  dispatchEvent(ev) { const fn = this["on" + ev.type]; if (fn) fn.call(this, ev); return true; }
  setPointerCapture() {}
  getContext() { return ctxStub; }
  addEventListener() {}
  get scrollHeight() { return this.scrollTop + 500; }
}
function matchCompound(el, comp) {
  if (el.nodeType !== 1) return false;
  let rest = comp;
  const tm = /^([a-zA-Z][\w-]*)/.exec(rest);
  if (tm) { if (el.tagName !== tm[1].toUpperCase()) return false; rest = rest.slice(tm[0].length); }
  const tok = /^(\.[\w-]+|#([\w-]+)|\[([\w-]+)(?:="([^"]*)")?\])/;
  while (rest) {
    const m = tok.exec(rest); if (!m) return false;
    rest = rest.slice(m[0].length);
    if (m[1][0] === ".") { if (!el._classes.has(m[1].slice(1))) return false; }
    else if (m[1][0] === "#") { if (el.id !== m[2]) return false; }
    else {
      const name = m[3];
      if (name.startsWith("data-")) {
        const key = name.slice(5).replace(/-(\w)/g, (_, c) => c.toUpperCase());
        if (el.dataset[key] === undefined) return false;
        if (m[4] !== undefined && String(el.dataset[key]) !== m[4]) return false;
      } else {
        if (el[name] === undefined) return false;
        if (m[4] !== undefined && String(el[name]) !== m[4]) return false;
      }
    }
  }
  return true;
}
function matches(el, sel) {
  const parts = sel.trim().split(/\s+/);
  if (parts.length === 1) return matchCompound(el, parts[0]);
  let n = el;
  if (!matchCompound(n, parts[parts.length - 1])) return false;
  n = n.parentElement;
  for (let pi = parts.length - 2; pi >= 0; pi--) {
    while (n && !matchCompound(n, parts[pi])) n = n.parentElement;
    if (!n) return false;
    n = n.parentElement;
  }
  return true;
}
function qsa(scope, sel) {
  const groups = sel.split(",").map((s) => s.trim()).filter(Boolean);
  const o = [];
  const visit = (el) => {
    for (const c of el.children) {
      if (c.nodeType !== 1) continue;
      if (groups.some((g) => matches(c, g))) o.push(c);
      visit(c);
    }
  };
  visit(scope);
  return o;
}
const body = new El("body");
const htmlRoot = new El("html");
htmlRoot.append(body);
const document = {
  body,
  createElement: (t) => new El(t),
  createTextNode: (t) => new TextNode(t),
  querySelector: (s) => qsa(htmlRoot, s)[0] || null,
  querySelectorAll: (s) => qsa(htmlRoot, s),
  addEventListener: () => {},
};
function mk(tag, id, cls) { const e = new El(tag); if (id) e.id = id; if (cls) e.className = cls; body.append(e); return e; }
mk("button", "artifact", "artifact");
mk("div", "device", "seg");
mk("nav", "nav");
mk("h1", "page-title");
mk("p", "page-sub");
mk("div", "cards", "cards");
mk("span", "run-dot", "statusdot");
mk("span", "run-status");
mk("div", "metrics", "metrics");
mk("code", "cmd");
mk("button", "copy", "ghost");
mk("div", "charts", "charts");
const autoscroll = mk("input", "autoscroll"); autoscroll.checked = true;
mk("button", "clear-log", "ghost");
mk("pre", "log");
mk("button", "btn-run", "primary");
mk("button", "btn-stop");
mk("button", "pack", "ghost");
const modalEl = mk("div", "modal", "modal"); modalEl.hidden = true;
mk("strong", "modal-title");
mk("button", "modal-up", "ghost");
mk("button", "modal-root", "ghost");
mk("button", "modal-close", "ghost");
mk("div", "modal-path", "modalpath");
mk("div", "modal-list", "modallist");
mk("input", "modal-manual");
mk("button", "modal-ok", "primary");
const tipEl = mk("div", "tip", "tip"); tipEl.hidden = true;

/* ── 假 bootstrap（与真实 /api/bootstrap 同形，免起服务）── */
const fld = (name, kind, def, extra = {}) => ({
  name, label: name, kind, default: def, options: [], hint: "",
  domain: "io", owner: "page", advanced: false, group: "", mode: "",
  uiOnly: false, excludes: [], key: name, kindTypes: "", ...extra,
});
const BOOT = {
  device: "CPU", devices: ["CPU"], presets: [],
  pages: [{
    key: "text_train", title: "训练 · 文本模型", subtitle: "", nav: "训练", mode: "",
    artifactKind: null, charts: [],
    domains: ["io", "arch", "batch", "optim", "vram", "debug"].map((id) => ({ id, title: id, blurb: "", open: true })),
    fields: [
      fld("num_layers", "int", "4", { owner: "arch", domain: "arch" }),
      fld("d_model", "int", "128", { owner: "arch", domain: "arch" }),
      fld("num_heads", "int", "4", { owner: "arch", domain: "arch" }),
      fld("d_ff", "int", "512", { owner: "arch", domain: "arch" }),
      fld("seq_len", "int", "256", { owner: "arch", domain: "arch" }),
      fld("positional_encoding", "option", "learned", { owner: "arch", domain: "arch", options: ["learned", "sinusoidal", "alibi", "rope"] }),
      fld("activation", "option", "gelu", { owner: "arch", domain: "arch", options: ["gelu", "swiglu", "relu2"] }),
      fld("norm_type", "option", "layernorm", { owner: "arch", domain: "arch", options: ["layernorm", "rmsnorm"], arg: "norm" }),
      fld("arch_layout", "entry", "", { owner: "arch", domain: "arch", excludes: ["cla_group"] }),
      fld("cla_group", "int", "1", { owner: "arch", domain: "arch" }),
      fld("text_file", "file", ""),
      fld("save_path", "save", "m.nnmodel", { arg: "save" }),
      fld("resume_path", "file", "", { arg: "resume" }),
      fld("epochs", "int", "10"),
      fld("batch_size", "int", "32", { domain: "batch" }),
      fld("accum_steps", "int", "1", { domain: "batch" }),
      fld("optimizer", "option", "adam", { domain: "optim", options: ["adam"] }),
      fld("lr", "float", "0.001", { domain: "optim" }),
      fld("lr_schedule", "option", "fixed", { domain: "optim", options: ["fixed", "cosine"] }),
      fld("precision_preset", "option", "f32 (默认)", { domain: "vram", uiOnly: true }),
      fld("precision_manual", "check", false, { domain: "vram", uiOnly: true }),
      fld("precision_param", "option", "f32", { domain: "vram", group: "prec_slots" }),
    ],
  }],
  nav: [{ group: "训练", pages: ["text_train"] }],
  ckptForbidden: { text_train: ["epochs", "arch_layout"] },
  experimental: [],
  root: ".",
};

const fetchStub = async (url) => {
  const u = new URL(url, "http://x");
  let data = {};
  if (u.pathname === "/api/bootstrap") data = BOOT;
  else if (u.pathname === "/api/state") data = { run: null };
  else if (u.pathname === "/api/role") data = { role: null, exists: false };
  else if (u.pathname === "/api/preview") data = { command: "<stub>", args: {} };
  return { ok: true, status: 200, statusText: "OK", text: async () => JSON.stringify(data) };
};
const sandbox = {
  document,
  window: { devicePixelRatio: 1, innerWidth: 1280, innerHeight: 800, addEventListener: () => {} },
  navigator: { clipboard: { writeText: async () => {} } },
  localStorage: {
    _m: new Map(),
    getItem(k) { return this._m.has(k) ? this._m.get(k) : null; },
    setItem(k, v) { this._m.set(k, String(v)); },
    removeItem(k) { this._m.delete(k); },
  },
  location: { search: "?token=test", href: "http://127.0.0.1:1/?token=test" },
  Event: class { constructor(t) { this.type = t; } },
  EventSource: class { constructor() {} close() {} },
  fetch: fetchStub,
  setTimeout, clearTimeout, URL, URLSearchParams, Float32Array, console,
};
const ctx = vm.createContext(sandbox);
vm.runInContext(fs.readFileSync(APP_JS, "utf8"), ctx, { filename: "app.js" });
const V = (expr) => vm.runInContext(expr, ctx);
let ready = false;
for (let i = 0; i < 200; i++) {
  await new Promise((r) => setTimeout(r, 25));
  try { const S = V("S"); if (S && S.page) { ready = true; break; } } catch { /* 尚未就绪 */ }
}
const fails = [];
if (!ready) {
  process.stdout.write("FAIL: app.js 初始化失败\n" + (document.body.innerHTML || "") + "\n");
  process.exit(1);
}
const ok = (cond, label) => { if (!cond) fails.push(label); };
const eq = (a, b, label) => ok(JSON.stringify(a) === JSON.stringify(b),
  label + "\n    got  " + JSON.stringify(a) + "\n    want " + JSON.stringify(b));
const has = (s, re, label) => ok(re.test(String(s)), label + "（" + re + " 未在 " + s + " 中命中）");

const layerlist = () => document.querySelector("#layerlist");
const rowsOf = () => (layerlist() ? layerlist().children.filter((c) => c.classList.contains("layer")) : []);
const fire = (el, ev) => {
  const fn = el["on" + ev];
  if (!fn) throw new Error("no handler on" + ev);
  fn.call(el, { preventDefault() {}, stopPropagation() {}, dataTransfer: { getData: () => "0" } });
};
const arch = () => V("pageValues('text_train').arch_layout");
const setKind = (i, v) => { const s = rowsOf()[i].querySelectorAll("select"); s[0].value = v; fire(s[0], "change"); };
const setKv = (i, v) => { const s = rowsOf()[i].querySelectorAll("select"); s[1].value = v; fire(s[1], "change"); };
const setMode = (i, mode) => {
  const select = rowsOf()[i].querySelectorAll("select")[2];
  select.value = mode;
  fire(select, "change");
};
const ctxInputs = (i) => {
  const inp = rowsOf()[i].querySelectorAll(".ctxbox input");
  return { win: inp[0], pre: inp[1], str: inp[2] };
};
const clickBtn = (frag) => {
  const bar = layerlist().parentElement.children[0];
  const b = bar.children.find((x) => (x.textContent || "").includes(frag));
  if (!b) throw new Error("button not found: " + frag);
  b.onclick();
};

/* [1] 解析/格式化往返 */
{
  const L = V("parseLayout('own:2@128,share@64:8:2,rla@99,own@256,own',5)");
  eq(L.length, 5, "[1] 条目数");
  eq([L[0].kv, L[0].win, L[0].share], [2, 128, false], "[1] own:2@128");
  eq([L[1].share, L[1].win, L[1].pre, L[1].str], [true, 64, 8, 2], "[1] share@64:8:2");
  eq([L[2].rla, L[2].win], [true, 99], "[1] rla 保留 @");
  eq([L[3].win, L[3].kv], [256, 0], "[1] own@256");
  eq(L[4].win, 0, "[1] 裸 own");
  eq(V("formatLayout(parseLayout('own:2@128,share@64:8:2,rla@99,own@256,own',5))"),
    "own:2@128,share@64:8:2,rla@99,own:0@256,own:0", "[1] 格式化往返");
  eq(V("formatLayout(parseLayout('',4))"), "", "[1] 全默认 ⇒ 空串");
  const bad = V("parseLayout('own:2@abc,own@0',2)");
  eq([bad[0].kv, bad[0].win], [2, 0], "[1] 坏后缀退化为全局、不丢层");
  eq(bad[1].win, 0, "[1] @0 非法");
}

/* [3] normalizeLayout */
{
  const L = V("normalizeLayout([{rla:true,share:false,kv:3,win:5,pre:1,str:2},"
    + "{rla:false,share:false,kv:0,win:0,pre:4,str:5},"
    + "{rla:false,share:true,kv:0,win:0,pre:0,str:0}])");
  eq([L[0].kv, L[0].win, L[0].pre, L[0].str], [0, 5, 1, 2], "[3] RLA 保留上下文");
  eq([L[1].pre, L[1].str], [0, 0], "[3] 窗=0 清 prefix/stride");
}

eq(rowsOf().length, 4, "[page] 初始 4 行");
eq(arch(), "", "[page] 初始 arch_layout 为空");

/* [9] 拖拽仅由把手武装 */
{
  const row = rowsOf()[0];
  ok(row.draggable === false, "[9] 行默认不可拖");
  const handle = row.querySelector(".handle");
  ok(typeof handle.onmousedown === "function", "[9] 把手有 mousedown");
  handle.onmousedown();
  ok(row.draggable === true, "[9] 把手武装拖拽");
  row.draggable = false;
}

/* [4] 上下文输入框 */
{
  setMode(2, "window");
  const c = ctxInputs(2);
  c.win.value = "128";
  fire(c.win, "input");
  eq(arch(), "own:0,own:0,own:0@128,own:0", "[4] oninput 实时写入");
  eq(rowsOf().length, 4, "[4] 不重建列表（不抢焦点）");
  setMode(2, "custom");
  const custom = ctxInputs(2);
  custom.pre.value = "8";
  fire(custom.pre, "input");
  has(arch(), /own:0@128:8:0/, "[4] 前缀进入后缀");
  fire(custom.win, "change");
  eq(rowsOf().length, 4, "[4] onchange 重建");
  const c2 = ctxInputs(2);
  eq(c2.win.value, "128", "[4] 重建保留窗口");
  eq(c2.pre.style.display, "", "[4] 窗>0 时前缀框可见");
  setKind(2, "rla");
  has(arch(), /rla@128:8:0/, "[4] RLA 保留上下文");
  setKind(2, "own");
  setMode(2, "full");
}

/* [2] 按钮保留窗口 */
{
  setMode(0, "window");
  const c = ctxInputs(0);
  c.win.value = "64";
  fire(c.win, "change");
  clickBtn("全部 own");
  eq(arch(), "own:0@64,own:0,own:0,own:0", "[2] 全部 own 保留窗口");
  clickBtn("CLA 2:1");
  eq(arch(), "own:0@64,share,own:0,share", "[2] CLA 示例保留窗口");
  clickBtn("全部 own");
  eq(arch(), "own:0@64,own:0,own:0,own:0", "[2] 回全 own");
}

/* [5] GQA 头数变化 */
{
  setKv(0, "2");
  eq(arch(), "own:2@64,own:0,own:0,own:0", "[5] GQA 2 写入");
  const nh = document.querySelector("#f_num_heads");
  nh.value = "6";
  fire(nh, "input");
  fire(nh, "change");
  const kv0 = rowsOf()[0].querySelectorAll("select")[1];
  ok(kv0.children.some((o) => o.value === "2"), "[5] 头数变化后当前值有选项");
  eq(kv0.value, "2", "[5] 下拉框不空显");
  has(rowsOf()[0].querySelector(".desc").textContent, /GQA 2\/6/, "[5] 描述同步");
  const nh2 = document.querySelector("#f_num_heads");
  nh2.value = "4";
  fire(nh2, "input");
  fire(nh2, "change");
}

/* [6] 删除层同步 */
{
  rowsOf()[3].querySelector(".del").onclick();
  eq(rowsOf().length, 3, "[6] 删后 3 行");
  eq(V("pageValues('text_train').num_layers"), "3", "[6] num_layers 状态");
  eq(document.querySelector("#f_num_layers").value, "3", "[6] 输入框同步");
  eq(arch().split(",").length, 3, "[6] 排布 3 项");
}

/* [7] locks() 断点角色 */
{
  V("S.values.text_train.__resumeRole = 'checkpoint'");
  let threw = null;
  let lk = null;
  try { lk = V("locks()"); } catch (e) { threw = e; }
  ok(!threw, "[7] locks() 在 checkpoint 角色下不抛" + (threw ? "：" + threw.message : ""));
  ok(lk && lk.has("epochs"), "[7] 禁列按页面键取");
  V("S.values.text_train.__resumeRole = null");
}

/* [8] problems() 窗口提示 */
{
  const c = ctxInputs(0);
  c.win.value = "300";
  fire(c.win, "change");
  has(V("problems().join('|')"), /窗口 300 ≥ 序列长度 256/, "[8] 窗 ≥ seq_len 提示");
  setMode(0, "custom");
  const c2 = ctxInputs(0);
  c2.str.value = "1";
  fire(c2.str, "change");
  has(V("problems().join('|')"), /步长 1/, "[8] 步长 1 提示");
  setMode(0, "full");
}

/* [10] 只有逐层排布入口 */
{
  ok(!document.querySelector("#f_model_type"), "[10] 不重复选择模型");
  clickBtn("全部 RLA");
  eq(arch(), "rla,rla,rla", "[10] 全 RLA");
  clickBtn("全部 own");
  eq(arch(), "", "[10] 回到全上下文 Full");
}

if (fails.length) {
  process.stdout.write("FAIL " + fails.length + " 项：\n- " + fails.join("\n- ") + "\n");
  process.exit(1);
}
process.stdout.write("PASS: 架构编辑器回归全过（10 组）\n");
