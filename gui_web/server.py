"""neuralnet.cpp 本地 Web UI 服务端（标准库实现，无第三方依赖）

用法：
    python gui_web/server.py            # 随机端口 + 自动开浏览器
    python gui_web/server.py --no-open  # 只打印 URL
    python gui_web/server.py --port 8765

设计：
  · **只绑 127.0.0.1**，且每个 /api 请求都要带启动时生成的一次性 token
    （防止同机其它页面误打或恶意页面跨站调用）；
  · 语义真源仍然在 `cli_controllers`：这里只做"参数 → 命令行 → 子进程"的搬运；
  · 日志/指标用 SSE 推给浏览器（单向流，比轮询省事且实时）；事件带历史，
    所以关掉页面再打开能接上仍在运行的任务，也能回看上一次运行的完整日志；
  · 文件浏览走服务端 `/api/browse` —— 浏览器拿不到本地路径，这条路是必需的。
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import secrets
import sys
import threading
import tempfile
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import cli_controllers as cc          # noqa: E402
from memory_estimate import memory_lines
from gui_web import schema as S       # noqa: E402

STATIC_DIR = HERE / "static"
TOKEN = secrets.token_urlsafe(18)

FILE_TYPES = {
    "model": [("模型文件", "*.nnmodel *.bin *.pt *.onnx *.nnpkg"), ("所有文件", "*.*")],
    "checkpoint": [("训练断点", "*.nnckpt *.nnmodel *.bin"), ("所有文件", "*.*")],
    "dataset": [("数据集", "*.nndataset"), ("所有文件", "*.*")],
    "text": [("文本文件", "*.txt *.jsonl"), ("所有文件", "*.*")],
    "vocab": [("词表", "*.nnvocab"), ("所有文件", "*.*")],
    "package": [("训练包", "*.nnpkg"), ("所有文件", "*.*")],
}


# ================================================================
#  运行器：一次只跑一个子进程；事件带历史，重开页面可回放
# ================================================================
HISTORY_MAX = 5000          # 保留的事件条数（页面重开就靠它重放日志）


class RunSession:
    """一次运行的可回放记录。

    事件（start/out/err/metric/done）同时写进 history 并唤醒所有跟随着：
    SSE 连接按"游标 + 条件变量"跟随同一份 history——所以**关掉页面再打开能
    重放整段日志**，多个标签页也能同时看同一次运行（旧实现是单消费者队列，
    谁读走就没了）。
    """

    def __init__(self, run_id: str, page: str = ""):
        self.id = run_id
        self.page = page
        self.command = ""
        self.started = time.time()
        self.ended: Optional[float] = None
        self.exit_code: Optional[int] = None
        self.finished = False
        self.controller = None
        self.lock = threading.Condition()   # 保护 history，同时给跟随者发唤醒
        self._history: List[Dict[str, Any]] = []
        self._dropped = 0                   # 被裁掉的最早事件数（游标空间）

    # ── 事件 ──
    def _append_locked(self, event: Dict[str, Any]) -> None:
        self._history.append(event)
        excess = len(self._history) - HISTORY_MAX
        if excess > 0:
            del self._history[:excess]
            self._dropped += excess
        self.lock.notify_all()

    def push(self, event: Dict[str, Any]) -> None:
        with self.lock:
            self._append_locked(event)

    def finish(self, code: int) -> None:
        """幂等收尾：done 只推一次（completion 回调与 worker 都会调到这里）"""
        with self.lock:
            if self.finished:
                return
            self.exit_code = code
            self.ended = time.time()
            self._append_locked({"type": "done", "code": code})
            self.finished = True
            self.lock.notify_all()

    # ── 跟随（每个 SSE 连接一个游标，互不抢事件）──
    def subscribe(self) -> Tuple[int, int]:
        """(起始游标, 已被裁掉的更早事件数)——游标从历史开头算起"""
        with self.lock:
            return self._dropped, self._dropped

    def follow(self, cursor: int):
        """从 cursor 起按序产出事件；None = 心跳；跑完且取完后结束"""
        while True:
            event = None
            with self.lock:
                cursor = max(cursor, self._dropped)
                if cursor - self._dropped < len(self._history):
                    event = self._history[cursor - self._dropped]
                    cursor += 1
                elif self.finished:
                    return
                else:
                    self.lock.wait(0.5)
            yield event

    def snapshot(self) -> Dict[str, Any]:
        proc = getattr(self.controller, "process", None) if self.controller is not None else None
        alive = bool(proc is not None and proc.poll() is None)
        with self.lock:
            return {
                "id": self.id, "page": self.page, "command": self.command,
                "running": not self.finished, "exit_code": self.exit_code,
                "started": self.started, "ended": self.ended,
                "elapsed": round((self.ended or time.time()) - self.started, 1),
                "pid": getattr(proc, "pid", None), "alive": alive,
                "events": len(self._history), "dropped": self._dropped,
            }


class Runner:
    def __init__(self):
        self.current: Optional[RunSession] = None
        self.experimental: Dict[str, Any] = {}
        self.lock = threading.Lock()

    def busy(self) -> bool:
        with self.lock:
            return self.current is not None and not self.current.finished

    def state(self) -> Optional[Dict[str, Any]]:
        with self.lock:
            session = self.current
        return session.snapshot() if session is not None else None

    def start(self, spec: S.PageSpec, values: Dict[str, Any]) -> RunSession:
        with self.lock:
            if self.current is not None and not self.current.finished:
                raise RuntimeError("已有任务在运行")
            session = RunSession(secrets.token_hex(6), spec.key)
            self.current = session

        try:
            ctrl = spec.controller_obj()
            session.controller = ctrl
            if self.experimental:
                ctrl.set_experimental(self.experimental)
            ctrl.set_output_callback(lambda line: session.push({"type": "out", "line": line}))
            ctrl.set_error_callback(lambda line: session.push({"type": "err", "line": line}))
            ctrl.set_metric_callback(
                lambda m: session.push({"type": "metric", "name": m.name, "value": m.value}))
            ctrl.set_completion_callback(session.finish)

            args = spec.collect(values)
            cmd = ctrl._build_command(**args)
            session.command = quote(cmd)
            session.push({"type": "start", "command": session.command, "args": args})
        except Exception as exc:
            # 收尾失败（如 exe 缺失）也必须让 session 落地：否则 current 永远
            # "运行中"，前端被 409 卡死且无法停止
            session.push({"type": "err", "line": f"[启动失败] {exc}"})
            session.finish(-1)
            with self.lock:
                if self.current is session:
                    self.current = None
            raise

        def worker():
            code = -1
            try:
                code = ctrl.run(**args)
            except Exception as exc:                      # 启动失败也要给前端一个明确结局
                session.push({"type": "err", "line": f"[异常] {exc}"})
                traceback.print_exc()
            finally:
                session.finish(code)                      # 幂等：completion 回调可能已收尾

        threading.Thread(target=worker, name=f"run-{session.id}", daemon=True).start()
        return session

    def stop(self) -> Dict[str, Any]:
        with self.lock:
            session = self.current
        if session is None or session.finished or session.controller is None:
            return {"stopped": False, "reason": "没有运行中的任务"}
        session.controller.cancel()
        return {"stopped": True, "run_id": session.id}


RUNNER = Runner()


def quote(argv: List[str]) -> str:
    return " ".join(f'"{a}"' if (" " in a or "\t" in a) else str(a) for a in argv)


# ================================================================
#  HTTP
# ================================================================
class Handler(BaseHTTPRequestHandler):
    server_version = "nn-gui-web/1.0"
    protocol_version = "HTTP/1.1"

    # ── 基础 ──
    def log_message(self, fmt, *args):        # 静默默认日志（避免刷屏）
        pass

    def _send(self, code: int, body: bytes, ctype: str, extra: Optional[Dict[str, str]] = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _fail(self, code: int, msg: str):
        self._json({"error": msg}, code)

    def _body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if not length:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return {}

    def _token_ok(self, query: Dict[str, List[str]]) -> bool:
        supplied = (query.get("token") or [None])[0] or self.headers.get("X-Token")
        header = self.headers.get("Authorization") or ""
        if header.startswith("Bearer "):
            supplied = header[7:]
        return bool(supplied) and secrets.compare_digest(supplied, TOKEN)

    # ── 路由 ──
    def do_GET(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if url.path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        if url.path in ("/", "/index.html"):
            return self._serve_static("app.html")
        if url.path.startswith("/static/"):
            return self._serve_static(url.path[len("/static/"):])
        if url.path == "/api/stream":
            if not self._token_ok(query):
                return self._fail(401, "bad token")
            return self._stream(query)
        if not self._token_ok(query):
            return self._fail(401, "bad token")
        if url.path == "/api/bootstrap":
            return self._json(bootstrap())
        if url.path == "/api/state":
            return self._json({"run": RUNNER.state()})
        if url.path == "/api/browse":
            return self._browse(query)
        if url.path == "/api/role":
            path = (query.get("path") or [""])[0]
            return self._json({"role": S.model_file_role(path) if path else None,
                               "exists": bool(path) and Path(path).exists()})
        if url.path == "/api/text":
            return self._read_text((query.get("path") or [""])[0])
        return self._fail(404, "not found")

    def do_POST(self):
        url = urlparse(self.path)
        query = parse_qs(url.query)
        if not self._token_ok(query):
            return self._fail(401, "bad token")
        body = self._body()
        try:
            if url.path == "/api/preview":
                return self._preview(body)
            if url.path == "/api/run":
                return self._run(body)
            if url.path == "/api/stop":
                return self._json(RUNNER.stop())
            if url.path == "/api/device":
                S.DeviceContext.set(str(body.get("device")))
                return self._json({"device": S.DeviceContext.get()})
            if url.path == "/api/experimental":
                RUNNER.experimental = dict(body.get("selections") or {})
                return self._json({"ok": True})
            if url.path == "/api/canvas":
                return self._canvas(body)
            if url.path == "/api/tempfile":
                return self._tempfile(body)
            if url.path == "/api/pack":
                return self._pack(body)
        except Exception as exc:
            traceback.print_exc()
            return self._fail(500, str(exc))
        return self._fail(404, "not found")

    # ── 静态文件 ──
    def _serve_static(self, name: str):
        root = STATIC_DIR.resolve()
        target = (STATIC_DIR / name).resolve()
        # is_relative_to 而非 startswith：前缀字符串比较会放行同前缀的兄弟目录
        if not target.is_relative_to(root) or not target.is_file():
            return self._fail(404, "not found")
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self._send(200, target.read_bytes(), ctype)

    # ── API 实现 ──
    def _preview(self, body: Dict[str, Any]):
        spec = S.page(str(body.get("page")))
        values = body.get("values") or {}
        argv = spec.command(values)
        response = {"command": quote(argv), "args": spec.collect(values)}
        if body.get("page") == "text_train":
            response["memory"] = memory_lines(values)
        return self._json(response)

    def _run(self, body: Dict[str, Any]):
        spec = S.page(str(body.get("page")))
        values = body.get("values") or {}
        if RUNNER.busy():
            return self._fail(409, "已有任务在运行")
        session = RUNNER.start(spec, values)
        return self._json({"run_id": session.id})

    def _sse(self, event: Dict[str, Any]):
        payload = json.dumps(event, ensure_ascii=False)
        self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _stream(self, query: Dict[str, List[str]]):
        """订阅当前运行：先把历史（含命令与已完成的行）整段重放，再跟着推新的。

        页面重开 / 多标签页 / 运行结束后才打开页面，走的是同一条路 —— 都能看到
        完整日志；已结束的运行重放完 done 就正常断开。
        """
        session = RUNNER.current
        want = (query.get("run_id") or [""])[0]
        if session is None or (want and want != session.id):
            return self._json({"error": "没有可订阅的任务"}, 404)
        cursor, dropped = session.subscribe()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        follower = session.follow(cursor)
        try:
            if dropped:
                self._sse({"type": "out",
                           "line": f"[系统] 只保留最近 {HISTORY_MAX} 条事件，更早的 {dropped} 条已丢弃"})
            for event in follower:
                if event is None:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                else:
                    self._sse(event)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError, OSError):
            pass
        finally:
            follower.close()
            try:
                self.close_connection = True
            except Exception:
                pass

    def _browse(self, query: Dict[str, List[str]]):
        raw = (query.get("path") or [""])[0]
        kind = (query.get("kind") or ["file"])[0]
        base = Path(raw).expanduser() if raw else S.ROOT
        if base.is_file():
            base = base.parent
        if not base.is_dir():
            base = S.ROOT
        try:
            entries = []
            for child in sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())):
                if child.name.startswith("."):
                    continue
                is_dir = child.is_dir()
                if not is_dir and kind == "dir":
                    continue
                try:
                    size = child.stat().st_size if not is_dir else 0
                except OSError:
                    size = 0
                entries.append({"name": child.name, "path": str(child),
                                "dir": is_dir, "size": size})
        except OSError as exc:
            return self._fail(400, f"无法读取目录：{exc}")
        drives = [str(Path(d)) for d in getattr(os, "listdrives", lambda: [])()] or []
        return self._json({
            "cwd": str(base),
            "parent": str(base.parent) if base.parent != base else None,
            "root": str(S.ROOT),
            "drives": drives,
            "filter": FILE_TYPES.get(kind, []),
            "entries": entries,
        })

    def _canvas(self, body: Dict[str, Any]):
        """画板像素 → 临时 CSV（784 值），返回路径给 --input"""
        pixels = body.get("pixels") or []
        if len(pixels) != 784:
            return self._fail(400, f"需要 784 个像素值，收到 {len(pixels)}")
        fd, path = tempfile.mkstemp(prefix="nn_canvas_", suffix=".csv")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(",".join(f"{float(v):.4f}" for v in pixels) + "\n")
        return self._json({"path": path})

    def _tempfile(self, body: Dict[str, Any]):
        prefix = str(body.get("prefix") or "nn_tmp_")
        suffix = str(body.get("suffix") or ".txt")
        fd, path = tempfile.mkstemp(prefix=prefix, suffix=suffix)
        os.close(fd)
        return self._json({"path": path})

    def _read_text(self, path: str):
        """读回一段文本（仅限临时目录 / 工程目录，避免变成任意文件读取）"""
        if not path:
            return self._fail(400, "缺少 path")
        target = Path(path).resolve()
        allowed = (Path(tempfile.gettempdir()).resolve(), S.ROOT.resolve())
        if not any(target.is_relative_to(base) for base in allowed):
            return self._fail(403, "只允许读临时目录或工程目录内的文件")
        try:
            data = target.read_text(encoding="utf-8", errors="replace")[:200_000]
        except OSError as exc:
            return self._fail(404, str(exc))
        return self._json({"text": data})

    def _pack(self, body: Dict[str, Any]):
        """把当前配方 + 数据打成 .nnpkg（低频动作，输出到工程根）"""
        from train_pkg import pack, PKG_EXT
        spec = S.page(str(body.get("page")))
        values = body.get("values") or {}
        args = spec.collect(values)
        data: Dict[str, str] = {}
        train_key = "text_file" if spec.key == "text_train" else "dataset"
        if args.get(train_key):
            data["train"] = args.pop(train_key)
        if not data:
            return self._fail(400, "未设置训练数据路径，无法导出")
        device = "gpu" if args.pop("gpu", False) else "cpu"
        name = Path(str(args.get("save") or "run")).stem or "run"
        cfg = {"format_version": 1, "name": name,
               "task": "gpt" if spec.key == "text_train" else "mnist",
               "device": device, "data": data, "hyperparameters": args}
        out = S.ROOT / f"{name}{PKG_EXT}"
        manifest = pack(cfg, str(out), base_dir=S.ROOT)
        return self._json({"path": str(out), "files": len(manifest["package"]["data"])})


# ================================================================
#  bootstrap：前端启动时一次性拿到全部 schema
# ================================================================
def _field_payload(f: S.Field) -> Dict[str, Any]:
    return {
        "name": f.name, "label": f.label, "kind": f.kind,
        "default": f.default, "options": list(f.options), "hint": f.hint,
        "domain": f.domain, "owner": f.owner, "advanced": f.advanced,
        "group": f.group, "mode": f.mode, "uiOnly": f.ui_only,
        "excludes": list(f.excludes), "key": f.key,
        "kindTypes": f.cast or "",
    }


def bootstrap() -> Dict[str, Any]:
    pages = []
    for group, specs in S.nav_groups():
        for spec in specs:
            pages.append({
                "key": spec.key, "title": spec.title, "subtitle": spec.subtitle,
                "nav": group, "mode": spec.mode,
                "artifactKind": spec.artifact_kind,
                "charts": [{"title": t, "metrics": list(m)} for t, m in spec.chart_metrics],
                "domains": [{"id": d.id, "title": d.title, "blurb": d.blurb, "open": d.open}
                            for d in spec.domains],
                "fields": [_field_payload(f) for f in spec.fields],
            })
    return {
        "device": S.DeviceContext.get(),
        "devices": list(S.DEVICE_OPTIONS),
        "presets": list(S.PRECISION_PRESETS),
        "pages": pages,
        "nav": [{"group": g, "pages": [p.key for p in ps]} for g, ps in S.nav_groups()],
        # 断点续训禁列（按页面给**字段名**，前端用来禁用 + 说明）
        "ckptForbidden": {
            spec.key: [f.name for f in spec.fields
                       if f.kind not in ("label", "virtual") and f.key in S.CKPT_RESUME_FORBIDDEN_KEYS]
            for spec in S.PAGES.values()
        },
        "experimental": [
            {"key": k, "label": v["label"], "desc": v["desc"], "kind": v["kind"],
             "default": str(v.get("default", "0")),
             "min": v.get("min"), "max": v.get("max")}
            for k, v in cc.EXPERIMENTAL_OPTIONS.items()
        ],
        "root": str(S.ROOT),
    }


# ================================================================
#  入口
# ================================================================
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="neuralnet.cpp Web UI 服务端")
    ap.add_argument("--port", type=int, default=0, help="0 = 随机端口")
    ap.add_argument("--no-open", action="store_true", help="不自动打开浏览器")
    ap.add_argument("--url-file", default="", help="把启动 URL 写到这个文件（供脚本取用）")
    args = ap.parse_args(argv)

    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    httpd.daemon_threads = True
    port = httpd.server_address[1]
    url = f"http://127.0.0.1:{port}/?token={TOKEN}"
    print(f"[nn-gui-web] 已启动：{url}", flush=True)
    print(f"[nn-gui-web] 工程目录：{S.ROOT}", flush=True)
    if args.url_file:
        Path(args.url_file).write_text(url, encoding="utf-8")
    if not args.no_open:
        threading.Thread(target=lambda: (time.sleep(0.4), webbrowser.open(url)),
                         daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[nn-gui-web] 退出", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
