"""Bind one immutable Kit runtime to one local profile per process."""
import ast
import json
import os
import re
from pathlib import Path
from urllib.parse import urlsplit

MODES = ("drive", "dry-run", "hybrid-veto")


def settings(args):
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", args.session):
        raise ValueError("会话名仅支持 1–48 个英文字母、数字、下划线或短横线")
    root = Path(os.getenv("PFC_HOME") or Path.home() / ".pfc-agent").expanduser().resolve()
    home = root / ("demo" if args.demo else "live") / args.session
    models = [x.strip() for x in os.getenv("PFC_MODEL", "").split(",") if x.strip()]
    base = os.getenv("PFC_API_BASE", "").strip().rstrip("/")
    key = os.getenv("PFC_API_KEY", "").strip()
    if args.demo:
        models, base, key = ["demo-local"], "", ""
    else:
        if not (base and models and key):
            raise ValueError("请设置 PFC_API_BASE、PFC_MODEL 和 PFC_API_KEY，或添加 --demo")
        url = urlsplit(base)
        if not url.hostname or url.username or url.password or url.query or url.fragment or not (
            url.scheme == "https" or
            (url.scheme == "http" and url.hostname in ("localhost", "127.0.0.1", "::1"))
        ):
            raise ValueError("API 地址需要 HTTPS 或本机 HTTP，不能内嵌凭证、查询参数或片段")
    return home, dict(api_base=base, api_key=key, outer_models=models,
                      world_models=models, server={"default_mode": args.mode})


def allowed(code):
    """Accept only literal top-level writes and simple reads of world."""
    if not code.strip():
        return True
    if len(code) > 8192:
        return False
    try:
        body = ast.parse(code).body
        if len(body) > 12:
            return False
        for stmt in body:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                return False
            target = stmt.targets[0]
            if isinstance(target, ast.Name) and target.id == "result":
                node = stmt.value
                if isinstance(node, ast.Name) and node.id == "world":
                    continue
                if not world_key(node):
                    return False
            elif world_key(target):
                if any(not isinstance(n, (ast.Constant, ast.List, ast.Dict, ast.UnaryOp,
                                          ast.USub, ast.Load)) for n in ast.walk(stmt.value)):
                    return False
                data = ast.literal_eval(stmt.value)
                if json.loads(json.dumps(data, allow_nan=False)) != data:
                    return False
            else:
                return False
        return True
    except (SyntaxError, TypeError, ValueError, OverflowError, RecursionError):
        return False


def world_key(node):
    return (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
            and node.value.id == "world" and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, str))


class Demo:
    def chat(self, messages, **kwargs):
        msg = json.loads(messages[-1]["content"])["input"]
        if msg:
            plan = dict(intent="保存最近一条消息", say="本地演示 · 收到 " + msg,
                        code="world['last'] = " + repr(msg))
        else:
            plan = dict(intent="查看当前状态", say="本地演示 · 查看状态", code="result = world")
        plan["alternatives"] = [dict(intent="只读", code="result = world", say="本地演示 · 只读")]
        return json.dumps(plan), "demo-local", 0


def start(args):
    home, cfg = settings(args)
    from .core import config
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    config.RUNS_DIR = home
    config.load_config = lambda: cfg
    # The core launches an isolated interpreter. Pin both pipe encodings there.
    from .core import sandbox
    sandbox.RUNNER_CODE = ("import sys\nsys.stdin.reconfigure(encoding='utf-8')\n"
                           "sys.stdout.reconfigure(encoding='utf-8')\n" + sandbox.RUNNER_CODE)
    from .core import server as s
    if args.demo:
        s.llm = Demo()
    s.SYSTEM_PROMPT += """
外壳限制：code 只允许为空、world['键'] = JSON 兼容的 Python 字面量、
result = world 或 result = world['键']。禁止调用、导入、循环和任意其他表达式。
没有用户授权修改时选择只读，所有备选也须遵守用户的范围。"""
    run = s.sandbox.run

    def guarded(world_obj, code, reading=None, simulate=False):
        if not allowed(code):
            return dict(ok=False, failed=True, error="Action rejected", changed=False,
                        changes=[], delta=0, world=world_obj, result="外壳拒绝了不支持的动作")
        return run(world_obj, code, reading=reading, simulate=simulate)

    s.sandbox.run = guarded
    return s


def train(server, steps=10):
    if type(steps) is not int or not 1 <= steps <= 100:
        raise ValueError("训练步数范围为 1–100")
    return server.trainer.manual_burst(n_steps=steps)


def metrics(server):
    return dict(steps=server.trainer.step_count, factual=server.trainer.n_factual,
                counterfactual=server.trainer.n_cf, latest=server.trainer.metrics_history[-1:])


def serve(s, port, demo):
    from flask import request, abort, jsonify
    from threading import Thread
    s.app.config["MAX_CONTENT_LENGTH"] = 32768
    host = f"127.0.0.1:{port}"

    @s.app.before_request
    def local():
        if request.host != host or request.headers.get("Origin", "http://" + host) != "http://" + host:
            abort(403)
        if request.method == "POST":
            data = request.get_json(silent=True)
            if not isinstance(data, dict):
                abort(400)
            if data.get("type") == "set_model" and data.get("model") not in s.OUTER_MODELS:
                abort(400)
            if data.get("type") == "train_burst" or request.path == "/api/train":
                steps = data.get("steps", 10)
                if type(steps) is not int or not 1 <= steps <= 100:
                    abort(400)

    @s.app.get("/api/metrics")
    def get_metrics():
        return jsonify(metrics(s))

    @s.app.post("/api/train")
    def post_train():
        rec = train(s, request.json.get("steps", 10))
        return jsonify(ok=bool(rec), train=rec, reason=None if rec else "need_four_samples")

    @s.app.get("/api/health")
    def health():
        return jsonify(ok=worker.is_alive(), demo=demo, phase=s.state["phase"])

    def page():
        html = s.WEB_INDEX.read_text(encoding="utf8")
        html = html.replace("PFC-World × OpenSkydive", "Free Life Agent")
        html = html.replace("msgs.length !== lastMsgCount", "JSON.stringify(msgs) !== lastMsgCount")
        html = html.replace("lastMsgCount = msgs.length", "lastMsgCount = JSON.stringify(msgs)")
        if demo:
            html = html.replace("<body>", '<body><div style="padding:8px;color:#38bdf8">DEMO · 本地固定回复，无外部模型</div>')
        return html

    s.app.view_functions["index"] = page
    worker = Thread(target=s.worker, daemon=True)
    worker.start()
    print("http://" + host, flush=True)
    s.app.run(host="127.0.0.1", port=port, use_reloader=False, threaded=True)
