"""Live PFC + OpenSkydive + Real-Time PyTorch Training Web Server.

Launch via: python -m src.server  (or 2-一键启动实时控制台.cmd)
All paths are relative to project root; zero hardcoded machine paths.
"""
import json
import logging
import shutil
import sqlite3
import threading
import time
from pathlib import Path

from flask import Flask, jsonify, request, send_file

from .config import DATA_DIR, RUNS_DIR, ensure_runtime_dirs, load_config
from .llm_client import LLMClient
from .pfc_core import PFCController
from .sandbox import ActionSandbox, dump
from .world_model import OnlineWorldTrainer, OpenSkydiveEngine

ensure_runtime_dirs()
cfg = load_config()

SEED_DB = DATA_DIR / "seed_life.sqlite"
LIVE_DB = RUNS_DIR / "live.sqlite"
TRAIN_LOG = RUNS_DIR / "training_log.jsonl"
WEB_INDEX = Path(__file__).resolve().parent / "web" / "index.html"

if not LIVE_DB.exists() and SEED_DB.exists():
    shutil.copy2(SEED_DB, LIVE_DB)

db = sqlite3.connect(str(LIVE_DB), check_same_thread=False)
db.execute("create table if not exists experience(id integer primary key, entry text, world text)")

mu = threading.Condition()
llm = LLMClient(cfg)
pfc = PFCController(seed=int(cfg.get("training", {}).get("seed", 42)))
sandbox = ActionSandbox()
trainer = OnlineWorldTrainer(TRAIN_LOG, cfg=cfg)
skydive = OpenSkydiveEngine(trainer, sandbox)

history = [
    json.loads(x[0])
    for x in db.execute("select entry from experience order by id desc limit 256")
][::-1]
last_w = db.execute("select world from experience order by id desc limit 1").fetchone()
world = json.loads(last_w[0]) if last_w else {}

srv_cfg = cfg.get("server") or {}
OUTER_MODELS = cfg.get("outer_models") or ["bailian/qwen3.8-max"]
WORLD_MODELS = cfg.get("world_models") or ["bailian/qwen3.8-flash"]

inbox = []
state = dict(
    paused=True,  # Start paused by default so friends don't burn API quota before ready
    executing=False,
    step_once=False,
    phase="初始化",
    model=OUTER_MODELS[0],
    world_model=WORLD_MODELS[0],
    mode=srv_cfg.get("default_mode", "drive"),
    auto_interval=int(srv_cfg.get("auto_interval_sec", 15)),
    rounds=0,
    calls=0,
    error="",
    brain=dict(action="INIT", hidden_norm=0.0, hormones=dict(pfc.hormones.hormones)),
    events=[],
    messages=[],
    last_evals=[],
    last_chosen=None,
    last_train=None,
)

for e in history[-24:]:
    if e.get("input"):
        state["messages"].append(["你", e["input"]])
    if e.get("say"):
        state["messages"].append(["Agent", e["say"]])

app = Flask(__name__, static_folder=None)
logging.getLogger("werkzeug").setLevel(logging.ERROR)


def stamp():
    return time.strftime("%H:%M:%S")


def log_event(stage, text):
    with mu:
        state["phase"] = stage
        state["events"].append([stamp(), stage, str(text)[:200]])
        if len(state["events"]) > 100:
            state["events"] = state["events"][-100:]


def snapshot(w):
    raw = dump(w)
    return dict(keys=list(w)[:64], data=raw[:3200], size=len(raw.encode("utf8")))


def clean_options(raw_plan: dict):
    opts = []
    main = dict(
        intent=str(raw_plan.get("intent") or ""),
        say=str(raw_plan.get("say") or ""),
        code=str(raw_plan.get("code") or ""),
        simulate=bool(raw_plan.get("simulate", False)),
    )
    opts.append(main)
    for alt in (raw_plan.get("alternatives") or [])[:2]:
        if isinstance(alt, dict):
            opts.append(dict(
                intent=str(alt.get("intent") or main["intent"]),
                say=str(alt.get("say") or main["say"]),
                code=str(alt.get("code") or ""),
                simulate=bool(alt.get("simulate", False)),
            ))
    return opts


SYSTEM_PROMPT = """你是一个运行在本地数字沙箱中的持续智能体（拥有 PFC 激素状态、海马记忆与 OpenSkydive 安全门保护）。
你会收到你的内部状态、记忆检索与人类消息。若人类向你说话，请自然回应（不要像体检报告一样背诵激素数字，让情绪自然流露在语气与决策里）。
每轮只返回一个合法 JSON 对象，字段：
- intent: 简短公开意图
- say: 面向人类的中文回复
- code: 可空的 Python 代码片段（直接读写 dict 变量 `world`，可用 `now_iso()`，把返回观测赋给 `result`，写嵌套键前先用 setdefault 或判断存在性）
- simulate: 布尔值（true 仅试演，false 提交变化）
- alternatives: 数组，含 1~2 个后果不同的备选方案，每项含 intent, say, code, simulate。
只输出纯 JSON 对象，不要 Markdown 代码块。"""


def warmup():
    log_event("预热", "正在按严格因果顺序预热 PFC 记忆与在线 PyTorch 世界模型...")
    rows = [
        (rid, json.loads(e), json.loads(w))
        for rid, e, w in db.execute("select id, entry, world from experience order by id")
    ]
    prev_w = {}
    n_trained = 0
    for rid, e, post_w in rows:
        txt = f"{e.get('input','')} {e.get('intent','')} {str(e.get('outcome',''))[:180]}"
        pfc.memory.add(rid, txt, dict(intent=str(e.get("intent", ""))[:80], failed=bool(e.get("failed"))))
        code = e.get("code") or ""
        if code.strip():
            sim = bool(e.get("simulate"))
            pred = trainer.predict(prev_w, code, e.get("intent") or "", sim)
            yf = bool(e.get("failed"))
            yc = bool(e.get("changes")) and not sim and not yf
            rec = trainer.observe_and_train(
                ep_id=rid, feat=pred["_feat"], y_failed=yf, y_changed=yc,
                y_delta=float(e.get("delta") or 0), pred_before=pred,
                n_grad_steps=2, source="warmup",
            )
            n_trained += 1
            with mu:
                state["last_train"] = rec
        prev_w = post_w
    with mu:
        state["brain"] = pfc.read("系统启动恢复", contact=False, ongoing=bool(rows))
    log_event("就绪", f"因果预热完成（{n_trained} 步），当前默认暂停自主循环；发送对话或点击“恢复运行”即可启动")


def run_cycle(msg=""):
    global world
    with mu:
        cur_model = state["model"]
        cur_mode = state["mode"]
        cur_w = json.loads(dump(world))
        next_id = (history[-1]["id"] + 1) if history else 1
        recent = [
            {k: e.get(k) for k in ("id", "input", "say", "intent", "outcome", "failed")}
            for e in history[-4:]
        ]

    log_event("PFC", ("收到你的消息: " + msg[:50]) if msg else f"自主循环 · 第 {next_id} 步")
    brain_out = pfc.read(msg or (recent[-1]["intent"] if recent else "自主思考"), contact=bool(msg), ongoing=True)
    with mu:
        state["brain"] = brain_out

    payload = dict(
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
        input=msg,
        pfc_state=brain_out,
        world=snapshot(cur_w),
        recent=recent,
    )
    log_event("规划", f"外层模型 {cur_model} 生成候选方案...")
    models_try = [cur_model] + [m for m in OUTER_MODELS if m != cur_model]
    txt, used_m, sec = llm.chat(
        [dict(role="system", content=SYSTEM_PROMPT), dict(role="user", content=dump(payload))],
        models=models_try,
        temperature=0.4,
        max_tokens=2000,
    )
    with mu:
        state["calls"] += 1
        state["model"] = used_m

    raw_plan = json.loads(txt[txt.index("{") : txt.rindex("}") + 1])
    options = clean_options(raw_plan)
    log_event("OpenSkydive", f"收到 {len(options)} 个候选 ({sec}s) · 静态安全门 + 隔离 Dry-Run 校验中")

    chosen_idx, public_evals, chosen_eval, cf_samples = skydive.evaluate_candidates(cur_w, options, mode=cur_mode)
    chosen = dict(options[chosen_idx])
    eff_sim = bool(chosen["simulate"]) or (cur_mode == "dry-run")

    with mu:
        state["last_evals"] = public_evals
        state["last_chosen"] = chosen_idx

    res = sandbox.run(cur_w, chosen["code"], simulate=eff_sim)
    next_w = res["world"]
    failed = res["failed"]
    eff_changed = res["changed"]
    delta = res["delta"]

    log_event("训练", f"PyTorch 分层在线反传 (+1 真实步, +{len(cf_samples)} 反事实)")
    train_rec = trainer.observe_and_train(
        ep_id=next_id, feat=chosen_eval["_feat"], y_failed=failed, y_changed=eff_changed,
        y_delta=delta, pred_before=chosen_eval["_wm_pred"], extra_cf=cf_samples,
        n_grad_steps=3, source="live",
    )
    hm_out = pfc.write(
        ep_id=next_id,
        text=f"{msg} {chosen['intent']} {res['result'][:180]}",
        meta=dict(intent=chosen["intent"][:80], failed=failed),
        changed=eff_changed,
        failed=failed,
        surprise=train_rec["surprise"],
        contact=bool(msg),
    )

    entry = dict(
        id=next_id, time=stamp(), input=msg, intent=chosen["intent"], say=chosen["say"],
        code=chosen["code"], simulate=eff_sim, model=used_m, skydive_mode=cur_mode,
        options=options, decision=dict(index=chosen_idx, evals=public_evals),
        outcome=res["result"], changes=res["changes"], failed=failed, delta=delta,
        brain={**brain_out, **hm_out}, error=train_rec["surprise"],
    )
    with mu:
        with db:
            db.execute("insert into experience values (?,?,?)", (next_id, dump(entry), dump(next_w)))
        world = next_w
        history.append(entry)
        if len(history) > 256:
            history[:] = history[-256:]
        if chosen["say"]:
            state["messages"].append(["Agent", chosen["say"]])
            if len(state["messages"]) > 60:
                state["messages"] = state["messages"][-60:]
        state["brain"].update(hm_out)
        state["last_train"] = train_rec
        state["error"] = ""
        state["rounds"] += 1
    log_event("完成", f"#{next_id} fail={failed} delta={delta:+d}B loss={train_rec['total_loss']:.4f}")


def worker():
    warmup()
    last_auto = 0.0
    while True:
        msg = ""
        with mu:
            state["executing"] = False
            has_chat = len(inbox) > 0
            manual = state["step_once"]
            now = time.time()
            due = (not state["paused"]) and ((now - last_auto) >= state["auto_interval"])
            if not (has_chat or manual or due):
                mu.wait(timeout=1.0)
                continue
            if has_chat:
                msg = inbox.pop(0)
            state["step_once"] = False
            state["executing"] = True
        try:
            run_cycle(msg=msg)
            last_auto = time.time()
        except Exception as exc:  # noqa: BLE001
            with mu:
                state["error"] = str(exc)[:220]
            log_event("错误", str(exc)[:180])
            time.sleep(3)


@app.get("/")
def index():
    return send_file(WEB_INDEX)


@app.get("/state")
def api_state():
    with mu:
        return jsonify(
            paused=state["paused"], executing=state["executing"], phase=state["phase"],
            model=state["model"], available_models=OUTER_MODELS, skydive_mode=state["mode"],
            rounds=state["rounds"], calls=state["calls"], error=state["error"],
            brain=state["brain"], events=state["events"][-40:], messages=state["messages"][-40:],
            last_evals=state["last_evals"], last_chosen=state["last_chosen"],
            last_train=state["last_train"], training_history=trainer.metrics_history[-180:],
            kpis=dict(
                step_count=trainer.step_count, n_factual=trainer.n_factual, n_cf=trainer.n_cf,
                n_fail_buf=len(trainer.fail_buffer), n_ok_buf=len(trainer.ok_buffer),
                gate_blocks=trainer.gate_blocks,
            ),
            world=world, history=history[-12:], pending=len(inbox),
        )


@app.post("/event")
def api_event():
    req = request.get_json(silent=True) or {}
    kind = req.get("type")
    if kind == "train_burst":
        rec = trainer.manual_burst(n_steps=int(req.get("steps", 10)))
        if rec:
            with mu:
                state["last_train"] = rec
            log_event("训练", f"手动触发 10 步分层训练 · loss={rec['total_loss']:.4f}")
        return jsonify(ok=True, train=rec)
    with mu:
        if kind == "pause":
            state["paused"] = True
            log_event("控制", "已暂停自主循环")
        elif kind == "resume":
            state["paused"] = False
            state["error"] = ""
            log_event("控制", "已恢复自主循环")
        elif kind == "step_once":
            state["step_once"] = True
            log_event("控制", "触发单步规划与在线训练")
        elif kind == "set_mode" and req.get("mode") in ("drive", "dry-run", "hybrid-veto"):
            state["mode"] = req["mode"]
            log_event("模式", f"OpenSkydive 切换为 {req['mode']}")
        elif kind == "set_model" and req.get("model") in OUTER_MODELS:
            state["model"] = req["model"]
            log_event("模型", f"外层模型切换为 {req['model']}")
        elif kind == "override_hormones" and isinstance(req.get("hormones"), dict):
            hm = pfc.hormones.override(req["hormones"])
            state["brain"]["hormones"] = hm
            log_event("基数", f"强行设定情绪基数: {req.get('preset','自定义')}")
        elif kind == "input":
            txt = (req.get("text") or "").strip()[:2000]
            if not txt:
                return jsonify(ok=False, error="空消息"), 400
            inbox.append(txt)
            state["messages"].append(["你", txt])
        else:
            return jsonify(ok=False, error="unknown event"), 400
        mu.notify_all()
    return jsonify(ok=True)


def main():
    host = srv_cfg.get("host", "127.0.0.1")
    port = int(srv_cfg.get("port", 8766))
    threading.Thread(target=worker, daemon=True).start()
    print(f"PFC-World x OpenSkydive Kit running at http://{host}:{port}", flush=True)
    app.run(host=host, port=port, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
