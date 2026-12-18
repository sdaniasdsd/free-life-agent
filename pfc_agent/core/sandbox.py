"""Cross-platform isolated action sandbox (pure Python subprocess, zero Node dependency).

Safely executes agent state-update code on a JSON `world` dict inside an isolated
Python subprocess (`python -I`) with strict 3s timeout, restricted builtins, and
96 KiB state size limit. Supports both Dry-Run preview and real commit.
"""
import json
import subprocess
import sys
from typing import Any, Dict

RUNNER_CODE = r'''
import json, math, datetime, re, sys

payload = json.loads(sys.stdin.read())
world = payload.get("world")
if not isinstance(world, dict):
    world = {}
code = payload.get("code") or ""
reading = payload.get("reading")

safe_builtins = {
    "len": len, "range": range, "enumerate": enumerate, "zip": zip,
    "min": min, "max": max, "sum": sum, "abs": abs, "round": round,
    "int": int, "float": float, "str": str, "bool": bool,
    "list": list, "dict": dict, "set": set, "tuple": tuple,
    "sorted": sorted, "reversed": reversed, "any": any, "all": all,
    "isinstance": isinstance, "type": type, "repr": repr,
}
ns = {
    "__builtins__": safe_builtins,
    "world": world,
    "reading": reading,
    "json": json,
    "math": math,
    "re": re,
    "now_iso": lambda: datetime.datetime.now().isoformat(timespec="seconds"),
    "result": None,
}
try:
    exec(compile(code, "<sandbox>", "exec"), ns, ns)
    out_w = ns.get("world")
    if not isinstance(out_w, dict):
        raise ValueError("world must remain a dict")
    raw = json.dumps({"ok": True, "world": out_w, "result": ns.get("result")}, ensure_ascii=False, default=str)
    if len(raw.encode("utf8")) > 98304:
        raise ValueError("world exceeds 96 KiB limit")
    sys.stdout.write(raw)
except Exception as exc:
    sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:220]}"}, ensure_ascii=False))
'''


def dump(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class ActionSandbox:
    """Stateless per-call isolated Python sandbox (works on Windows/macOS/Linux)."""

    def run(self, world_obj: Dict[str, Any], code: str, reading: Any = None, simulate: bool = False) -> dict:
        if not (code or "").strip():
            return dict(
                ok=True, failed=False, error="", changed=False, changes=[],
                delta=0, world=world_obj, result="未执行代码",
            )
        payload = json.dumps(dict(world=world_obj, code=code, reading=reading), ensure_ascii=False)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", RUNNER_CODE],
                input=payload,
                capture_output=True,
                text=True,
                encoding="utf8",
                timeout=3.5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            return dict(
                ok=False, failed=True, error="TimeoutExpired", changed=False,
                changes=[], delta=0, world=world_obj, result="Error: TimeoutExpired",
            )

        out_str = (proc.stdout or "").strip()
        if not out_str:
            err = (proc.stderr or "empty sandbox output").strip()[:220]
            return dict(
                ok=False, failed=True, error=err, changed=False,
                changes=[], delta=0, world=world_obj, result="Error: " + err,
            )
        resp = json.loads(out_str)
        if not resp.get("ok"):
            err = resp.get("error", "SandboxError")[:220]
            return dict(
                ok=False, failed=True, error=err, changed=False,
                changes=[], delta=0, world=world_obj, result="Error: " + err,
            )

        new_w = resp["world"]
        keys = sorted(set(world_obj.keys()) | set(new_w.keys()))
        ch = [k for k in keys if world_obj.get(k) != new_w.get(k)]
        delta = len(dump(new_w).encode("utf8")) - len(dump(world_obj).encode("utf8"))
        eff_changed = bool(ch) and not simulate
        eff_delta = 0 if simulate else delta
        final_w = world_obj if simulate else new_w
        return dict(
            ok=True,
            failed=False,
            error="",
            changed=eff_changed,
            changes=ch[:32],
            delta=eff_delta,
            world=final_w,
            result=str(resp.get("result"))[:300],
        )
