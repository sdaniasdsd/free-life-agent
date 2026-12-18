"""CLI entry point."""
import argparse
import json
import sys

from .runtime import MODES, metrics, serve, start, train

HELP = """/help            查看命令
/world           本地世界状态
/history         最近 10 个回合
/stats           查看训练指标
/train 10        追加 1–100 步训练
/mode drive      drive | dry-run | hybrid-veto
/model           查看模型或切换已配置模型
/step            运行一个自主回合
/exit            退出"""


def command(s, line):
    name, _, arg = line.partition(" ")
    arg = arg.strip()
    if name == "/help":
        return HELP
    if name == "/world":
        return s.world
    if name == "/stats":
        return metrics(s)
    if name == "/history":
        return [{k: e.get(k) for k in ("id", "input", "say", "failed")} for e in s.history[-10:]]
    if name == "/train":
        return train(s, int(arg or "10")) or "至少需要 4 条样本（含候选）"
    if name == "/mode":
        if arg and arg not in MODES:
            raise ValueError("可用模式 " + ", ".join(MODES))
        if arg:
            s.state["mode"] = arg
        return s.state["mode"]
    if name == "/model":
        if arg and arg not in s.OUTER_MODELS:
            raise ValueError("请从 PFC_MODEL 已配置列表中选择")
        if arg:
            s.state["model"] = arg
        return dict(model=s.state["model"], available=s.OUTER_MODELS)
    if line.startswith("/") and line != "/step":
        raise ValueError("未知命令，输入 /help")
    if len(line) > 2000:
        raise ValueError("每次最多输入 2000 个字符")
    s.run_cycle("" if line == "/step" else line)
    e = s.history[-1]
    return dict(reply=e["say"], intent=e["intent"], failed=e["failed"], simulate=e["simulate"],
                outcome=e["outcome"], changes=e["changes"], id=e["id"])


def display(value, machine=False):
    if not machine and isinstance(value, dict) and "reply" in value:
        tag = "失败" if value["failed"] else "试演" if value["simulate"] else "完成"
        value = f'{value["reply"]}\n  #{value["id"]} · {tag} · {value["intent"]} · {value["outcome"]}'
    if machine:
        print(json.dumps(value, ensure_ascii=False))
        return
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=None if machine else 2)
    print("".join(c for c in value if c.isprintable() or c in "\n\t"))


def main():
    # Windows pipes (including Actions) can default to a legacy code page.
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(prog="pfc", description="Free Life Agent · 本地会话和在线训练")
    parser.add_argument("--demo", action="store_true", help="本地固定规划器，不联网")
    parser.add_argument("--session", default="default", help="独立会话名")
    parser.add_argument("--mode", choices=MODES, default="drive")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--web", action="store_true", help="启动本机控制台")
    group.add_argument("-p", "--prompt", help="单轮消息或命令，输出 JSON")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("端口范围 1–65535")
    try:
        s = start(args)
        if args.web:
            serve(s, args.port, args.demo)
            return
        s.warmup()
        if args.prompt is not None:
            answer = command(s, args.prompt)
            display(answer, True)
            return int(isinstance(answer, dict) and answer.get("failed", False))
        print(f'Free Life Agent · {args.session} · {s.state["model"]} · {args.mode} · /help')
        while True:
            line = input("› ").strip()
            if line in ("/exit", "/quit"):
                break
            if line:
                try:
                    display(command(s, line))
                except Exception as exc:
                    display(f"错误 · {exc}")
    except (EOFError, KeyboardInterrupt):
        return 0
    except Exception as exc:
        print(f"错误 · {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
