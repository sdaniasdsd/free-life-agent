"""Unified OpenAI-compatible LLM client with automatic model fallback."""
import json
import time
import urllib.request
from typing import List, Tuple

from .config import load_config


class LLMClient:
    def __init__(self, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        self.api_base = self.cfg["api_base"].rstrip("/")
        self.api_key = self.cfg.get("api_key", "")

    def chat(
        self,
        messages: list,
        models: List[str],
        temperature: float = 0.3,
        max_tokens: int = 2000,
        timeout: int = 90,
    ) -> Tuple[str, str, float]:
        """Call chat/completions across fallback model list. Returns (text, model_used, sec)."""
        if not self.api_key or self.api_key == "YOUR_API_KEY_HERE":
            raise RuntimeError("尚未配置有效 API Key，请先运行 1-一键配置环境.cmd 或编辑 config.json")

        url = f"{self.api_base}/chat/completions"
        last_err = ""
        for mdl in models:
            t0 = time.time()
            body = json.dumps(
                dict(
                    model=mdl,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    stream=False,
                )
            ).encode("utf8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    d = json.loads(resp.read().decode("utf8"))
                msg = d["choices"][0]["message"]
                txt = (msg.get("content") or "").strip()
                if not txt:
                    txt = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                return txt, mdl, round(time.time() - t0, 2)
            except Exception as exc:  # noqa: BLE001
                last_err = f"{mdl}: {str(exc)[:140]}"
        raise RuntimeError(f"所有候选模型调用失败 ({last_err})")
