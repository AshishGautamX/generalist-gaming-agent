"""OpenAI-compatible Flash-Next HTTP backend and health-monitoring manager.

Exact modular extraction of Cell 10 from gga-sglang-cache-builder.ipynb (v21).
"""
from __future__ import annotations

import base64
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from typing import Any

from PIL import Image

from src import config
from .sglang_server import SGLangServer, flash_healthy

COACH_THINK = config.COACH_THINK
CONVO_TRIM_AT = config.CONVO_TRIM_AT
CONVO_KEEP_PAIRS = config.CONVO_KEEP_PAIRS
CONVO_THINK_IN_CONTENT = False

COACH_STATS: dict[str, Any] = {
    "calls": 0,
    "fallbacks": 0,
    "think_chars": 0,
    "seconds": 0.0,
    "prompt_tokens": 0,
    "cached_tokens": 0,
    "trims": 0,
    "errors": 0,
    "think_in_content": 0,
}


class CoachConvo:
    """One game's coach conversation: user turns and coach replies with reasoning, appended
    and never rewritten between trims so SGLang reuses the cached prefix."""

    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] = []
        self.turns = 0
        self.trims = 0
        self.tokens = 0

    def add(self, user: dict[str, Any], out: str, thought: str, size: int) -> None:
        a: dict[str, Any] = {"role": "assistant", "content": out}
        if thought and CONVO_THINK_IN_CONTENT:
            a["content"] = "<think>\n" + thought + "\n</think>\n\n" + out
        elif thought:
            a["reasoning_content"] = thought
        self.messages += [user, a]
        self.turns += 1
        self.tokens = size


class FlashNextBackend:
    """Qwen3.8-Flash-Next (125B MoE, 6B active) behind SGLang's OpenAI-compatible API."""

    name = "flashnext"
    timing = dict(
        ACT_SECONDS=0.25,
        PLAN_SECONDS=2.5,
        PLAN_EVERY_S=15.0,
        PLAN_MIN_GAP_S=6.0,
        ACT_MAX_TOKENS=56,
        PLAN_MAX_TOKENS=1000,
    )

    def __init__(self, url: str | None = None, model: str | None = None) -> None:
        self.url = (url or config.FLASH_URL).rstrip("/")
        self.model = model or config.SERVED_MODEL_NAME

    @staticmethod
    def _data_url(im: Image.Image) -> str:
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=90)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def generate(
        self,
        system: str,
        images: list[Image.Image],
        text: str,
        prefill: str,
        max_new: int,
        mode: str,
        budget: Any = None,
        convo: CoachConvo | None = None,
    ) -> str:
        if mode == "plan" and convo is not None:
            return self._converse(convo, system, images, text, prefill, max_new)
        content: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": self._data_url(im)}} for im in images
        ]
        content.append({"type": "text", "text": text})
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "max_tokens": int(max_new),
            "chat_template_kwargs": {"enable_thinking": False},
            "skip_special_tokens": True,
        }
        if mode == "line":
            body["stop"] = ["\n"]
        if mode == "plan" and config.COACH_THINK > 0:
            return self._think_plan(body, prefill, max_new)
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=15 if mode == "line" else 60) as r:
            msg = json.loads(r.read())["choices"][0]["message"]
        out = (msg.get("content") or msg.get("reasoning_content") or "").strip()
        out = re.sub(r"(?s)<think>.*?</think>", "", out).strip()
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(":").upper()):
            out = prefill + " " + out
        return out

    def _post(self, body: dict[str, Any], timeout: int) -> dict[str, Any]:
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())["choices"][0]

    def _think_plan(self, body: dict[str, Any], prefill: str, max_new: int) -> str:
        t0 = time.time()
        tb = dict(
            body,
            temperature=config.COACH_TEMP,
            top_p=0.95,
            top_k=20,
            max_tokens=config.COACH_THINK + int(max_new),
            chat_template_kwargs={"enable_thinking": True},
        )
        ch = self._post(tb, 150)
        msg = ch.get("message") or {}
        out = re.sub(r"(?s)<think>.*?</think>", "", (msg.get("content") or "")).strip()
        thought = (msg.get("reasoning_content") or "").strip()
        COACH_STATS["calls"] += 1
        COACH_STATS["think_chars"] += len(thought)
        if not out or ch.get("finish_reason") == "length" or "SCREEN" not in out.upper():
            COACH_STATS["fallbacks"] += 1
            fb = json.loads(json.dumps(body))
            last = fb["messages"][1]["content"][-1]
            last["text"] = (
                last["text"]
                + "\n\nYOUR ANALYSIS SO FAR (unfinished):\n"
                + thought[-3000:]
                + "\n\nNow reply in exactly the required format."
            )
            out = ((self._post(fb, 60).get("message") or {}).get("content") or "").strip()
        COACH_STATS["seconds"] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(":").upper()):
            out = prefill + " " + out
        return out

    def _post_full(self, body: dict[str, Any], timeout: int) -> tuple[dict[str, Any], dict[str, Any]]:
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return d["choices"][0], d.get("usage") or {}

    def _converse(
        self,
        convo: CoachConvo,
        system: str,
        images: list[Image.Image],
        text: str,
        prefill: str,
        max_new: int,
    ) -> str:
        t0 = time.time()
        user = {
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"url": self._data_url(im)}} for im in images]
            + [{"type": "text", "text": text}],
        }
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + convo.messages + [user],
            "temperature": config.COACH_TEMP,
            "top_p": 0.95,
            "top_k": 20,
            "max_tokens": config.COACH_THINK + int(max_new),
            "skip_special_tokens": True,
            "chat_template_kwargs": {"enable_thinking": True, "preserve_thinking": True},
        }
        global CONVO_THINK_IN_CONTENT
        try:
            ch, usage = self._post_full(body, 150)
        except urllib.error.HTTPError as e:
            COACH_STATS["errors"] += 1
            if e.code in (400, 422) and not CONVO_THINK_IN_CONTENT and any(
                "reasoning_content" in m for m in convo.messages
            ):
                CONVO_THINK_IN_CONTENT = True
                COACH_STATS["think_in_content"] = 1
                for m in convo.messages:
                    r = m.pop("reasoning_content", None)
                    if r:
                        m["content"] = "<think>\n" + r + "\n</think>\n\n" + m["content"]
                body["messages"] = [{"role": "system", "content": system}] + convo.messages + [user]
                ch, usage = self._post_full(body, 150)
            else:
                convo.tokens = 10**9
                raise
        except Exception:
            COACH_STATS["errors"] += 1
            convo.tokens = 10**9
            raise
        msg = ch.get("message") or {}
        out = re.sub(r"(?s)<think>.*?</think>", "", (msg.get("content") or "")).strip()
        thought = (msg.get("reasoning_content") or "").strip()
        COACH_STATS["calls"] += 1
        COACH_STATS["think_chars"] += len(thought)
        COACH_STATS["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        COACH_STATS["cached_tokens"] += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        size = int(usage.get("prompt_tokens") or 0) + int(usage.get("completion_tokens") or 0)
        if not out or ch.get("finish_reason") == "length" or "SCREEN" not in out.upper():
            COACH_STATS["fallbacks"] += 1
            fb = json.loads(json.dumps(body))
            fb.update(
                temperature=0.0,
                top_p=1.0,
                top_k=1,
                max_tokens=int(max_new),
                chat_template_kwargs={"enable_thinking": False, "preserve_thinking": True},
            )
            last = fb["messages"][-1]["content"][-1]
            last["text"] = (
                last["text"]
                + "\n\nYOUR ANALYSIS SO FAR (unfinished):\n"
                + thought[-3000:]
                + "\n\nNow reply in exactly the required format."
            )
            ch2, usage2 = self._post_full(fb, 60)
            out = ((ch2.get("message") or {}).get("content") or "").strip()
            size = max(size, int(usage2.get("prompt_tokens") or 0) + int(usage2.get("completion_tokens") or 0))
        COACH_STATS["seconds"] += time.time() - t0
        if prefill and not out.lstrip().upper().startswith(prefill.rstrip(":").upper()):
            out = prefill + " " + out
        convo.add(user, out, thought, size)
        return out

    def warmup(self) -> None:
        """Pre-compile SGLang ViT/prefill kernels for 16:10, 16:9, 4:3, and 1:1 Actor frames."""
        for w, h in ((1024, 640), (1024, 576), (1024, 768), (768, 768)):
            img = Image.new("RGB", (w, h), (40, 44, 52))
            self.generate("Reply with one word.", [img], "Say ok.", "", 4, "line")


class BackendManager:
    """Waits for the SGLang server via non-blocking probe; relaunches up to twice on crash."""

    def __init__(
        self,
        url: str | None = None,
        model: str | None = None,
        server: SGLangServer | None = None,
        notebook_start_time: float | None = None,
    ) -> None:
        self.url = (url or config.FLASH_URL).rstrip("/")
        self.model = model or config.SERVED_MODEL_NAME
        self.server = server
        self.start_time = float(notebook_start_time or config.NOTEBOOK_START_TIME)
        self.flash = FlashNextBackend(self.url, self.model)
        self.backend: FlashNextBackend | None = None
        self.state = "starting"
        self.errors = 0
        self.relaunches = 0
        self._last_poll = -1e9
        self._probe_lock = threading.Lock()
        self._probe_thread: threading.Thread | None = None
        self.timing = FlashNextBackend.timing

    def _relaunch(self, why: str) -> None:
        print(f"SGLang problem: {why}")
        if self.server is not None:
            self.server.show_log_tail()
        if self.relaunches >= 2 or self.server is None or self.server.args is None:
            return
        self.relaunches += 1
        self.server.kill()
        time.sleep(5)
        self.server.launch()
        self.backend, self.state = None, "starting"

    def _probe(self) -> bool:
        if flash_healthy(self.url, 1.5):
            try:
                self.flash.warmup()
                self.backend, self.state, self.errors = self.flash, "ready", 0
                print(f"Flash-Next ready at notebook {time.time() - self.start_time:.0f}s")
                return True
            except Exception as e:
                print("Flash-Next warm-up failed:", repr(e)[:200])
        if self.server is not None and self.server.proc is not None and self.server.proc.poll() is not None:
            self._relaunch(f"server exited with code {self.server.proc.returncode}")
        return False

    def ready(self) -> bool:
        if self.state == "ready":
            return True
        with self._probe_lock:
            if self.state == "ready":
                return True
            if self._probe_thread is not None and self._probe_thread.is_alive():
                return False
            now = time.time()
            if now - self._last_poll >= 3.0:
                self._last_poll = now
                self._probe_thread = threading.Thread(target=self._probe, name="flash-probe", daemon=True)
                self._probe_thread.start()
        return self.state == "ready"

    def wait_until(self, deadline_s: float, poll: float = 2.0) -> bool:
        while time.time() - self.start_time < deadline_s:
            if self.ready():
                return True
            if (
                self.server is not None
                and self.server.proc is not None
                and self.server.proc.poll() is not None
                and self.relaunches >= 2
            ):
                raise RuntimeError(f"SGLang keeps exiting; see {self.server.log}")
            time.sleep(poll)
        return self.ready()

    def generate(self, *args: Any, **kwargs: Any) -> str:
        try:
            out = self.flash.generate(*args, **kwargs)
            self.errors = 0
            return out
        except Exception:
            self.errors += 1
            if self.errors >= 3 and not flash_healthy(self.url, 2.0):
                self.state, self.backend = "starting", None
                if self.server is not None and self.server.proc is not None and self.server.proc.poll() is not None:
                    self._relaunch(f"server exited with code {self.server.proc.returncode}")
            raise
