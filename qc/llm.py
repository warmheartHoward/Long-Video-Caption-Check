"""LLM / VLM 客户端封装。

特性：
- 通过 LiteLLM 统一对接 Claude / GPT / Gemini。
- 磁盘缓存（joblib.Memory）：key = sha256(model + prompt + extra_inputs)。
  相同请求第二次调用直接命中，不联网。
- 异步接口 + 全局并发限速（asyncio.Semaphore）。
- 全程留痕：每次 LLM 调用的 prompt / 原始回复 / 解析结果以 jsonl 形式写入 logs/。
- 对测试友好：当 ``LITELLM_OFFLINE=1`` 或调用 ``LLMClient.set_offline_response``
  时不会真正发起网络请求，而是返回预置/缓存内容。

设计取舍：
- 不依赖 LangChain / DSPy；LiteLLM 已能满足多 provider 的统一调用。
- VLMClient 复用 LLMClient 的缓存与日志逻辑，仅在 build_messages 时附带图像。
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

try:
    from joblib import Memory
except ImportError:  # pragma: no cover - 安装失败时给出清晰提示
    Memory = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 配置与全局状态
# ---------------------------------------------------------------------------

DEFAULT_CACHE_DIR = ".qc_cache/llm"
DEFAULT_LOG_DIR = "logs/llm"


def _hash_key(payload: dict[str, Any]) -> str:
    """对请求 payload 取 sha256，作为缓存 key。"""
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


@dataclass
class LLMResponse:
    """统一的 LLM 返回值。"""

    text: str
    model: str
    cached: bool = False
    raw: Any = None
    usage: dict[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0


# ---------------------------------------------------------------------------
# 客户端
# ---------------------------------------------------------------------------


class LLMClient:
    """文本 LLM 客户端。"""

    def __init__(
        self,
        model: str = "claude-opus-4-7",
        cache_dir: str = DEFAULT_CACHE_DIR,
        log_dir: str = DEFAULT_LOG_DIR,
        max_concurrency: int = 4,
        offline: Optional[bool] = None,
        default_temperature: float = 0.0,
        default_max_tokens: int = 1024,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.log_dir = Path(log_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        if offline is None:
            offline = os.environ.get("LITELLM_OFFLINE", "") == "1"
        self.offline = offline

        self._sem = asyncio.Semaphore(max_concurrency)
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self._offline_responses: dict[str, str] = {}

        # 自部署/中转入口与显式 key。
        # 留 None 时回退到环境变量（ANTHROPIC_API_KEY / OPENAI_API_KEY / GEMINI_API_KEY 等）。
        self.api_base = api_base
        self.api_key = api_key

        if Memory is not None:
            self._memory = Memory(location=str(self.cache_dir), verbose=0)
        else:  # pragma: no cover
            self._memory = None

    # -- 离线/测试支持 ------------------------------------------------------

    def set_offline_response(self, key_payload: dict[str, Any], text: str) -> None:
        """预置一个离线响应，匹配 key 的请求会直接返回这段文本。"""
        self._offline_responses[_hash_key(key_payload)] = text

    # -- 内部辅助 ----------------------------------------------------------

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def _log(self, payload: dict[str, Any], response: LLMResponse) -> None:
        log_file = self.log_dir / f"{time.strftime('%Y%m%d')}.jsonl"
        record = {
            "ts": time.time(),
            "model": response.model,
            "cached": response.cached,
            "elapsed_sec": response.elapsed_sec,
            "payload": payload,
            "response_text": response.text,
            "usage": response.usage,
        }
        with log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _load_cache(self, key: str) -> Optional[LLMResponse]:
        p = self._cache_path(key)
        if not p.exists():
            return None
        with suppress(Exception):
            data = json.loads(p.read_text(encoding="utf-8"))
            return LLMResponse(
                text=data["text"],
                model=data["model"],
                cached=True,
                raw=data.get("raw"),
                usage=data.get("usage", {}),
                elapsed_sec=0.0,
            )
        return None

    def _save_cache(self, key: str, resp: LLMResponse) -> None:
        p = self._cache_path(key)
        data = {
            "text": resp.text,
            "model": resp.model,
            "raw": resp.raw,
            "usage": resp.usage,
        }
        p.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")

    # -- 真实调用 ----------------------------------------------------------

    async def _call_litellm(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        """调用 LiteLLM 的实际网络请求。仅在 cache miss 且非 offline 时进入。"""
        import litellm  # 延迟导入，避免离线环境也强制安装

        call_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.default_temperature),
            "max_tokens": kwargs.get("max_tokens", self.default_max_tokens),
        }
        if self.api_base:
            call_kwargs["api_base"] = self.api_base
        if self.api_key:
            call_kwargs["api_key"] = self.api_key

        t0 = time.time()
        completion = await litellm.acompletion(**call_kwargs)
        elapsed = time.time() - t0
        text = completion["choices"][0]["message"]["content"]
        usage = completion.get("usage", {}) if isinstance(completion, dict) else {}
        return LLMResponse(
            text=text,
            model=self.model,
            cached=False,
            raw=None,  # 不缓存完整对象，避免序列化问题
            usage=dict(usage) if usage else {},
            elapsed_sec=elapsed,
        )

    # -- 对外 API ----------------------------------------------------------

    async def acomplete(
        self,
        prompt: str,
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        extra: Optional[dict[str, Any]] = None,
    ) -> LLMResponse:
        """异步发起一次 completion。

        缓存 key 包含：model + system + prompt + temperature + max_tokens + extra。
        """
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.default_temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.default_max_tokens,
            "extra": extra or {},
        }
        key = _hash_key(payload)

        # 1) 磁盘缓存
        cached = self._load_cache(key)
        if cached is not None:
            self._log(payload, cached)
            return cached

        # 2) 离线测试预置响应
        if self.offline:
            text = self._offline_responses.get(key, "")
            resp = LLMResponse(text=text, model=self.model, cached=False, elapsed_sec=0.0)
            self._save_cache(key, resp)
            self._log(payload, resp)
            return resp

        # 3) 真实调用，受并发限速
        async with self._sem:
            resp = await self._call_litellm(
                messages,
                temperature=payload["temperature"],
                max_tokens=payload["max_tokens"],
            )
        self._save_cache(key, resp)
        self._log(payload, resp)
        return resp

    def complete(self, *args: Any, **kwargs: Any) -> LLMResponse:
        """同步包装：仅供脚本/测试便利使用。"""
        return asyncio.run(self.acomplete(*args, **kwargs))


class VLMClient(LLMClient):
    """视觉 LLM 客户端。

    输入除了 prompt 文本，还接受图片路径列表；
    会按 LiteLLM/OpenAI 兼容协议把图片以 base64 data url 拼到 user message。
    """

    def __init__(self, model: str = "gemini/gemini-1.5-pro", **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)

    @staticmethod
    def _image_to_data_url(path: str | Path) -> str:
        p = Path(path)
        suffix = p.suffix.lower().lstrip(".")
        if suffix in {"jpg", "jpeg"}:
            mime = "image/jpeg"
        elif suffix == "png":
            mime = "image/png"
        elif suffix == "webp":
            mime = "image/webp"
        else:
            mime = "application/octet-stream"
        b = p.read_bytes()
        return f"data:{mime};base64,{base64.b64encode(b).decode('ascii')}"

    async def averify(
        self,
        prompt: str,
        image_paths: list[str | Path],
        system: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """带图像的异步调用。"""
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for ip in image_paths:
            content.append({"type": "image_url", "image_url": {"url": self._image_to_data_url(ip)}})
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})

        # 缓存 key 用图片路径 + mtime 而非内容哈希，避免大文件每次重新哈希过慢；
        # 同一文件名不同内容的情况由调用方保证不发生。
        image_keys = []
        for ip in image_paths:
            p = Path(ip)
            image_keys.append({"path": str(p), "mtime": p.stat().st_mtime if p.exists() else 0})

        payload = {
            "model": self.model,
            "prompt": prompt,
            "system": system,
            "images": image_keys,
            "temperature": temperature if temperature is not None else self.default_temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.default_max_tokens,
        }
        key = _hash_key(payload)

        cached = self._load_cache(key)
        if cached is not None:
            self._log(payload, cached)
            return cached

        if self.offline:
            text = self._offline_responses.get(key, "")
            resp = LLMResponse(text=text, model=self.model, cached=False)
            self._save_cache(key, resp)
            self._log(payload, resp)
            return resp

        async with self._sem:
            resp = await self._call_litellm(
                messages,
                temperature=payload["temperature"],
                max_tokens=payload["max_tokens"],
            )
        self._save_cache(key, resp)
        self._log(payload, resp)
        return resp
