"""Phase 1 验收：LLM 客户端缓存与离线模式。

不联网。验证：
- 离线模式下用 set_offline_response 注入响应能正确返回。
- 相同请求第二次命中缓存（cached=True）。
- 缓存 key 受 model / prompt / system / temperature 影响。
"""

from __future__ import annotations

import pytest

from qc.llm import LLMClient, _hash_key


@pytest.fixture()
def offline_client(tmp_path):
    return LLMClient(
        model="claude-opus-4-7",
        cache_dir=str(tmp_path / "cache"),
        log_dir=str(tmp_path / "logs"),
        offline=True,
    )


def _build_payload(client: LLMClient, prompt: str, system: str | None = None) -> dict:
    """复现 acomplete 内部的 payload 结构，用于注入 offline 响应。"""
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return {
        "model": client.model,
        "messages": messages,
        "temperature": client.default_temperature,
        "max_tokens": client.default_max_tokens,
        "extra": {},
    }


@pytest.mark.asyncio
async def test_offline_preset_response(offline_client):
    payload = _build_payload(offline_client, prompt="hello")
    offline_client.set_offline_response(payload, "world")
    resp = await offline_client.acomplete("hello")
    assert resp.text == "world"
    assert resp.model == "claude-opus-4-7"


@pytest.mark.asyncio
async def test_cache_hits_on_second_call(offline_client):
    payload = _build_payload(offline_client, prompt="ping")
    offline_client.set_offline_response(payload, "pong")
    first = await offline_client.acomplete("ping")
    assert first.cached is False
    assert first.text == "pong"

    second = await offline_client.acomplete("ping")
    assert second.cached is True
    assert second.text == "pong"


@pytest.mark.asyncio
async def test_cache_key_distinguishes_different_prompts(offline_client):
    payload_a = _build_payload(offline_client, prompt="A")
    payload_b = _build_payload(offline_client, prompt="B")
    offline_client.set_offline_response(payload_a, "respA")
    offline_client.set_offline_response(payload_b, "respB")

    ra = await offline_client.acomplete("A")
    rb = await offline_client.acomplete("B")
    assert ra.text == "respA"
    assert rb.text == "respB"


def test_hash_key_deterministic():
    p = {"model": "x", "messages": [{"role": "user", "content": "y"}]}
    assert _hash_key(p) == _hash_key(dict(p))
