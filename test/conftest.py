import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.chdir(ROOT)

try:
    import aiofiles
except Exception:
    import types

    aiofiles = types.ModuleType("aiofiles")

    async def _missing(*args, **kwargs):
        raise RuntimeError("aiofiles is not installed; install it to use file-upload endpoints")

    aiofiles.open = _missing
    sys.modules["aiofiles"] = aiofiles

try:
    import ollama
except Exception:
    import types

    ollama = types.ModuleType("ollama")

    class _AsyncClient:
        def __init__(self, *args, **kwargs):
            pass

    ollama.AsyncClient = _AsyncClient
    sys.modules["ollama"] = ollama


class DummyLLM:
    def __init__(self, *, chat: Optional[List[str]] = None, chat_json: Optional[List[Dict[str, Any]]] = None):
        self._chat = list(chat or [])
        self._chat_json = list(chat_json or [])
        self.chat_calls: List[Dict[str, Any]] = []
        self.chat_json_calls: List[Dict[str, Any]] = []

    async def chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        self.chat_calls.append({"system": system_prompt, "user": user_prompt, "temperature": temperature})
        if not self._chat:
            raise AssertionError("DummyLLM.chat(): no more queued responses")
        return self._chat.pop(0)

    async def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        max_retries: int = 2,
    ) -> Dict[str, Any]:
        self.chat_json_calls.append(
            {"system": system_prompt, "user": user_prompt, "temperature": temperature, "max_retries": max_retries}
        )
        if not self._chat_json:
            raise AssertionError("DummyLLM.chat_json(): no more queued JSON responses")
        return self._chat_json.pop(0)


@pytest.fixture()
def dummy_llm_factory():
    return DummyLLM
