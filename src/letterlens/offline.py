"""Offline mode: nothing leaves this machine (or its private Docker network).

`OFFLINE_MODE=true` switches every component to a local one:

* LLM: Ollama (`llm/client.py::resolve_provider`), also for the eval judge;
* embeddings: bge-m3 locally (`ingestion/embedders.py::make_embedder`);
* reranker: local cross-encoder (always local);
* Hugging Face: no downloads, no telemetry (`HF_HUB_OFFLINE`, set *before* the
  libraries are imported, see `letterlens/__init__.py`); models must be cached;
* tracing: Langfuse/OTLP only if the endpoint is local (`observability/tracing.py`);
* Streamlit: usage statistics off (`.streamlit/config.toml`).

`tests/integration/test_offline.py` runs real requests with a socket guard that
fails on any connection to a non-local address.
"""

from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlparse

_ENV = {
    "HF_HUB_OFFLINE": "1",  # never contact the Hub; use the local cache
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_DATASETS_OFFLINE": "1",
}


def is_local_host(host: str | None) -> bool:
    """Loopback, private networks, and single-label names (Docker service names such
    as `postgres` or `langfuse-web`) plus `host.docker.internal` (the Mac itself)."""
    if not host:
        return False
    host = host.strip("[]").lower()
    if host in ("localhost", "host.docker.internal") or ("." not in host and ":" not in host):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host.endswith(".localhost")
    return ip.is_loopback or ip.is_private or ip.is_link_local


def is_local_url(url: str | None) -> bool:
    return bool(url) and is_local_host(urlparse(str(url)).hostname)


def apply_offline_environment(offline: bool) -> None:
    if offline:
        for k, v in _ENV.items():
            os.environ.setdefault(k, v)


def is_cloud_ollama_model(model: str) -> bool:
    """Ollama "cloud" models (e.g. `glm-5.2:cloud`, `gpt-oss:120b-cloud`) run on ollama.com:
    the local Ollama server only forwards the prompt. Not allowed offline."""
    tag = model.rsplit(":", 1)[-1].lower() if ":" in model else ""
    return tag == "cloud" or tag.endswith("-cloud")


def offline_problems(settings: object) -> list[str]:
    """Configuration that contradicts offline mode (shown at startup)."""
    problems = []
    if not is_local_url(getattr(settings, "ollama_host", None)):
        problems.append(f"OLLAMA_HOST {getattr(settings, 'ollama_host', None)} is not local")
    model = getattr(settings, "ollama_model", "")
    if not model:
        problems.append("OLLAMA_MODEL is not set")
    elif is_cloud_ollama_model(model):
        problems.append(f"OLLAMA_MODEL {model} is an Ollama cloud model (runs on ollama.com)")
    return problems
