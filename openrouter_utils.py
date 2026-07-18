import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, request


ENV_FILE = Path(".env")
API_LOG_FILE = Path("outputs") / "api_logs" / "openrouter_calls.jsonl"
OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_IMAGES_URL = "https://openrouter.ai/api/v1/images"
OPENROUTER_SPEECH_URL = "https://openrouter.ai/api/v1/audio/speech"


class OpenRouterAPIError(RuntimeError):
    def __init__(self, status_code: int | None, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_api_log(entry: dict[str, Any]) -> Path:
    API_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with API_LOG_FILE.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return API_LOG_FILE


def build_log_entry(
    *,
    endpoint: str,
    key_label: str,
    body: dict[str, Any],
    status: str,
    status_code: int | None,
    response_usage: dict[str, Any] | None = None,
    response_excerpt: dict[str, Any] | None = None,
    response_body: dict[str, Any] | None = None,
    error_message: str | None = None,
    output_bytes: int | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "timestamp_utc": utc_now_iso(),
        "endpoint": endpoint,
        "status": status,
        "status_code": status_code,
        "key_label": key_label,
        "model": body.get("model"),
        "request_body": body,
    }
    if response_usage is not None:
        entry["usage"] = response_usage
    if response_excerpt is not None:
        entry["response_excerpt"] = response_excerpt
    if response_body is not None:
        entry["response_body"] = response_body
    if error_message:
        entry["error"] = error_message
    if output_bytes is not None:
        entry["output_bytes"] = output_bytes
    return entry


def load_dotenv(env_path: Path = ENV_FILE) -> None:
    if not env_path.exists():
        return

    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def get_required_env(name: str) -> str:
    load_dotenv()
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Missing '{name}' in .env or environment.")
    return value


def get_openrouter_text_key() -> str:
    return get_required_env("openrouterkey2")


def get_openrouter_paid_key() -> str:
    return get_required_env("openRouter_PAID")


def post_json(
    url: str,
    body: dict[str, Any],
    api_key: str,
    *,
    key_label: str,
    timeout: int = 120,
) -> dict[str, Any]:
    req = request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout) as response:
            response_data = json.loads(response.read().decode("utf-8"))
        append_api_log(
            build_log_entry(
                endpoint=url,
                key_label=key_label,
                body=body,
                status="success",
                status_code=200,
                response_usage=response_data.get("usage"),
                response_excerpt={
                    "id": response_data.get("id"),
                    "created": response_data.get("created"),
                },
                response_body=response_data,
            )
        )
        return response_data
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        append_api_log(
            build_log_entry(
                endpoint=url,
                key_label=key_label,
                body=body,
                status="error",
                status_code=exc.code,
                error_message=detail,
            )
        )
        raise OpenRouterAPIError(exc.code, f"OpenRouter request failed with HTTP {exc.code}: {detail}") from exc
    except error.URLError as exc:
        append_api_log(
            build_log_entry(
                endpoint=url,
                key_label=key_label,
                body=body,
                status="error",
                status_code=None,
                error_message=str(exc.reason),
            )
        )
        raise OpenRouterAPIError(None, f"OpenRouter request failed: {exc.reason}") from exc


def post_binary(
    url: str,
    body: dict[str, Any],
    api_key: str,
    *,
    key_label: str,
    timeout: int = 120,
) -> bytes:
    req = request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with request.urlopen(req, timeout=timeout) as response:
            payload = response.read()
        append_api_log(
            build_log_entry(
                endpoint=url,
                key_label=key_label,
                body=body,
                status="success",
                status_code=200,
                output_bytes=len(payload),
            )
        )
        return payload
    except error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        append_api_log(
            build_log_entry(
                endpoint=url,
                key_label=key_label,
                body=body,
                status="error",
                status_code=exc.code,
                error_message=detail,
            )
        )
        raise OpenRouterAPIError(exc.code, f"OpenRouter request failed with HTTP {exc.code}: {detail}") from exc
    except error.URLError as exc:
        append_api_log(
            build_log_entry(
                endpoint=url,
                key_label=key_label,
                body=body,
                status="error",
                status_code=None,
                error_message=str(exc.reason),
            )
        )
        raise OpenRouterAPIError(None, f"OpenRouter request failed: {exc.reason}") from exc


def write_json_file(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
