import argparse
import json
import os
from http.client import HTTPException
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from bankchat_ai.config import CONFIGS_PATH, ROOT
from bankchat_ai.utils import load_yaml_config


class ContextLimitError(RuntimeError):
    pass


def settings():
    return load_yaml_config(CONFIGS_PATH / "qlora_config.yaml")["serving"]


def chat(messages: list[dict[str, str]], max_tokens: int) -> str:
    return "".join(stream_chat(messages, max_tokens, stream=False)).strip()


def stream_chat(messages, max_tokens, stream=True):
    server = settings()
    base_url = os.getenv("VLLM_BASE_URL", f"http://127.0.0.1:{server['port']}/v1")
    payload = {
        "model": server["model"],
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": stream,
    }
    request = Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    if key := os.getenv("VLLM_API_KEY"):
        request.add_header("Authorization", f"Bearer {key}")
    try:
        with urlopen(request, timeout=240) as response:
            if stream:
                received = False
                for line in response:
                    if not line.startswith(b"data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        if not received:
                            raise RuntimeError("Model returned no text.")
                        return
                    choices = json.loads(payload)["choices"]
                    if choices:
                        piece = choices[0]["delta"].get("content")
                        if piece:
                            received = True
                            yield piece
                raise RuntimeError("Model stream interrupted.")
            content = json.load(response)["choices"][0]["message"]["content"]
    except HTTPError as exc:
        if exc.code == 400 and b"context" in exc.read(8192).lower():
            raise ContextLimitError("Request exceeds model context.") from exc
        raise RuntimeError(f"vLLM returned HTTP {exc.code}: {exc.reason}") from exc
    except (OSError, HTTPException) as exc:
        raise RuntimeError(f"vLLM connection failed: {exc}") from exc
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("Invalid vLLM chat response.") from exc
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("vLLM returned no text.")
    yield content.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the merged BankChat model with vLLM.")
    server = settings()
    parser.add_argument("--port", type=int, default=server["port"])
    parser.add_argument("--max-model-len", type=int, default=server["max_model_len"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=server["gpu_memory_utilization"])
    args = parser.parse_args()
    config = load_yaml_config(CONFIGS_PATH / "qlora_config.yaml")
    model_dir = ROOT / config["paths"]["merged_dir"]
    if not (model_dir / "config.json").is_file():
        parser.error(f"Merged model missing at {model_dir}. Run merge_and_export first.")
    try:
        os.execlp(
            "vllm", "vllm", "serve", str(model_dir),
            "--served-model-name", server["model"],
            "--host", "127.0.0.1",
            "--port", str(args.port),
            "--max-model-len", str(args.max_model_len),
            "--gpu-memory-utilization", str(args.gpu_memory_utilization),
        )
    except FileNotFoundError:
        parser.error("vllm executable missing. Activate the vLLM environment.")


if __name__ == "__main__":
    main()
