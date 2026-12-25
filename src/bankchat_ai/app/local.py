import argparse
import json
from threading import Event, Lock, Thread
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from bankchat_ai.app.gradio_app import main
from bankchat_ai.config import CONFIGS_PATH
from bankchat_ai.inference.predict import generate_response, load_model
from bankchat_ai.inference.vllm_backend import ContextLimitError
from bankchat_ai.utils import load_yaml_config


def load_adapter(archive):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check the NVIDIA driver and PyTorch installation.")
    config = load_yaml_config(CONFIGS_PATH / "qlora_config.yaml")
    torch.cuda.set_per_process_memory_fraction(0.80)
    with ZipFile(archive) as source, TemporaryDirectory() as temp:
        directory = Path(temp)
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            entry = source.getinfo("outputs/qlora_adapter/" + name)
            if entry.file_size > 256 * 1024 ** 2:
                raise ValueError("Unexpected adapter size.")
            (directory / name).write_bytes(source.read(entry))
        metadata = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
        if metadata["base_model_name_or_path"] != config["model_name"] or metadata["peft_type"] != "LORA":
            raise ValueError("Adapter incompatible with configured base model.")
        return load_model(adapter_path=directory)


def stream_tokens(model, tokenizer, messages, limit, lock):
    from transformers import StoppingCriteriaList, TextIteratorStreamer

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    stopped = Event()
    errors = []

    def generate():
        try:
            with lock:
                if stopped.is_set():
                    return
                generate_response(
                    model, tokenizer, messages, limit, streamer=streamer,
                    stopping_criteria=StoppingCriteriaList([lambda *a, **kw: stopped.is_set()]),
                )
        except Exception as exc:
            errors.append(exc)
            streamer.end()

    worker = Thread(target=generate, daemon=True)
    worker.start()
    try:
        for piece in streamer:
            if piece:
                yield piece
        worker.join()
        if errors:
            raise RuntimeError("Generation failed") from errors[0]
    finally:
        stopped.set()


def serve_api(chat):
    import uvicorn
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse

    app = FastAPI()

    @app.post("/v1/chat/completions")
    def completions(payload: dict):
        messages = payload.get("messages")
        limit = payload.get("max_tokens", 256)
        if not isinstance(limit, int) or not 1 <= limit <= 256 or not messages:
            raise HTTPException(400, "Invalid generation request.")
        if not isinstance(messages, list) or any(
            not isinstance(m, dict) or m.get("role") not in ("system", "assistant", "user")
            or not isinstance(m.get("content"), str) for m in messages
        ):
            raise HTTPException(400, "Invalid messages.")
        try:
            pieces = chat(messages, limit)
        except ContextLimitError as exc:
            raise HTTPException(400, str(exc)) from exc
        if payload.get("stream"):
            def events():
                for piece in pieces:
                    data = {"choices": [{"index": 0, "delta": {"content": piece}}]}
                    yield "data: " + json.dumps(data) + "\n\n"
                yield 'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                yield "data: [DONE]\n\n"

            return StreamingResponse(events(), media_type="text/event-stream")
        return {"choices": [{"message": {"role": "assistant", "content": "".join(pieces)}}]}

    uvicorn.run(app, host="127.0.0.1", port=8017)


def serve():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, default=Path.home() / "Downloads" / "outputs.zip")
    parser.add_argument("--api", action="store_true")
    args = parser.parse_args()
    model, tokenizer = load_adapter(args.zip)
    lock = Lock()
    limit = load_yaml_config(CONFIGS_PATH / "qlora_config.yaml")["serving"]["max_model_len"]

    def chat(messages, max_tokens):
        tokens = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=False
        )
        if len(tokens) + max_tokens > limit:
            raise ContextLimitError("Context full")
        return stream_tokens(model, tokenizer, messages, max_tokens, lock)

    if args.api:
        serve_api(chat)
    else:
        main(chat)


if __name__ == "__main__":
    serve()
