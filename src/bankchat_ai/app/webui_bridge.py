import asyncio
import json
import os
import time
import uuid

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from bankchat_ai.app.gradio_app import respond, stream_reply

app = FastAPI()
model = "bankchat"


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [
        {"id": model, "object": "model", "created": 0, "owned_by": "BankChat"}
    ]}


def text_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
    return ""


@app.post("/v1/chat/completions")
async def completions(payload: dict):
    if payload.get("model") != model:
        raise HTTPException(404, "Unknown model")
    messages = payload.get("messages", [])
    preferences = "\n".join(text_content(m.get("content")) for m in messages if m.get("role") == "system")
    turns = [
        {"role": m["role"], "content": text_content(m.get("content"))}
        for m in messages if m.get("role") in ("user", "assistant")
    ]
    if not turns or turns[-1]["role"] != "user" or not turns[-1]["content"].strip():
        raise HTTPException(400, "A text question is required.")
    metadata = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": model}

    if not payload.get("stream"):
        try:
            answer = await asyncio.to_thread(respond, turns[-1]["content"], turns[:-1], preferences=preferences)
            message = {"role": "assistant", "content": answer}
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(400 if isinstance(exc, ValueError) else 502, str(exc)) from exc
        return {**metadata, "object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}]}

    def event(delta, finish=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        data = {**metadata, "object": "chat.completion.chunk", "choices": [choice]}
        return "data: " + json.dumps(data) + "\n\n"

    def events():
        yield event({"role": "assistant"})
        try:
            for piece in stream_reply(turns[-1]["content"], turns[:-1], preferences=preferences):
                yield event({"content": piece})
        except (RuntimeError, ValueError) as exc:
            yield event({"content": f"BankChat: {exc}"})
        yield event({}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    os.environ["VLLM_BASE_URL"] = "http://127.0.0.1:8017/v1"
    uvicorn.run(app, host="127.0.0.1", port=8018)
