import os

from bankchat_ai.app.policy import blocked, direct_reply, guarded, system_message
from bankchat_ai.config import CONFIGS_PATH
from bankchat_ai.inference import vllm_backend
from bankchat_ai.inference.predict import validate_prompt
from bankchat_ai.utils import load_yaml_config


def respond(message, history, chat=None, *, preferences=""):
    def single(messages, max_tokens):
        yield (chat or vllm_backend.chat)(messages, max_tokens=max_tokens)

    return "".join(stream_reply(message, history, single, preferences=preferences))


def stream_reply(message, history, chat=None, *, preferences=""):
    dataset = load_yaml_config(CONFIGS_PATH / "dataset_config.yaml")
    prompt = validate_prompt(message, dataset["max_seq_length"] * 4)
    turns = []
    for item in history:
        role = "assistant" if len(turns) % 2 else "user"
        content = item.get("content")
        if item.get("role") == role and isinstance(content, str) and content.strip():
            turns.append({"role": role, "content": content})
    turns = turns[:len(turns) // 2 * 2][-8:]
    turns = [
        item for i in range(0, len(turns), 2)
        if not any(blocked(m["content"]) for m in turns[i:i + 2])
        for item in turns[i:i + 2]
    ]
    reply = direct_reply(prompt, turns)
    if reply:
        yield reply
        return
    system = system_message(dataset["system_prompt"], preferences)
    user = {"role": "user", "content": prompt}
    while True:
        try:
            pieces = (chat or vllm_backend.stream_chat)([system, *turns, user], max_tokens=96)
            yield from guarded(pieces, prompt)
            return
        except vllm_backend.ContextLimitError:
            if not turns:
                raise ValueError("Message trop long pour le modèle. Raccourcissez la demande.") from None
            turns = turns[2:]


def main(chat=None):
    import gradio as gr

    def reply(message, history):
        try:
            answer = ""
            for piece in stream_reply(message, history, chat):
                answer += piece
                yield answer
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        except RuntimeError as exc:
            if chat or os.getenv("VLLM_BASE_URL") == "http://127.0.0.1:8017/v1":
                raise gr.Error(str(exc)) from exc
            raise gr.Error("API indisponible. Vérifiez le serveur vLLM et le tunnel SSH.") from exc

    gr.ChatInterface(
        fn=reply,
        type="messages",
        title="BankChat AI",
        description="Démonstration pédagogique. Réponses potentiellement inexactes. Ne saisissez aucune donnée personnelle ou bancaire.",
        examples=[
            "Comment activer ma nouvelle carte ?",
            "Comment bloquer ma carte perdue ?",
            "Où consulter mon solde ?",
            "Comment effectuer un virement ?",
            "Comment contester un paiement ?",
            "Donne-moi une recette de pizza.",
        ],
        cache_examples=False,
        concurrency_limit=1,
    ).launch(server_name="127.0.0.1", server_port=7860, share=False)


if __name__ == "__main__":
    main()
