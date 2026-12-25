from bankchat_ai.config import CONFIGS_PATH
from bankchat_ai.inference import vllm_backend
from bankchat_ai.inference.predict import validate_prompt
from bankchat_ai.utils import load_yaml_config


def respond(message, history):
    dataset = load_yaml_config(CONFIGS_PATH / "dataset_config.yaml")
    prompt = validate_prompt(message, dataset["max_seq_length"] * 4)
    turns = []
    for item in history:
        role = "assistant" if len(turns) % 2 else "user"
        content = item.get("content")
        if item.get("role") == role and isinstance(content, str) and content.strip():
            turns.append({"role": role, "content": content})
    turns = turns[:len(turns) // 2 * 2][-8:]
    system = {"role": "system", "content": dataset["system_prompt"]}
    user = {"role": "user", "content": prompt}
    while True:
        try:
            return vllm_backend.chat([system, *turns, user], max_tokens=256)
        except vllm_backend.ContextLimitError:
            if not turns:
                raise ValueError("Message trop long pour le modèle. Raccourcissez la demande.") from None
            turns = turns[2:]


def main():
    import gradio as gr

    def reply(message, history):
        try:
            return respond(message, history)
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        except RuntimeError as exc:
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
    ).launch(server_name="127.0.0.1", share=False)


if __name__ == "__main__":
    main()
