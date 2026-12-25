# BankChat AI — Assistant de support bancaire par fine-tuning QLoRA et déploiement vLLM
---

## Démarrage local sous Windows x64 (CPU)

Double-cliquez sur **Run BankChat.cmd** puis ouvrez [BankChat](http://127.0.0.1:8080/) si le navigateur ne s'ouvre pas automatiquement. Gardez la fenêtre du serveur ouverte. Pour arrêter le serveur, double-cliquez sur **Stop BankChat.cmd**.

Le lancement utilise l’adaptateur entraîné dans `outputs/qlora_adapter` et le prompt de `configs/dataset_config.yaml`. Sur une nouvelle machine, installez uv et copiez le dossier de l’adaptateur avant le premier lancement. Le script télécharge llama.cpp et Qwen2.5-3B-Instruct Q4_K_M (~2,1 Go), puis conserve les fichiers dans `.bankchat`. Les réponses sur CPU peuvent prendre plusieurs dizaines de secondes.

Pour tester avec Postman, envoyez une requête POST à `http://127.0.0.1:8080/v1/chat/completions` avec le corps JSON suivant.

```json
{"model":"BankChat","messages":[{"role":"user","content":"How do I freeze my debit card?"}]}
```

## 1. Contexte

BankChat AI est un assistant conversationnel de support client pour la banque de détail. Il répond à des demandes courantes (activer/bloquer une carte, consulter un solde, effectuer un virement, contester un paiement) et refuse poliment toute demande hors périmètre (sujets non bancaires).

Le projet repose sur un LLM **open weights** (Qwen2.5-3B-Instruct par défaut, Llama-3.2-3B-Instruct en alternative), adapté par **QLoRA** avec Hugging Face (`transformers`, `peft`, `trl`, `bitsandbytes`), fusionné, puis déployé comme API compatible OpenAI avec **vLLM** sur une instance **Vast.ai**, testée à distance avec **Postman** via un tunnel SSH.

---

## 2. Objectifs

### Objectifs du projet
- Adapter un LLM pré-entraîné à un domaine précis sans le ré-entraîner entièrement.
- Comparer rigoureusement le modèle de base (*baseline*) au modèle fine-tuné.
- Déployer le modèle derrière une API et la rendre testable à distance.
- Livrer un projet reproductible, structuré comme un projet ML en production.

### Objectifs pédagogiques
- Charger, filtrer et analyser un dataset conversationnel.
- Comprendre le tokenizer, le chat template, le system prompt, la quantification NF4 et LoRA.
- Configurer et entraîner un adaptateur QLoRA avec `SFTTrainer`.
- Suivre les courbes de `training loss` et `validation loss`.
- Comparer le modèle de base et le modèle fine-tuné (Token F1, longueur, relecture manuelle).
- Sauvegarder, réutiliser et fusionner un adaptateur LoRA.
- Déployer le modèle fusionné avec vLLM et tester son API avec Postman.
- Exposer une interface web avec Gradio.

---

## 3. Dataset

- **Source** : [Bitext Retail Banking LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset)
- **Taille** : ~25 000 paires question/réponse en anglais.
- **Colonnes principales** : `instruction`, `response`, `category`, `intent`.

**Découpage** (seed fixe `42`) :
| Split | Proportion | Usage |
|-------|-----------|-------|
| Train | ~85 % | Apprentissage (mise à jour des poids) |
| Validation | ~10 % | Suivi de l'entraînement, choix des hyperparamètres |
| Test | ~5 % | Évaluation finale uniquement |

**Règles de rigueur** :
- Les hyperparamètres ne sont **jamais** ajustés en regardant le score du test.
- `max_samples` dans la config permet de travailler sur un sous-ensemble pour les essais rapides.

---

## 4. Modèle de base

| Modèle | Accès | Licence | Commentaire |
|--------|-------|---------|-------------|
| `Qwen/Qwen2.5-3B-Instruct` | Libre | Apache 2.0 | **Modèle par défaut** |
| `meta-llama/Llama-3.2-3B-Instruct` | Restreint | — | Acceptation de licence + token HF requis |

Le modèle est renseigné via `base_model_name` dans `configs/qlora_config.yaml`.

---

## 5. Contraintes techniques

- **GPU** : ≥ 24 Go de VRAM (ex. NVIDIA RTX 4090).
- **Disque** : > 40 Go disponibles (modèle, adaptateurs, checkpoints, dataset, modèle fusionné).
- **Python** : 3.12.
- **Dépendances** : `torch`, `transformers`, `datasets`, `peft`, `trl`, `bitsandbytes`, `accelerate`, `pyyaml`, `vllm`, `gradio`.
- **Configurations** : tous les paramètres dans deux fichiers YAML (`dataset_config.yaml`, `qlora_config.yaml`) — aucun paramètre en dur dans le code.
- **Cohérence** : même system prompt et même tokenizer à toutes les étapes (entraînement, évaluation, inférence, déploiement).

---

## 6. Installation

### 6.1 Prérequis
- Un GPU CUDA-compatible (≥ 24 Go VRAM).
- [uv](https://github.com/astral-sh/uv) installé.

### 6.2 Mise en place

```bash
# Cloner le dépôt
git clone <url-du-repo>
cd bankchat-ai

# Créer l'environnement et installer les dépendances
uv venv
source .venv/bin/activate  # Linux / macOS
# .venv\Scripts\activate   # Windows PowerShell

uv sync
```

### 6.3 Vérifications

```bash
# Vérifier le GPU et la VRAM
nvidia-smi

# Vérifier l'espace disque
df -h

# Vérifier PyTorch + CUDA
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

### 6.4 Authentification Hugging Face (uniquement pour Llama)

```bash
export HF_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxx"
# ou
huggingface-cli login
```

---

## 7. Structure du projet

```
projet/
├── configs/
│   ├── qlora_config.yaml          # Modèle, 4-bit, LoRA, hyperparamètres SFT
│   └── dataset_config.yaml        # Source HF, splits, formatage prompt
├── data/
│   ├── raw/                       # Données brutes (ignoré par git)
│   ├── processed/                 # train.jsonl, val.jsonl (format messages)
│   └── eval/                      # test.jsonl figé pour l'évaluation
├── notebooks/
│   └── qlora_vast.ipynb
├── src/
│   ├── utils.py                   # Chargement des configurations YAML
│   ├── data/
│   │   └── prepare_dataset.py     # Download HF, filtrage, formatage, splits
│   ├── model/
│   │   ├── loader.py              # Chargement 4-bit (BitsAndBytes) + tokenizer
│   │   └── lora_setup.py          # LoraConfig + prep k-bit (PEFT)
│   ├── training/
│   │   └── train.py               # Entraînement QLoRA avec SFTTrainer
│   ├── evaluation/
│   │   └── evaluate.py            # Évaluation Base vs Fine-tuné
│   └── inference/
│       ├── predict.py             # Inférence avec adaptateur LoRA
│       └── merge_and_export.py    # Fusion LoRA → modèle de base
├── outputs/
│   ├── checkpoints/               # Checkpoints intermédiaires
│   ├── adapters/                  # Adaptateur QLoRA final + tokenizer
│   ├── logs/                      # Logs d'entraînement
│   └── merged_model/              # Modèle fusionné prêt pour vLLM
├── pyproject.toml
├── uv.lock
└── README.md
```

---

## 8. Ordre d'exécution

### Étape 1 — Préparation de l'environnement
1. Créer l'environnement `uv` et installer les dépendances.
2. Vérifier GPU, VRAM et espace disque.
3. Renseigner `base_model_name` dans `configs/qlora_config.yaml`.

### Étape 2 — Préparation des données

```bash
python -m src.data.prepare_dataset
```

- Charge le dataset depuis Hugging Face.
- Supprime valeurs manquantes, doublons, réponses vides ou trop courtes (`min_output_length`).
- Convertit chaque exemple au format `system / user / assistant`.
- Split avec `seed=42` → `train.jsonl`, `val.jsonl`, `test.jsonl`.
- Sauvegarde dans `data/processed/` et `data/eval/`.

### Étape 3 — Tokenizer et chat template

```bash
python -m src.model.loader
```

- Charge le tokenizer, gère le `pad_token`.
- Applique `apply_chat_template` sur un exemple et affiche les ids de tokens.
- **Le même system prompt est utilisé partout** (entraînement, évaluation, inférence, déploiement).

### Étape 4 — Baseline (modèle de référence)

```bash
python -m src.evaluation.evaluate --mode baseline
```

- Charge le modèle de base en 4 bits.
- Génère les réponses sur le jeu de test **sans fine-tuning**.
- Sauvegarde les réponses et calcule les métriques.

### Étape 5 — Entraînement QLoRA

```bash
python -m src.training.train
```

- Quantification 4 bits (NF4) via `BitsAndBytesConfig`.
- `LoraConfig` : `r`, `alpha`, `dropout`, modules ciblés (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`).
- Affichage des paramètres entraînables.
- `SFTTrainer` avec suivi `training loss` / `validation loss`.
- Sauvegarde de l'adaptateur final dans `outputs/adapters/`.

Essai rapide sur un sous-ensemble :

```bash
python -m src.training.train --max_samples 200
```

### Étape 6 — Évaluation comparative

```bash
python -m src.evaluation.evaluate --mode finetuned
python -m src.evaluation.evaluate --mode compare
```

Métriques calculées :
- Taux de réponses non vides.
- **Token F1** (recouvrement lexical avec la réponse de référence).
- Longueur moyenne des réponses.
- Relecture manuelle de ~10 réponses par modèle.

### Étape 7 — Inférence locale

```bash
# Utilisation en ligne de commande
python -m src.inference.predict "Comment bloquer ma carte ?"
```

La fonction `predict(prompt)` :
- Charge le modèle de base + l'adaptateur (`PeftModel`).
- Applique le system prompt d'entraînement.
- Gère les entrées invalides (vide, trop longues).
- Refuse poliment les questions hors sujet.

### Étape 8 — Fusion et export du modèle

```bash
python -m src.inference.merge_and_export
```

- Recharge le modèle de base en **BF16** (sans quantification).
- Applique l'adaptateur et appelle `merge_and_unload()`.
- Sauvegarde modèle + tokenizer dans `outputs/merged_model/`.
- Vérifie le chat template exporté.

### Étape 9 — Déploiement avec vLLM

Sur l'instance Vast.ai (dans un environnement séparé pour vLLM) :

```bash
pip install vllm

python -m vllm.entrypoints.openai.api_server \
    --model outputs/merged_model \
    --served-model-name bankchat \
    --port 8001 \
    --max-model-len 2048 \
    --gpu-memory-utilization 0.90
```

Vérifications locales sur l'instance :

```bash
curl http://localhost:8001/v1/models
curl -X POST http://localhost:8001/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
      "model": "bankchat",
      "messages": [
        {"role": "system", "content": "Tu es un assistant bancaire..."},
        {"role": "user", "content": "Comment bloquer ma carte ?"}
      ],
      "max_tokens": 200,
      "temperature": 0.0
    }'
```

### Étape 10 — Accès distant avec Postman (tunnel SSH)

Sur la machine **locale** :

```bash
ssh -L 8001:localhost:8001 <user>@<ip-vastai> -p <port-ssh>
```

L'API est maintenant accessible sur `http://localhost:8001` sans exposition publique.

Dans **Postman** :
1. `GET /v1/models` → vérifier que `bankchat` est bien servi.
2. `POST /v1/chat/completions` avec un corps JSON (`model`, `messages`, `max_tokens`, `temperature`).
3. Tester **au moins un message par catégorie bancaire** + **une demande hors sujet** (refus poli attendu).
4. Exporter la collection Postman + captures d'écran.
5. **Fermer le tunnel** et **arrêter/détruire l'instance** après les tests.

### Étape 11 — Interface utilisateur Gradio

```bash
python -m src.app.gradio_app
```

- `gr.ChatInterface` connecté à l'API vLLM via son endpoint OpenAI-compatible.
- Gestion de l'historique conversationnel.
- Application du system prompt + gestion des erreurs réseau/API.
- Tests : demandes bancaires, entrées invalides, hors sujet.

---

## 9. Résultats attendus

Un tableau comparatif **baseline vs fine-tuné** est produit :

| Métrique | Baseline (4-bit) | Fine-tuné (LoRA) |
|----------|------------------|------------------|
| Taux de réponses non vides | — | — |
| Token F1 moyen | — | — |
| Longueur moyenne des réponses | — | — |

Une analyse critique accompagne ces chiffres : le Token F1 mesure un recouvrement lexical, **pas** la correction factuelle. La relecture manuelle reste indispensable.

---

## 10. Suivi du projet (Jira)

Le projet est suivi dans Jira avec des **Epics** et des **tickets** par étape :
- Epic 1 — Environnement et configuration
- Epic 2 — Données (préparation, exploration)
- Epic 3 — Baseline et évaluation
- Epic 4 — Entraînement QLoRA
- Epic 5 — Fusion et déploiement vLLM
- Epic 6 — Tests distants (tunnel + Postman)
- Epic 7 — Interface Gradio et documentation

---

## 11. Reproductibilité

- `pyproject.toml` et `uv.lock` versionnés.
- Configurations centralisées dans `configs/*.yaml`.
- Seeds fixées (`42`) à toutes les étapes (split, entraînement).
- Génération **déterministe** (`temperature=0.0`, `do_sample=False`).
- Code commenté et organisé en modules réutilisables.

---

## 12. Glossaire

| Terme | Définition |
|-------|-----------|
| **LLM** | Grand modèle de langage pré-entraîné. |
| **Fine-tuning** | Adaptation d'un modèle pré-entraîné à une tâche/domaine. |
| **QLoRA** | Fine-tuning avec quantification 4 bits + adaptateurs LoRA. |
| **NF4** | Format de quantification 4 bits (NormalFloat4). |
| **LoRA** | Méthode n'entraînant que de petites matrices ajoutées au modèle. |
| **Rang (r) / alpha** | Taille des matrices LoRA / facteur d'échelle. |
| **Adaptateur** | Fichier léger contenant les poids LoRA. |
| **Tokenizer** | Découpe le texte en tokens puis en ids numériques. |
| **Chat template** | Format texte attendu par le modèle pour une liste de messages. |
| **System prompt** | Consigne initiale fixant le rôle et les limites de l'assistant. |
| **Token F1** | Recouvrement de mots entre réponse générée et référence. |
| **Merge** | Intégration des poids LoRA dans le modèle de base. |
| **vLLM** | Serveur d'inférence exposant une API compatible OpenAI. |
| **Tunnel SSH** | Redirection d'un port distant vers la machine locale. |

---
