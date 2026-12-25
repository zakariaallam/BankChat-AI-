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

Le projet propose une adaptation de Qwen2.5-3B-Instruct par QLoRA, une fusion BF16 et un déploiement vLLM sur Vast.ai avec accès par tunnel SSH.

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
- L'option `--max-samples` limite les exemples pour les essais rapides.

---

## 4. Installation et matériel

**Démonstration pédagogique uniquement.** Le modèle peut inventer des informations. Aucune connexion à des comptes réels. Utiliser des scénarios fictifs et ne jamais saisir de secrets ou de données personnelles.

Depuis un terminal Bash avec Git et uv, dans un environnement Linux pour le GPU.

~~~bash
git clone --branch develop https://github.com/zakariaallam/BankChat-AI-.git
cd BankChat-AI-
uv sync --locked
source .venv/bin/activate
python -m bankchat_ai.check_environment
~~~

Le projet principal demande Python 3.13 ou supérieur. Le contrôle affiche CUDA, VRAM libre, espace disque et vérifie BF16. Un échec CUDA sur une machine CPU laisse possibles la préparation, la comparaison de fichiers existants et les tests simulés. Réserver assez de stockage pour les poids, les checkpoints et une seconde copie BF16 après fusion.

Les commandes suivantes partent de la racine du dépôt. Conserver l'installation éditable de uv pour accéder à `configs/`. Le modèle de référence est `model_name` dans `configs/qlora_config.yaml`. Le prompt système, les seuils de nettoyage et les proportions proviennent de `configs/dataset_config.yaml`.

## 5. Préparation et analyse

~~~bash
python -m bankchat_ai.data.prepare_dataset
~~~

Le script lit `data/raw/bitext.csv` ou télécharge Bitext si ce fichier manque. Il écarte les champs manquants ou vides, les réponses de moins de trois mots et les questions répétées sans distinction de casse. La séparation est stratifiée par intention. Chaque ligne JSONL contient `messages` avec les rôles system, user et assistant. Les anciens fichiers avec `message` restent lisibles.

- `data/processed/{train,val,test}.jsonl` contient les trois jeux.
- `data/processed/analysis.json` détaille les exclusions, catégories, intentions et quantiles des longueurs après application du chat template.
- Comparer le 95e et le 99e percentile du train à `effective_max_length`. Examiner `over_limit` avant de fixer `max_seq_length`. Si le prompt seul atteint le budget, le code ajoute sa longueur au budget configuré. Prévoir aussi la place de la réponse dans le contexte vLLM.
- `notebooks/EDA.ipynb` et `notebooks/preparation.ipynb` illustrent l'exploration et les IDs du tokenizer. Utiliser le script comme source des fichiers définitifs, car le notebook peut réécrire les splits.

## 6. Baseline et entraînement

~~~bash
python -m bankchat_ai.models.baseline
python -m bankchat_ai.training.train --max-samples 200
python -m bankchat_ai.training.train --max-samples 200 --learning-rate 0.0001
python -m bankchat_ai.training.train
~~~

La baseline utilise Qwen2.5-3B-Instruct quantifié en NF4 sans adaptateur. Elle écrit `outputs/baseline_responses.jsonl`. Les essais rapides utilisent une époque et les sous-dossiers `smoke/` et `lr-0.0001/smoke/` dans `outputs/qlora_adapter/`. Comparer la validation à budget égal et reporter le taux choisi dans le YAML avant l'entraînement complet.

SFTTrainer calcule la perte sur la réponse. Conserver `training_config.json`, `trainer_state.json` et `loss.png` avec l'adaptateur et le tokenizer. Les relances de même configuration réutilisent les mêmes chemins. Archiver les essais à conserver.

## 7. Évaluation, inférence et fusion

~~~bash
python -m bankchat_ai.evaluation.evaluate --mode finetuned
python -m bankchat_ai.evaluation.evaluate --mode compare
python -m bankchat_ai.inference.predict "Comment bloquer ma carte ?"
python -m bankchat_ai.inference.predict "Donne-moi une recette de pizza."
python -m bankchat_ai.inference.merge_and_export
python -m bankchat_ai.evaluation.evaluate --mode merged
python -m bankchat_ai.evaluation.evaluate --mode verify-merge
~~~

Le mode local de `predict(prompt)` charge l'adaptateur par défaut. Utiliser `--no-adapter` pour la base. La fusion recharge les poids BF16 sans quantification et écrit le modèle et le tokenizer dans `outputs/merged_model/`.

Par défaut, les trois générations prennent les 100 premières lignes du test. Fixer le même `--limit` pour chaque génération si nécessaire. La comparaison refuse les questions ou références désalignées. Les rapports sont générés dans `outputs/`.

| Fichiers | Usage |
|---|---|
| `comparison.md` et `comparison.csv` | Base contre adaptateur |
| `merge_check.md` et `merge_check.csv` | Adaptateur quantifié contre fusion BF16 |

Le tableau mesure la proportion de réponses non vides, le F1 lexical moyen sur des mots séparés par des espaces et la longueur moyenne en mots. La fusion BF16 peut changer les réponses. Relire les lignes marquées `yes`, vérifier la pertinence, les hallucinations, le refus hors périmètre et les demandes d'informations sensibles. Annoter une copie du CSV avant toute relance. Documenter les améliorations et régressions observées. Aucun résultat mesuré n'est fourni ici.

## 8. Serveur vLLM sur Vast.ai

Si la fusion a eu lieu ailleurs, copier le répertoire complet vers le dépôt distant. Adapter les paramètres SSH à l'instance.

~~~bash
ssh -p PORT USER@HOST 'mkdir -p ~/BankChat-AI-/outputs'
scp -P PORT -r outputs/merged_model USER@HOST:~/BankChat-AI-/outputs/
~~~

Sur le GPU, utiliser un environnement séparé pour éviter les conflits entre les versions de PyTorch de vLLM et de l'entraînement.

~~~bash
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python -r requirements-vllm.txt
PATH="$PWD/.venv-vllm/bin:$PATH" PYTHONPATH=src .venv-vllm/bin/python -m bankchat_ai.inference.vllm_backend
~~~

Le bloc `serving` configure `bankchat`, le port 8001, 2048 tokens et une fraction mémoire de 0.90. Le serveur écoute sur 127.0.0.1. Les options `--port`, `--max-model-len` et `--gpu-memory-utilization` remplacent les valeurs du YAML pour une session.

## 9. Tunnel et Postman

Sur la machine locale, garder le tunnel ouvert pendant les essais.

~~~bash
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8001:127.0.0.1:8001 USER@HOST -p PORT
~~~

Importer [la collection Postman](postman/BankChat.postman_collection.json). Adapter `baseUrl`, `model` et `systemPrompt` si la configuration change. Le client fournit le prompt système à chaque requête. Pour un serveur protégé, renseigner `VLLM_API_KEY` dans l'environnement local de Postman et du client, sans l'exporter dans la collection.

1. Vérifier `GET /v1/models` puis `POST /v1/chat/completions` sur les cinq scénarios bancaires.
2. Vérifier manuellement le refus hors sujet. La requête avec `max_tokens` négatif doit retourner HTTP 400. Les assertions automatiques contrôlent le statut et la structure JSON.
3. Conserver les captures des réponses et des assertions avec les secrets masqués. Exporter la collection après adaptation.

## 10. Gradio et tests sans GPU

Dans un autre terminal local, depuis le dépôt.

~~~bash
uv venv --python 3.12 .venv-ui
uv pip install --python .venv-ui/bin/python -r requirements-ui.txt
PYTHONPATH=src .venv-ui/bin/python -m unittest discover -s tests
PYTHONPATH=src .venv-ui/bin/python -m bankchat_ai.inference.predict --backend vllm "Où consulter mon solde ?"
PYTHONPATH=src .venv-ui/bin/python -m bankchat_ai.app.gradio_app
~~~

Les tests simulent les requêtes et le chargement des modèles. Les deux dernières commandes nécessitent le serveur. Sous Windows, définir `$env:PYTHONPATH = "src"` dans PowerShell et utiliser `.venv-ui\Scripts\python.exe`. Pour un autre tunnel, définir `VLLM_BASE_URL` avec le suffixe `/v1`.

Ouvrir l'adresse locale affichée par Gradio. Essayer une relance sur la même carte, une entrée vide, une demande trop longue et une coupure du tunnel. Le client transmet jusqu'à quatre échanges précédents et retire les plus anciens si le contexte déborde. Après les tests, sauvegarder les livrables, fermer le tunnel et arrêter l'instance Vast.ai pour interrompre la consommation GPU.

### Variante Windows avec adaptateur local et deux interfaces

Depuis la racine du dépôt dans PowerShell, utiliser un GPU NVIDIA compatible CUDA. Placer dans `$HOME\Downloads\outputs.zip` les fichiers `outputs/qlora_adapter/adapter_config.json` et `outputs/qlora_adapter/adapter_model.safetensors`. Le premier démarrage télécharge Qwen. Les deux interfaces partagent une seule copie du modèle NF4 et affichent progressivement les réponses.

~~~powershell
uv venv --python 3.12 .venv-local
uv pip install --python .venv-local\Scripts\python.exe --torch-backend auto -r requirements-local.txt
uv venv --python 3.12 .venv-webui
uv pip install --python .venv-webui\Scripts\python.exe --torch-backend cpu open-webui
~~~

Lancer chaque ligne dans un terminal distinct à la racine du dépôt. Attendre le démarrage du serveur sur le port 8017 avant de tester les interfaces.

~~~powershell
.\serve-local.cmd --api
$env:PYTHONPATH="src"; $env:VLLM_BASE_URL="http://127.0.0.1:8017/v1"; .\.venv-local\Scripts\python.exe -m bankchat_ai.app.gradio_app
$env:PYTHONPATH="src"; .\.venv-local\Scripts\python.exe -m bankchat_ai.app.webui_bridge
.\serve-webui.cmd
~~~

Ouvrir [Gradio](http://127.0.0.1:7860) ou [Open WebUI](http://127.0.0.1:8080) et sélectionner `bankchat`. Le relais utilise le port 8018. Une seule génération à la fois, avec une limite de 96 nouveaux tokens. Open WebUI fonctionne en mode local sans authentification. Ne pas exposer les ports au réseau. Pour Gradio seul, lancer uniquement `.\serve-local.cmd` après installation de l'environnement local.

## 11. Reproductibilité et suivi

Le verrou `uv.lock` concerne l'environnement principal. Les environnements vLLM et Gradio ont des contraintes séparées. Archiver les versions effectivement installées avec les résultats, le commit, les deux YAML et les caractéristiques GPU. Ne pas publier de poids ni de données sensibles dans Git.

[Backlog CSV pour Jira](docs/jira.csv) à importer en associant les identifiants, parents et types de tickets aux champs du projet. Ajouter les liens des tickets réels, les captures Postman, les mesures et les difficultés rencontrées après exécution.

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
