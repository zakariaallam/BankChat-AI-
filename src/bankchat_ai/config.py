from pathlib import Path

ROOT = Path(__file__).parents[2]

DATA_PATH = ROOT / "data"
ARTIFACT_PATH = ROOT / "artifacts"
DATASET_ID = "bitext/Bitext-retail-banking-llm-chatbot-training-dataset"
CONFIGS_PATH = ROOT / "configs"



if __name__ == "__main__":
    print(ARTIFACT_PATH, ARTIFACT_PATH.exists())