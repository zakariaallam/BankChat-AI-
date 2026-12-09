from pathlib import Path
from typing import Any
import yaml


def save_fig(path: Path, name: str) -> None:
    import matplotlib.pyplot as plt

    plt.show()
    plt.savefig(path / f"{name}.png")


def load_yaml_config(config_path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file and return its contents as a dictionary."""
    path = Path(config_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: '{path.resolve()}'. "
            "Check that the path is correct and the file exists."
        )

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict):
        raise ValueError(
            f"Invalid YAML configuration in '{path}': expected a mapping at the root."
        )

    return data


def convert_to_message(row, system_promt):
    return {
        "message": [
            {"role": "system", "content": system_promt},
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["response"]},
        ]
    }


def row_to_messages(row, system_prompt: str) -> list[dict[str, str]]:
    """Normalize a Bitext row for the EDA notebook."""
    normalized = {
        "instruction": str(row["instruction"]).strip(),
        "response": str(row["response"]).strip(),
    }
    return convert_to_message(normalized, system_prompt)["message"]
