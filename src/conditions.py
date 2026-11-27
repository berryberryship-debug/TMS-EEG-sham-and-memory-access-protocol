from pathlib import Path

import yaml


def load_conditions(path: str | Path = "config/conditions.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def get_condition_names(config: dict) -> list[str]:
    return list(config["conditions"].keys())
