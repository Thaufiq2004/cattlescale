"""
Shared utility functions: config loading, path helpers.
"""
import yaml
import os


def load_config(config_path: str = "config.yaml") -> dict:
    """Load the project YAML config."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def ensure_dir(path: str) -> None:
    """Create a directory if it doesn't already exist."""
    os.makedirs(path, exist_ok=True)


def list_images(folder: str, extensions=(".jpg", ".jpeg", ".png")) -> list:
    """Return sorted list of image filenames in a folder."""
    return sorted(
        f for f in os.listdir(folder)
        if f.lower().endswith(extensions)
    )
