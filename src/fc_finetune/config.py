"""Configuration management with dataclasses and YAML support."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class LoraConfig:
    """LoRA (Low-Rank Adaptation) configuration."""

    r: int = 32
    alpha: int = 32
    dropout: float = 0.05


@dataclass
class ModelConfig:
    """Model configuration."""

    base_model: str = "microsoft/phi-2"
    lora: LoraConfig = field(default_factory=LoraConfig)


@dataclass
class TrainConfig:
    """Training configuration."""

    epochs: int = 2
    batch_size: int = 32
    learning_rate: float = 2e-5
    max_seq_length: int = 1024
    gradient_accumulation_steps: int = 2
    lr_scheduler: str = "constant"
    save_strategy: str = "epoch"
    eval_steps: int = 25000
    logging_steps: int = 50


@dataclass
class DataConfig:
    """Data configuration."""

    train_complete: str = "data/model_data/fc_data_user_commands-train_complete.npy"
    train_incomplete: str | None = "data/model_data/fc_data_user_commands-train_incomplete.npy"
    test_complete: str = "data/model_data/fc_data_user_commands-test_complete.npy"
    test_incomplete: str | None = "data/model_data/fc_data_user_commands-test_incomplete.npy"
    incomplete_ratio: float = 0.5
    test_split: float = 0.1
    max_samples: int | None = None


@dataclass
class OutputConfig:
    """Output configuration."""

    dir: str = "outputs"
    adapter_name: str = "phi2-fc-adapter"

    @property
    def adapter_path(self) -> Path:
        """Get full adapter path."""
        return Path(self.dir) / self.adapter_name


@dataclass
class TrackingConfig:
    """Experiment tracking configuration."""

    enabled: bool = True
    experiment_name: str = "slm-function-calling"
    run_name: str | None = None


@dataclass
class Config:
    """Main configuration container."""

    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    data: DataConfig = field(default_factory=DataConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    @classmethod
    def from_yaml(cls, *paths: Path | str) -> "Config":
        """Load and merge multiple YAML config files.

        Later files override values from earlier files.

        :param paths: One or more paths to YAML config files
        :return: Merged Config instance
        """
        merged: dict[str, Any] = {}

        for path in paths:
            path = Path(path)
            if not path.exists():
                raise FileNotFoundError(f"Config file not found: {path}")

            with open(path) as f:
                data = yaml.safe_load(f) or {}
                merged = _deep_merge(merged, data)

        return cls._from_dict(merged)

    @classmethod
    def from_yaml_with_overrides(
        cls,
        paths: list[Path | str],
        overrides: dict[str, Any],
    ) -> "Config":
        """Load YAML configs then apply CLI overrides.

        :param paths: List of YAML config file paths
        :param overrides: Dict of dot-notation overrides (e.g., {"training.epochs": 5})
        :return: Config instance with overrides applied
        """
        config = cls.from_yaml(*paths)

        for key, value in overrides.items():
            _set_nested_attr(config, key, value)

        return config

    @classmethod
    def _from_dict(cls, data: dict[str, Any]) -> "Config":
        """Create Config from dictionary."""
        model_data = data.get("model", {})
        lora_data = model_data.pop("lora", {}) if isinstance(model_data, dict) else {}

        return cls(
            model=ModelConfig(
                **{k: v for k, v in model_data.items() if k != "lora"},
                lora=LoraConfig(**lora_data),
            )
            if model_data
            else ModelConfig(),
            training=TrainConfig(**data.get("training", {})),
            data=DataConfig(**data.get("data", {})),
            output=OutputConfig(**data.get("output", {})),
            tracking=TrackingConfig(**data.get("tracking", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert config to dictionary."""
        return {
            "model": {
                "base_model": self.model.base_model,
                "lora": {
                    "r": self.model.lora.r,
                    "alpha": self.model.lora.alpha,
                    "dropout": self.model.lora.dropout,
                },
            },
            "training": {
                "epochs": self.training.epochs,
                "batch_size": self.training.batch_size,
                "learning_rate": self.training.learning_rate,
                "max_seq_length": self.training.max_seq_length,
                "gradient_accumulation_steps": self.training.gradient_accumulation_steps,
                "lr_scheduler": self.training.lr_scheduler,
                "save_strategy": self.training.save_strategy,
                "eval_steps": self.training.eval_steps,
                "logging_steps": self.training.logging_steps,
            },
            "data": {
                "train_complete": self.data.train_complete,
                "train_incomplete": self.data.train_incomplete,
                "test_complete": self.data.test_complete,
                "test_incomplete": self.data.test_incomplete,
                "incomplete_ratio": self.data.incomplete_ratio,
                "test_split": self.data.test_split,
                "max_samples": self.data.max_samples,
            },
            "output": {
                "dir": self.output.dir,
                "adapter_name": self.output.adapter_name,
            },
            "tracking": {
                "enabled": self.tracking.enabled,
                "experiment_name": self.tracking.experiment_name,
                "run_name": self.tracking.run_name,
            },
        }


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep merge two dictionaries.

    :param base: Base dictionary
    :param override: Dictionary with values to override
    :return: Merged dictionary
    """
    result = base.copy()

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value

    return result


def _set_nested_attr(obj: object, key: str, value: Any) -> None:
    """Set a nested attribute using dot notation.

    :param obj: Object to modify
    :param key: Dot-notation key (e.g., "training.epochs")
    :param value: Value to set
    """
    parts = key.split(".")

    for part in parts[:-1]:
        obj = getattr(obj, part)

    setattr(obj, parts[-1], value)


def parse_override(override_str: str) -> tuple[str, Any]:
    """Parse a CLI override string.

    :param override_str: Override in format "key=value"
    :return: Tuple of (key, parsed_value)
    """
    if "=" not in override_str:
        raise ValueError(f"Invalid override format: {override_str}. Expected 'key=value'")

    key, value_str = override_str.split("=", 1)

    # Try to parse as different types
    value: Any
    if value_str.lower() == "true":
        value = True
    elif value_str.lower() == "false":
        value = False
    elif value_str.lower() == "null" or value_str.lower() == "none":
        value = None
    else:
        try:
            value = int(value_str)
        except ValueError:
            try:
                value = float(value_str)
            except ValueError:
                value = value_str

    return key, value
