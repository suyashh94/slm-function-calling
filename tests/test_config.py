"""Tests for configuration loading."""

import tempfile
from pathlib import Path

import pytest
import yaml

from fc_finetune.config import (
    Config,
    DataConfig,
    LoraConfig,
    ModelConfig,
    OutputConfig,
    TrackingConfig,
    TrainConfig,
    parse_override,
)


class TestLoraConfig:
    """Tests for LoraConfig dataclass."""

    def test_default_values(self) -> None:
        """Test default LoRA configuration values."""
        config = LoraConfig()
        assert config.r == 32
        assert config.alpha == 32
        assert config.dropout == 0.05

    def test_custom_values(self) -> None:
        """Test custom LoRA configuration values."""
        config = LoraConfig(r=16, alpha=64, dropout=0.1)
        assert config.r == 16
        assert config.alpha == 64
        assert config.dropout == 0.1


class TestModelConfig:
    """Tests for ModelConfig dataclass."""

    def test_default_values(self) -> None:
        """Test default model configuration."""
        config = ModelConfig()
        assert config.base_model == "microsoft/phi-2"
        assert config.lora.r == 32

    def test_gpt2_model(self) -> None:
        """Test GPT-2 model configuration."""
        config = ModelConfig(base_model="gpt2")
        assert config.base_model == "gpt2"


class TestConfig:
    """Tests for main Config class."""

    def test_default_config(self) -> None:
        """Test default configuration."""
        config = Config()
        assert config.model.base_model == "microsoft/phi-2"
        assert config.training.epochs == 2
        assert config.tracking.enabled is True

    def test_from_yaml(self, tmp_path: Path) -> None:
        """Test loading config from YAML file."""
        yaml_content = """
model:
  base_model: "gpt2"
training:
  epochs: 5
  batch_size: 16
"""
        yaml_file = tmp_path / "test_config.yaml"
        yaml_file.write_text(yaml_content)

        config = Config.from_yaml(yaml_file)

        assert config.model.base_model == "gpt2"
        assert config.training.epochs == 5
        assert config.training.batch_size == 16
        # Defaults should still work
        assert config.training.learning_rate == 2e-5

    def test_from_yaml_layered(self, tmp_path: Path) -> None:
        """Test loading and merging multiple YAML files."""
        # Base config
        base_yaml = """
model:
  base_model: "microsoft/phi-2"
training:
  epochs: 2
  batch_size: 32
"""
        base_file = tmp_path / "base.yaml"
        base_file.write_text(base_yaml)

        # Override config
        override_yaml = """
model:
  base_model: "gpt2"
training:
  epochs: 10
"""
        override_file = tmp_path / "override.yaml"
        override_file.write_text(override_yaml)

        config = Config.from_yaml(base_file, override_file)

        # Override values
        assert config.model.base_model == "gpt2"
        assert config.training.epochs == 10
        # Base value (not overridden)
        assert config.training.batch_size == 32

    def test_from_yaml_with_overrides(self, tmp_path: Path) -> None:
        """Test loading YAML with CLI overrides."""
        yaml_content = """
model:
  base_model: "microsoft/phi-2"
training:
  epochs: 2
"""
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text(yaml_content)

        overrides = {"training.epochs": 100, "training.batch_size": 64}

        config = Config.from_yaml_with_overrides([yaml_file], overrides)

        assert config.training.epochs == 100
        assert config.training.batch_size == 64
        assert config.model.base_model == "microsoft/phi-2"

    def test_to_dict(self) -> None:
        """Test converting config to dictionary."""
        config = Config()
        config_dict = config.to_dict()

        assert "model" in config_dict
        assert "training" in config_dict
        assert "data" in config_dict
        assert config_dict["model"]["base_model"] == "microsoft/phi-2"
        assert config_dict["model"]["lora"]["r"] == 32

    def test_from_yaml_missing_file(self, tmp_path: Path) -> None:
        """Test error when YAML file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            Config.from_yaml(tmp_path / "nonexistent.yaml")


class TestParseOverride:
    """Tests for CLI override parsing."""

    def test_parse_integer(self) -> None:
        """Test parsing integer override."""
        key, value = parse_override("training.epochs=5")
        assert key == "training.epochs"
        assert value == 5
        assert isinstance(value, int)

    def test_parse_float(self) -> None:
        """Test parsing float override."""
        key, value = parse_override("training.learning_rate=0.001")
        assert key == "training.learning_rate"
        assert value == 0.001
        assert isinstance(value, float)

    def test_parse_boolean_true(self) -> None:
        """Test parsing boolean true override."""
        key, value = parse_override("tracking.enabled=true")
        assert key == "tracking.enabled"
        assert value is True

    def test_parse_boolean_false(self) -> None:
        """Test parsing boolean false override."""
        key, value = parse_override("tracking.enabled=false")
        assert key == "tracking.enabled"
        assert value is False

    def test_parse_null(self) -> None:
        """Test parsing null override."""
        key, value = parse_override("data.max_samples=null")
        assert key == "data.max_samples"
        assert value is None

    def test_parse_string(self) -> None:
        """Test parsing string override."""
        key, value = parse_override("model.base_model=gpt2")
        assert key == "model.base_model"
        assert value == "gpt2"

    def test_invalid_format(self) -> None:
        """Test error on invalid override format."""
        with pytest.raises(ValueError, match="Invalid override format"):
            parse_override("invalid_no_equals")


class TestOutputConfig:
    """Tests for OutputConfig."""

    def test_adapter_path(self) -> None:
        """Test adapter_path property."""
        config = OutputConfig(dir="outputs", adapter_name="test-adapter")
        assert config.adapter_path == Path("outputs/test-adapter")
