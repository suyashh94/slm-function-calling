"""Model loading and LoRA configuration."""

from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig as PeftLoraConfig
from peft import PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizer
from trl import setup_chat_format

from fc_finetune.config import ModelConfig

# Model-specific LoRA target modules
LORA_TARGET_MODULES: dict[str, dict[str, Any]] = {
    "microsoft/phi-2": {
        "target_modules": ["q_proj", "k_proj", "v_proj", "dense", "fc1", "fc2"],
        "modules_to_save": ["lm_head", "embed_tokens"],
    },
    "gpt2": {
        "target_modules": ["attn.c_attn", "mlp.c_fc", "mlp.c_proj"],
        "modules_to_save": ["lm_head", "transformer.wte"],
    },
}


class ModelLoader:
    """Handles model loading and LoRA configuration."""

    def __init__(self, config: ModelConfig) -> None:
        """Initialize the model loader.

        :param config: Model configuration
        """
        self.config = config
        self._model: PreTrainedModel | None = None
        self._tokenizer: PreTrainedTokenizer | None = None

    def load_base_model(self) -> tuple[PreTrainedModel, PreTrainedTokenizer]:
        """Load base model and tokenizer with chat format.

        :return: Tuple of (model, tokenizer)
        """
        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(self.config.base_model)

        # Load model
        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            trust_remote_code=True,
        )

        # Disable caching for training
        self._model.config.use_cache = False
        self._model.config.pretraining_tp = 1

        # Setup chat format (adds special tokens)
        self._model, self._tokenizer = setup_chat_format(self._model, self._tokenizer)

        return self._model, self._tokenizer

    def apply_lora(self, model: PreTrainedModel | None = None) -> PeftModel:
        """Apply LoRA configuration to the model.

        :param model: Model to apply LoRA to (uses self._model if None)
        :return: PeftModel with LoRA applied
        """
        if model is None:
            model = self._model

        if model is None:
            raise ValueError("No model loaded. Call load_base_model() first.")

        # Get model-specific LoRA targets
        lora_targets = self._get_lora_targets()

        # Create LoRA config
        peft_config = PeftLoraConfig(
            r=self.config.lora.r,
            lora_alpha=self.config.lora.alpha,
            target_modules=lora_targets["target_modules"],
            modules_to_save=lora_targets["modules_to_save"],
            lora_dropout=self.config.lora.dropout,
            bias="none",
            task_type="CAUSAL_LM",
        )

        # Apply LoRA
        peft_model = get_peft_model(model, peft_config)
        peft_model.config.use_cache = False

        self._model = peft_model
        return peft_model

    def load_finetuned(
        self,
        adapter_path: Path | str,
        device: str = "cuda",
    ) -> tuple[PeftModel, PreTrainedTokenizer]:
        """Load a fine-tuned model with LoRA adapter.

        :param adapter_path: Path to saved LoRA adapter
        :param device: Device to load model on
        :return: Tuple of (model, tokenizer)
        """
        adapter_path = Path(adapter_path)

        # Load tokenizer from adapter path
        self._tokenizer = AutoTokenizer.from_pretrained(adapter_path)

        # Get vocabulary size from loaded tokenizer
        new_vocab_size = len(self._tokenizer)

        # Load base model
        self._model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            trust_remote_code=True,
        )

        # Resize embeddings to match fine-tuned tokenizer
        self._model.resize_token_embeddings(new_vocab_size)

        # Load LoRA adapter
        peft_model = PeftModel.from_pretrained(self._model, adapter_path)

        # Move to device
        if device == "cuda" and torch.cuda.is_available():
            peft_model = peft_model.to("cuda")
        else:
            peft_model = peft_model.to("cpu")

        self._model = peft_model
        return peft_model, self._tokenizer

    def _get_lora_targets(self) -> dict[str, Any]:
        """Get LoRA target modules for the current model.

        :return: Dict with target_modules and modules_to_save
        """
        if self.config.base_model in LORA_TARGET_MODULES:
            return LORA_TARGET_MODULES[self.config.base_model]

        # Default for unknown models - try common transformer layer names
        return {
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "modules_to_save": ["lm_head"],
        }

    @property
    def model(self) -> PreTrainedModel | None:
        """Get the loaded model."""
        return self._model

    @property
    def tokenizer(self) -> PreTrainedTokenizer | None:
        """Get the loaded tokenizer."""
        return self._tokenizer

    @staticmethod
    def get_device() -> torch.device:
        """Get the best available device.

        :return: torch.device for CUDA if available, else CPU
        """
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
