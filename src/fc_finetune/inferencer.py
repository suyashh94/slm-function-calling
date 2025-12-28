"""Inference for fine-tuned function calling models."""

from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import PreTrainedTokenizer

from fc_finetune.config import ModelConfig
from fc_finetune.model import ModelLoader
from fc_finetune.utils import parse_function_call

# System prompt for function calling
SYSTEM_PROMPT = (
    "You are a helpful assistant. You have to either provide a way to answer "
    "user's request or answer user's query."
)


class Inferencer:
    """Handles inference for fine-tuned function calling models."""

    def __init__(
        self,
        adapter_path: Path | str,
        base_model: str = "microsoft/phi-2",
        device: str | None = None,
    ) -> None:
        """Initialize the inferencer.

        :param adapter_path: Path to saved LoRA adapter
        :param base_model: Base model name
        :param device: Device to use (auto-detected if None)
        """
        self.adapter_path = Path(adapter_path)
        self.base_model = base_model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._model: torch.nn.Module | None = None
        self._tokenizer: PreTrainedTokenizer | None = None

        # Load model
        self._load_model()

    def _load_model(self) -> None:
        """Load the fine-tuned model."""
        config = ModelConfig(base_model=self.base_model)
        loader = ModelLoader(config)

        self._model, self._tokenizer = loader.load_finetuned(
            self.adapter_path,
            device=self.device,
        )

    def predict(self, user_query: str, max_length: int = 128) -> dict[str, Any]:
        """Generate a function call prediction for a user query.

        :param user_query: User's natural language command
        :param max_length: Maximum generation length
        :return: Dict with 'response', 'parsed' (function call), and optionally 'error'
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        # Format as chat
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_query},
        ]

        # Apply chat template
        input_text = self._tokenizer.apply_chat_template(messages, tokenize=False)

        # Tokenize
        inputs = self._tokenizer(input_text, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Generate
        with torch.no_grad():
            outputs = self._model.generate(
                **inputs,
                max_length=len(inputs["input_ids"][0]) + max_length,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )

        # Decode response (only the generated part)
        full_response = self._tokenizer.decode(outputs[0], skip_special_tokens=False)
        response = full_response[len(input_text) :]

        # Parse function call
        parsed = parse_function_call(response)

        result: dict[str, Any] = {
            "response": response,
            "parsed": parsed,
        }

        if "error" in parsed:
            result["error"] = parsed["error"]

        return result

    def predict_batch(
        self,
        samples: list[dict[str, Any]],
        max_length: int = 512,
        show_progress: bool = True,
    ) -> list[dict[str, Any]]:
        """Generate predictions for a batch of samples.

        :param samples: List of samples with 'system', 'user', 'assistant' keys
        :param max_length: Maximum generation length
        :param show_progress: Whether to show progress bar
        :return: List of samples with added 'model_response' and 'parsed' keys
        """
        if self._model is None or self._tokenizer is None:
            raise RuntimeError("Model not loaded")

        results = []
        iterator = tqdm(samples, desc="Generating predictions") if show_progress else samples

        for sample in iterator:
            # Get input text from sample
            if "messages_templated" in sample:
                # Training data format
                messages = sample["messages_templated"]
                input_text = messages["system"] + messages["user"]
            else:
                # Direct format
                input_text = sample.get("system", "") + sample.get("user", "")

            # Tokenize
            inputs = self._tokenizer(input_text, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            # Generate
            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs,
                    max_length=len(inputs["input_ids"][0]) + max_length,
                    pad_token_id=self._tokenizer.pad_token_id,
                    eos_token_id=self._tokenizer.eos_token_id,
                )

            # Decode response
            full_response = self._tokenizer.decode(outputs[0], skip_special_tokens=False)
            response = full_response[len(input_text) :]

            # Add to sample
            result = dict(sample)
            result["model_response"] = response
            result["parsed"] = parse_function_call(response)

            results.append(result)

        return results

    def interactive(self) -> None:
        """Run interactive inference mode.

        Allows the user to type commands and see model predictions.
        Type 'quit' or 'exit' to stop.
        """
        print("\n" + "=" * 60)
        print("Interactive Function Calling Inference")
        print("=" * 60)
        print(f"Model: {self.base_model}")
        print(f"Adapter: {self.adapter_path}")
        print(f"Device: {self.device}")
        print("\nType your command (or 'quit' to exit):\n")

        while True:
            try:
                user_input = input("You: ").strip()

                if not user_input:
                    continue

                if user_input.lower() in ("quit", "exit", "q"):
                    print("Goodbye!")
                    break

                # Get prediction
                result = self.predict(user_input)

                # Display result
                print(f"\nResponse: {result['response']}")

                if "error" not in result["parsed"]:
                    parsed = result["parsed"]
                    print(f"Function: {parsed['fn_name']}")
                    print(f"Arguments: {parsed['properties']}")
                else:
                    print(f"Parse Error: {result['parsed']['error']}")

                print()

            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}\n")
