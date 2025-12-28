# SLM Function Calling

Fine-tune small language models (GPT-2, Phi-2) for structured function calling in the car control domain.

## Overview

This project provides a complete pipeline for:
- **Training**: Fine-tune language models using LoRA (Low-Rank Adaptation)
- **Inference**: Generate function calls from natural language commands
- **Evaluation**: Measure model accuracy with detailed error classification

The model learns to convert user commands like *"Set the temperature to 22 degrees on the driver side"* into structured function calls:

```json
{"name": "set_temperature", "arguments": {"temperature": 22, "area": ["driver"]}}
```

## Quick Start

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/)
- [VS Code](https://code.visualstudio.com/) with [Dev Containers extension](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.remote-containers)
- (Optional) NVIDIA GPU with [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)

### Getting Started

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/slm-function-calling.git
   cd slm-function-calling
   ```

2. **Open in VS Code**
   ```bash
   code .
   ```

3. **Reopen in Container**

   VS Code will prompt "Reopen in Container" - click it. Or press `Ctrl+Shift+P` → "Dev Containers: Reopen in Container"

4. **Train a model**
   ```bash
   # Debug run (quick test)
   fc-train --config configs/default.yaml configs/debug.yaml

   # Full training
   fc-train --config configs/default.yaml
   ```

5. **Run inference**
   ```bash
   fc-infer --adapter-path outputs/phi2-fc-adapter
   ```

## Project Structure

```
slm-function-calling/
├── .devcontainer/              # Dev container configuration
│   ├── devcontainer.json       # VS Code container settings
│   ├── Dockerfile              # CUDA 12.2 + Python 3.12
│   └── post-create.sh          # GPU detection & setup
├── configs/                    # YAML configuration files
│   ├── default.yaml            # Base configuration
│   ├── phi2.yaml               # Phi-2 specific settings
│   ├── gpt2.yaml               # GPT-2 specific settings
│   └── debug.yaml              # Quick debug settings
├── src/fc_finetune/            # Main package
│   ├── config.py               # Configuration dataclasses
│   ├── schemas.py              # 18 car control function schemas
│   ├── dataset.py              # Data loading & tokenization
│   ├── model.py                # Model & LoRA setup
│   ├── trainer.py              # Training with MLflow
│   ├── inferencer.py           # Inference & prediction
│   ├── evaluator.py            # Evaluation & metrics
│   ├── utils.py                # Parsing utilities
│   └── cli.py                  # CLI entry points
├── data/model_data/            # Training data (.npy files)
├── tests/                      # Test suite
├── notebooks/                  # Jupyter notebooks
├── outputs/                    # Checkpoints & results (gitignored)
└── pyproject.toml              # Project configuration
```

## Configuration

### YAML Config Files

Configuration uses a layered YAML system. Later files override earlier ones.

**configs/default.yaml** - Base configuration with all settings:
```yaml
model:
  base_model: "microsoft/phi-2"
  lora:
    r: 32
    alpha: 32
    dropout: 0.05

training:
  epochs: 2
  batch_size: 32
  learning_rate: 2.0e-5
  max_seq_length: 1024

data:
  train_complete: "data/model_data/fc_data_user_commands-train_complete.npy"
  incomplete_ratio: 0.5

output:
  dir: "outputs"
  adapter_name: "phi2-fc-adapter"

tracking:
  enabled: true
  experiment_name: "slm-function-calling"
```

**configs/gpt2.yaml** - GPT-2 overrides:
```yaml
model:
  base_model: "gpt2"
output:
  adapter_name: "gpt2-fc-adapter"
```

**configs/debug.yaml** - Quick testing:
```yaml
training:
  epochs: 1
  batch_size: 8
data:
  max_samples: 100
tracking:
  enabled: false
```

### Config Layering

Configs are merged in order, with later files overriding earlier ones:

```bash
# Base config only
fc-train --config configs/default.yaml

# Base + GPT-2 overrides
fc-train --config configs/default.yaml configs/gpt2.yaml

# Base + debug settings
fc-train --config configs/default.yaml configs/debug.yaml

# Base + GPT-2 + debug
fc-train --config configs/default.yaml configs/gpt2.yaml configs/debug.yaml
```

### CLI Overrides

Override any config value from command line:

```bash
fc-train --config configs/default.yaml --override training.epochs=5
fc-train --config configs/default.yaml --override training.batch_size=16 --override model.lora.r=64
```

### Full Config Reference

| Section | Key | Type | Default | Description |
|---------|-----|------|---------|-------------|
| model | base_model | str | microsoft/phi-2 | Base model (microsoft/phi-2 or gpt2) |
| model.lora | r | int | 32 | LoRA rank |
| model.lora | alpha | int | 32 | LoRA alpha (scaling) |
| model.lora | dropout | float | 0.05 | LoRA dropout |
| training | epochs | int | 2 | Training epochs |
| training | batch_size | int | 32 | Per-device batch size |
| training | learning_rate | float | 2e-5 | Learning rate |
| training | max_seq_length | int | 1024 | Max sequence length |
| training | gradient_accumulation_steps | int | 2 | Gradient accumulation |
| training | lr_scheduler | str | constant | LR scheduler type |
| data | train_complete | str | - | Path to complete training data |
| data | train_incomplete | str | - | Path to incomplete training data |
| data | incomplete_ratio | float | 0.5 | Ratio of incomplete samples to mix |
| data | max_samples | int | null | Limit samples (for debugging) |
| output | dir | str | outputs | Output directory |
| output | adapter_name | str | phi2-fc-adapter | Adapter directory name |
| tracking | enabled | bool | true | Enable MLflow tracking |
| tracking | experiment_name | str | slm-function-calling | MLflow experiment name |

## Usage

### Training

```bash
# Default Phi-2 training
fc-train --config configs/default.yaml

# GPT-2 training
fc-train --config configs/default.yaml configs/gpt2.yaml

# Debug run (100 samples, 1 epoch)
fc-train --config configs/default.yaml configs/debug.yaml

# Custom settings
fc-train --config configs/default.yaml --override training.epochs=5 --override training.batch_size=64
```

### Multi-GPU Training

Use `torchrun` for distributed training:

```bash
# 2 GPUs
torchrun --nproc_per_node=2 -m fc_finetune.cli train --config configs/default.yaml

# 4 GPUs
torchrun --nproc_per_node=4 -m fc_finetune.cli train --config configs/default.yaml
```

### Inference

**Interactive mode:**
```bash
fc-infer --adapter-path outputs/phi2-fc-adapter

# With GPT-2
fc-infer --adapter-path outputs/gpt2-fc-adapter --base-model gpt2
```

**Single query:**
```bash
fc-infer --adapter-path outputs/phi2-fc-adapter --query "Turn on the headlights"
```

### Evaluation

```bash
# Evaluate with default test data
fc-eval --adapter-path outputs/phi2-fc-adapter --config configs/default.yaml

# Limit samples
fc-eval --adapter-path outputs/phi2-fc-adapter --config configs/default.yaml --max-samples 1000

# Log to MLflow
fc-eval --adapter-path outputs/phi2-fc-adapter --config configs/default.yaml --mlflow
```

## Data

### Dataset Description

The dataset contains natural language commands mapped to function calls for 18 car control functions. Data is pre-generated and stored as NumPy files.

| File | Description | Samples |
|------|-------------|---------|
| train_complete.npy | Complete function calls | ~104k |
| train_incomplete.npy | Incomplete (missing params) | ~15k |
| test_complete.npy | Test set (complete) | ~26k |
| test_incomplete.npy | Test set (incomplete) | ~4k |

### Data Format

Each sample is a dictionary with system/user/assistant messages:

```python
{
    "system": "<|im_start|>system\nYou are a helpful assistant...<|im_end|>\n",
    "user": "<|im_start|>user\nSet the temperature to 22 degrees<|im_end|>\n",
    "assistant": "<|im_start|>assistant\n<functioncall> {\"name\": \"set_temperature\", \"arguments\": \"{'temperature': 22}\"} <|im_end|><|endoftext|>"
}
```

### How Training Works: Loss Computation

During fine-tuning, the model learns to predict the **assistant response** given the system prompt and user message as context. This is achieved through **label masking**.

#### Step-by-Step Walkthrough

Let's trace through a complete example. For clarity, we'll assume **word-level tokenization** (1 word = 1 token).

**Training sample:**
```python
{
    "system": "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n",
    "user": "<|im_start|>user\nSet temperature to 22<|im_end|>\n",
    "assistant": "<|im_start|>assistant\nset_temperature 22<|im_end|>"
}
```

**Step 1: Tokenization (word-level for illustration)**

Each part is tokenized separately:

```
SYSTEM (6 tokens):
  Token:     <|im_start|>  system  You   are   a   helpful  assistant  <|im_end|>
  Position:       0          1      2     3    4      5         6          7

USER (6 tokens):
  Token:     <|im_start|>  user   Set  temperature  to   22   <|im_end|>
  Position:       8          9     10      11       12   13      14

ASSISTANT (4 tokens):
  Token:     <|im_start|>  assistant  set_temperature  22   <|im_end|>
  Position:      15           16            17         18      19
```

**Step 2: Build input_ids, attention_mask, and labels**

```
Position:      0     1     2     3    4    5     6     7     8     9    10    11   12   13    14    15    16    17   18    19
             ┌─────────────────────────────────────┬────────────────────────────────────┬─────────────────────────────────────┐
input_ids:   │ <s>  sys  You  are   a  help asst  <e> │ <s>  usr  Set temp  to   22  <e> │ <s>  asst  set_temp  22   <e>      │
             │            SYSTEM                      │            USER                  │         ASSISTANT                   │
             └─────────────────────────────────────┴────────────────────────────────────┴─────────────────────────────────────┘

             ┌─────────────────────────────────────┬────────────────────────────────────┬─────────────────────────────────────┐
labels:      │ -100 -100 -100 -100 -100 -100 -100 -100│-100 -100 -100 -100 -100 -100 -100 │ <s>  asst  set_temp  22   <e>      │
             │         ALL IGNORED (-100)             │       ALL IGNORED (-100)          │     ACTUAL TOKEN IDS               │
             └─────────────────────────────────────┴────────────────────────────────────┴─────────────────────────────────────┘
```

**Step 3: How Next-Token Prediction Works**

A language model predicts the **next token** at each position. The prediction at position `i` uses all tokens from positions `0` to `i` as context:

```
At position 0:  Given []                                    → Predict token at position 1
At position 1:  Given [<s>]                                 → Predict token at position 2
At position 2:  Given [<s>, sys]                            → Predict token at position 3
...
At position 15: Given [<s>, sys, You, ..., <e>, <s>, usr, Set, ..., <e>] → Predict token at position 16
At position 16: Given [...all previous..., <s>]                          → Predict token at position 17
At position 17: Given [...all previous..., <s>, asst]                    → Predict token at position 18
At position 18: Given [...all previous..., <s>, asst, set_temp]          → Predict token at position 19
```

**Step 4: Loss Computation at Each Position**

The loss is `CrossEntropyLoss(prediction, label)` but **only where label ≠ -100**:

```
Pos │ Context (input up to this point)           │ Model    │ Label │ Loss?
────┼─────────────────────────────────────────────┼──────────┼───────┼─────────────────
 0  │ []                                          │ pred_0   │ -100  │ ✗ SKIP
 1  │ [<s>]                                       │ pred_1   │ -100  │ ✗ SKIP
 2  │ [<s>, sys]                                  │ pred_2   │ -100  │ ✗ SKIP
 3  │ [<s>, sys, You]                             │ pred_3   │ -100  │ ✗ SKIP
... │ ...                                         │ ...      │ -100  │ ✗ SKIP
14  │ [..., Set, temp, to, 22]                    │ pred_14  │ -100  │ ✗ SKIP
────┼─────────────────────────────────────────────┼──────────┼───────┼─────────────────
15  │ [..., <e>]                                  │ pred_15  │ <s>   │ ✓ Loss(pred_15, <s>)
16  │ [..., <e>, <s>]                             │ pred_16  │ asst  │ ✓ Loss(pred_16, asst)
17  │ [..., <e>, <s>, asst]                       │ pred_17  │set_tmp│ ✓ Loss(pred_17, set_temp)
18  │ [..., <e>, <s>, asst, set_temp]             │ pred_18  │  22   │ ✓ Loss(pred_18, 22)
19  │ [..., <e>, <s>, asst, set_temp, 22]         │ pred_19  │ <e>   │ ✓ Loss(pred_19, <e>)
```

**Step 5: What the Model Learns**

The total loss is the sum (or average) of losses **only from positions 15-19** (the assistant tokens):

```
Total Loss = Loss(pred_15, <s>) + Loss(pred_16, asst) + Loss(pred_17, set_temp) + Loss(pred_18, 22) + Loss(pred_19, <e>)
                   │                    │                      │                      │                    │
                   ▼                    ▼                      ▼                      ▼                    ▼
           "After user msg,     "After <s>,          "After asst,           "After func,         "After 22,
            start assistant"     say assistant"       output function"       output value"        end turn"
```

Through backpropagation, the model learns:
- **Position 15**: "When I see the end of a user message, I should start an assistant response with `<|im_start|>`"
- **Position 16**: "After starting assistant turn, output `assistant`"
- **Position 17**: "Given this user request about temperature, output `set_temperature`"
- **Position 18**: "The user said 22, so output `22` as the argument"
- **Position 19**: "End the response with `<|im_end|>`"

#### The Key Insight

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                            │
│   SYSTEM + USER tokens:  Model READS them for context                      │
│                          but is NOT penalized for predictions here         │
│                                                                            │
│   ASSISTANT tokens:      Model MUST predict these correctly                │
│                          Loss is computed, gradients flow back             │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
```

The model sees: `"<|im_start|>system...user\nSet temperature to 22<|im_end|>"`
The model must output: `"<|im_start|>assistant\nset_temperature 22<|im_end|>"`

#### Padding in Batches

When batching samples of different lengths, padding is added to match the longest:

```
Sample 1 (15 tokens): [tok tok ... tok PAD PAD PAD PAD PAD]  → 20 tokens
Sample 2 (20 tokens): [tok tok ... tok tok tok tok tok tok]  → 20 tokens
Sample 3 (18 tokens): [tok tok ... tok tok tok PAD PAD PAD]  → 20 tokens
```

For padded positions:
- `input_ids` = `pad_token_id` (placeholder token)
- `attention_mask` = `0` (tells attention: don't look at these)
- `labels` = `-100` (tells loss: don't compute loss here)

#### Summary Table

| Token Type | In input_ids? | attention_mask | labels | Contributes to Loss? |
|------------|---------------|----------------|--------|---------------------|
| System     | ✓ actual tokens | 1 | -100 | ✗ No (context only) |
| User       | ✓ actual tokens | 1 | -100 | ✗ No (context only) |
| Assistant  | ✓ actual tokens | 1 | actual token IDs | ✓ **Yes** |
| Padding    | ✓ pad_token | 0 | -100 | ✗ No |

The model effectively learns: *"Given this system prompt and user command, generate this function call."*

### Data Generation

The training data was generated using:
1. **Synthetic function calls** - Random valid parameter combinations
2. **LLM-generated user commands** - Natural language from Azure OpenAI

Data generation code is not included in this repository. See the original [fc-finetune-hf](https://github.com/your-org/fc-finetune-hf) repository for the generation pipeline.

## Models

### Supported Models

| Model | Parameters | LoRA Target Modules |
|-------|------------|---------------------|
| **microsoft/phi-2** | 2.7B | q_proj, k_proj, v_proj, dense, fc1, fc2 |
| **gpt2** | 124M | attn.c_attn, mlp.c_fc, mlp.c_proj |

### LoRA Configuration

Both models use the same LoRA hyperparameters:
- **Rank (r)**: 32
- **Alpha**: 32
- **Dropout**: 0.05
- **Modules to save**: lm_head, embeddings

### Adding New Models

To add a new model, update `LORA_TARGET_MODULES` in `src/fc_finetune/model.py`:

```python
LORA_TARGET_MODULES = {
    # ...existing models...
    "your-model/name": {
        "target_modules": ["layer1", "layer2"],
        "modules_to_save": ["lm_head", "embeddings"],
    },
}
```

## Function Schemas

The model supports 18 car control functions:

| Function | Description | Required Params |
|----------|-------------|-----------------|
| set_temperature | Set zone temperature | temperature |
| adjust_temperature | Increase/decrease temp | action |
| set_fan_speed | Set fan to LOW/MEDIUM/HIGH | speed |
| adjust_fan_speed | Increase/decrease fan | speed |
| adjust_seat | Move seat position | position |
| control_window | Open/close windows | window_position |
| set_wiper_speed | Set wiper speed | speed |
| adjust_wiper_speed | Adjust wipers | speed |
| activate_defroster | Defrost windows | - |
| start_engine | Start the engine | - |
| lock_doors | Lock/unlock doors | lock_state |
| play_music | Play music track | - |
| toggle_headlights | Turn lights on/off | light_state |
| set_navigation_destination | Set GPS destination | destination |
| control_ambient_lighting | Set interior lighting | color |
| set_cruise_control | Set cruise speed | speed |
| check_battery_health | Check battery status | - |
| toggle_sport_mode | Enable/disable sport mode | action |

See `src/fc_finetune/schemas.py` for complete parameter definitions.

## Evaluation Metrics

### Error Types

The evaluator classifies errors into 10 categories:

| Error Type | Description |
|------------|-------------|
| InvalidFunction | Wrong function predicted (exists in schema) |
| HallucinatedFunction | Predicted function not in schema |
| MissingParameter | Required parameter not provided |
| HallucinatedParameter | Extra parameter not in schema |
| IncorrectParameterValue | Wrong value for parameter |
| HallucinatedParameterValue | Value not in allowed enum |
| IncorrectParameterTypeArray | Expected array, got scalar |
| MissingArrayElement | Array missing expected element |
| HallucinatedArrayElement | Array has invalid element |
| IncorrectArrayElement | Array element not in ground truth |

### Output Format

Evaluation produces a JSON file with:

```json
{
  "summary": {
    "total": 1000,
    "correct": 892,
    "accuracy": 0.892,
    "function_match_rate": 0.98,
    "argument_match_rate": 0.91
  },
  "per_function": {
    "set_temperature": {
      "total": 120,
      "correct": 108,
      "accuracy": 0.90
    }
  }
}
```

## Experiment Tracking

### MLflow Integration

Training automatically logs to MLflow when `tracking.enabled: true`:

```bash
# View experiments
mlflow ui

# Opens at http://localhost:5000
```

Logged metrics:
- Training loss per step
- Evaluation loss
- Learning rate
- All config parameters

### Disabling Tracking

For quick experiments:
```bash
fc-train --config configs/default.yaml configs/debug.yaml
# debug.yaml sets tracking.enabled: false
```

## Development

### Running Tests

```bash
pytest                      # Run all tests
pytest tests/test_config.py # Run specific file
pytest -v --tb=short        # Verbose with short traceback
```

### Code Quality

```bash
# Linting
ruff check src tests

# Formatting
ruff format src tests

# Type checking
mypy src
```

### Adding Dependencies

```bash
# Runtime dependency
uv add package-name

# Dev dependency
uv add --group dev package-name
```

## Troubleshooting

### GPU Not Detected

```bash
# Check NVIDIA driver on host
nvidia-smi

# Verify container toolkit
docker run --rm --gpus all nvidia/cuda:12.2.2-base-ubuntu22.04 nvidia-smi

# Check PyTorch in container
python -c "import torch; print(torch.cuda.is_available())"
```

### Out of Memory

Reduce batch size or use gradient accumulation:
```bash
fc-train --config configs/default.yaml --override training.batch_size=8 --override training.gradient_accumulation_steps=8
```

### Model Loading Issues

Ensure adapter path is correct and contains:
- `adapter_config.json`
- `adapter_model.safetensors` (or `.bin`)
- `tokenizer_config.json`
- `tokenizer.json`

## License

MIT License - See LICENSE file for details.
