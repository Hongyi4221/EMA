# EMA (AgenticMemory) Project Documentation

## Installation

This project depends on a Conda environment. Please create the environment using the `EMA.yaml` file located in the root directory:

```bash
conda env create -f EMA.yaml
conda activate EMA
```

## Project Configuration

The core path configuration is located in `EMA/hardcoded_paths.yaml`. Before running any code, **please strictly check and modify this file to match your local environment**.

Key configuration items (refer to comments in yaml for details):

*   **`common`**: General path settings
    *   `sentence_model`: Path to the sentence transformer model for retrieval (Recommended: `all-MiniLM-L6-v2`).
    *   `embedding_model`: Path to the Embedding model for training the memory decider (e.g., `Qwen3-Embedding`).
    *   `nltk_data`: NLTK data directory.

**Note**: `inject_yaml_paths_to_code.py` and `path_loader.py` are responsible for loading these configurations. If a config is not found in the YAML, the code tries to use default values, but explicit configuration is recommended to avoid errors.

## Project Structure

```
EMA/
├── configs/                 # Config files for batch experiments (JSON format)
├── dataset/                 # Dataset files (JSON format)
├── EMA/                     # Core code directory
│   ├── hardcoded_paths.yaml # Path configuration file
│   ├── test.py              # Single evaluation script
│   ├── pipeline_test.py     # Batch experiment pipeline script
│   ├── pipeline_train.py    # Training pipeline script
│   ├── MemDecider.py        # Memory decision model 
│   ├── memoryManager.py     # Core memory management class
│   ├── prompts/             # Prompt templates
│   └── ...
└── EMA.yaml                 # Conda environment configuration
```

## Quick Start

### Single Evaluation (test.py)

`test.py` is the core evaluation script used to run the model on a specific dataset and evaluate performance.

**Basic Usage:**

```bash
python EMA/test.py --dataset_path <dataset_path> --model <model_name> --backend <backend_type>
```

**Arguments:**

*   `--dataset_path`: (Required) Path to the dataset JSON file.
*   `--model`: Model name (default: `gpt-4o-mini`).
*   `--backend`: Backend type, supports `openai`, `vllm`, `deepseek` (default: `openai`).
*   `--ratio`: Ratio of test data to use (0.0 - 1.0, default: 1.0).
*   `--retrieve_k`: Number of memories to retrieve (default: 10).
*   `--output_dir`: Directory to save results (default: `results`).
*   `--vllm_base_url`: Base URL for vLLM backend (e.g., `http://localhost:8000/v1`).
*   `--vllm_api_key`: vLLM API Key.

**Example (using vLLM):**

```bash
python EMA/test.py \
  --dataset_path dataset/gt_locomo10_test.json \
  --model Qwen3-4B \
  --backend vllm \
  --vllm_base_url http://localhost:8000/v1 \
  --ratio 0.1
```

### Batch Experiments (pipeline_test.py)

`pipeline_test.py` supports running batch experiments defined in a JSON configuration file. It automatically manages experiment directories, logging, and resource cleanup.

**Basic Usage:**

```bash
python EMA/pipeline_test.py --batch_config <config_file_path>
```

**Config File Format (e.g., `EMA/configs/example.json`):**

```json
[
    {
        "dataset": "dataset/gt_LongMTplus.json",
        "model": "Qwen3-4B",
        "ratio": 0.2,
        "backend": "vllm",
        "retrieve_k": 10,
        "vllm_base_url": "http://localhost:8000/v1"
    },
    {
        "dataset": "dataset/gt_locomo10_test.json",
        "model": "gpt-4o",
        "backend": "openai"
    }
]
```

**Run Command:**

```bash
python EMA/pipeline_test.py --batch_config EMA/configs/example.json --pipe_out_dir pipeOut
```

Results will be saved in `pipeOut/<timestamp>` directory, including detailed log `pipeline.log` and summary `sum_<timestamp>.txt`.

Example:

```bash
python EMA/pipeline_test.py \
  --batch_config EMA/configs/example.json \
  --model Qwen3-4B \
  --pipe_out_dir EMA/output/test
```

### Model Training (pipeline_train.py)

`pipeline_train.py` is used to train the memory decision model. It encapsulates the logging and monitoring of the training process.

**Basic Usage:**

```bash
python EMA/pipeline_train.py --mode <stage1|stage2> [other_args]
```

**Arguments:**

*   `--mode`: (Required) Training mode, `stage1` (Supervised) or `stage2` (RL Pipeline).
*   `--train_path`: Path to training dataset.
*   `--val_path`: Path to validation dataset.
*   `--outputDir`: Output directory for training.
*   `--epochs`: Number of epochs.
*   `--lr`: Learning rate.
*   `--model_name`: LLM name used for generation/evaluation.

**Example:**

```bash
python EMA/pipeline_train.py \
  --mode stage1 \
  --epochs 50 \
  --outputDir trainOutput \
  --train_path dataset/gt_locomo10_train.json
```
