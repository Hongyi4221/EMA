# EMA项目说明文档
## 环境安装

本项目依赖 Conda 环境。请使用根目录下的 `EMA.yaml` 文件创建环境：

```bash
conda env create -f EMA.yaml
conda activate EMA
```

## 项目配置

项目的核心路径配置位于 `EMA/hardcoded_paths.yaml`。在运行代码前，**请务必检查并修改此文件以匹配你的本地环境**。

关键配置项说明(具体可参考yaml中的注释)：

*   **`common`**: 通用路径配置
    *   `sentence_model`: 用于检索的句向量模型路径 (推荐 `all-MiniLM-L6-v2`)。
    *   `embedding_model`: 用于训练记忆决策器的 Embedding 模型路径 (如 `Qwen3-Embedding`)。
    *   `nltk_data`: NLTK 数据存放路径。


**注意**：`inject_yaml_paths_to_code.py` 和 `path_loader.py` 负责加载这些配置。如果未在 YAML 中找到配置，代码会尝试使用默认值，但建议显式配置以避免错误。


## 项目结构

```
EMA/
├── configs/                 # 批量实验的配置文件 (JSON 格式)
├── dataset/                 # 数据集文件 (JSON 格式)
├── EMA/                     # 核心代码目录
│   ├── hardcoded_paths.yaml # 路径配置文件
│   ├── test.py              # 单次评估脚本
│   ├── pipeline_test.py     # 批量实验流水线脚本
│   ├── pipeline_train.py    # 训练流水线脚本
│   ├── MemDecider.py        # 记忆决策模型 
│   ├── memoryManager.py     # 记忆管理核心类
│   ├── prompts/             # Prompt 模板
│   └── ...
└── EMA.yaml                 # Conda 环境配置
```

## 快速开始

### 单次评估 (test.py)
`test.py` 是核心评估脚本，用于在指定数据集上运行模型并评估性能。

**基本用法：**

```bash
python EMA/test.py --dataset_path <数据集路径> --model <模型名称> --backend <后端类型>
```

**参数说明：**
*   `--dataset_path`: (必选) 数据集 JSON 文件路径。
*   `--model`: 模型名称 (默认为 `gpt-4o-mini`)。
*   `--backend`: 后端类型，支持 `openai`, `vllm`, `deepseek` (默认为 `openai`)。
*   `--ratio`: 测试数据比例 (0.0 - 1.0, 默认为 1.0)。
*   `--retrieve_k`: 检索的记忆数量 (默认为 10)。
*   `--output_dir`: 结果输出目录 (默认为 `results`)。
*   `--vllm_base_url`: vLLM 后端的 Base URL (如 `http://localhost:8000/v1`)。
*   `--vllm_api_key`: vLLM API Key。

**示例 (使用 vLLM)：**
```bash
python EMA/test.py \
  --dataset_path dataset/gt_locomo10_test.json \
  --model Qwen3-4B \
  --backend vllm \
  --vllm_base_url http://localhost:8000/v1 \
  --ratio 0.1
```

### 批量实验 (pipeline_test.py)
`pipeline_test.py` 支持通过 JSON 配置文件批量运行实验。它会自动管理实验目录、日志记录和资源释放。
**基本用法：**
```bash
python EMA/pipeline_test.py --batch_config <配置文件路径>
```

**配置文件格式 (可以参考示例: `EMA/configs/example.json`)：**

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

**运行命令：**

```bash
python EMA/pipeline_test.py --batch_config EMA/configs/example.json --pipe_out_dir pipeOut
```
实验结果将保存在 `pipeOut/<时间戳>` 目录下，包含详细日志 `pipeline.log` 和结果摘要 `sum_<timestamp>.txt`。

示例:
···bash
python EMA/pipeline_test.py \
  --batch_config EMA/configs/example.json \
  --model Qwen3-4B \
  --pipe_out_dir EMA/output/test\
···

### 模型训练 (pipeline_train.py)

`pipeline_train.py` 用于训练记忆决策模型。它封装了训练过程的日志记录和监控。

**基本用法：**

```bash
python EMA/pipeline_train.py --mode <stage1|stage2> [其他参数]
```

**参数说明：**

*   `--mode`: (必选) 训练模式，`stage1` (监督学习) 或 `stage2` (RL Pipeline)。
*   `--train_path`: 训练集路径。
*   `--val_path`: 验证集路径。
*   `--outputDir`: 训练输出目录。
*   `--epochs`: 训练轮数。
*   `--lr`: 学习率。
*   `--model_name`: 用于生成/评估的 LLM 名称。

**示例：**

```bash
python EMA/pipeline_train.py \
  --mode stage1 \
  --epochs 50 \
  --outputDir trainOutput \
  --train_path dataset/gt_locomo10_train.json
```
