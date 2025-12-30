# BERT 情感分析项目

[English](#bert-sentiment-analysis-project) | 中文

## 项目概述

本项目提供了一套全面的工具，用于微调和评估基于 BERT 的情感分析模型。该项目基于 Hugging Face `transformers` 库构建，并使用 IMDB 数据集进行训练和评估。主要目标是展示标准的微调流程，并通过消融研究探讨不同模型配置对性能的影响。

项目还集成了 `SwanLab` 进行实验跟踪，可以详细记录和可视化训练过程中的各项指标。

## 功能特性

- **标准微调**: 提供 `BERT_train.py` 脚本，用于在 IMDB 情感分析任务上微调标准的 `bert-base-uncased` 模型。
- **消融研究**: 提供 `train_ablation.py` 脚本，用于对不同的 BERT 配置进行实验：
  - **完整微调 (Full Fine-Tuning)**: 标准的端到端微调。
  - **从零训练 (Train from Scratch)**: 不使用预训练权重，从头开始训练模型。
  - **冻结 BERT (Frozen BERT)**: 冻结 Transformer 层，仅训练分类头。
  - **单向注意力 (Unidirectional Attention)**: 将注意力机制修改为因果模式（GPT-style）。
- **模型推理**:
  - `BERT_play.py`: 加载模型进行推理，并将结果（包括混淆矩阵）上传到 SwanLab。
  - `BERT_play_local.py`: 纯本地推理脚本，不依赖 SwanLab，直接在控制台输出结果并显示混淆矩阵图。
- **实验跟踪**: 集成了 `SwanLab` 回调函数，可在训练期间记录指标、配置和模型预测。
- **数据可视化**: 包含 `plot_matrix.py` 脚本，用于生成和显示混淆矩阵以评估模型。

## 安装指南

建议使用 Conda 来管理项目环境。

1. **克隆仓库（如果适用）并进入项目目录。**

2. **创建并激活 Conda 环境：**

   ```bash
   conda create --name bert-sentiment python=3.9
   conda activate bert-sentiment
   ```

3. **安装所需的依赖包：**

   项目依赖于特定版本的库以确保可复现性。请使用以下命令安装：

   ```bash
   pip install -r requirements.txt
   ```

   `requirements.txt` 文件内容如下，确保 `transformers`、`datasets` 和 `swanlab` 的版本不低于指定版本：

   ```txt
   transformers>=4.41.0
   datasets>=2.19.1
   swanlab>=0.3.3
   torch
   numpy
   matplotlib
   seaborn
   scikit-learn
   ```

## 使用方法

### 标准模型训练

要训练标准 BERT 模型，请运行 `BERT_train.py` 脚本。该脚本将在 IMDB 数据集上微调 `bert-base-uncased` 模型，并将训练好的模型保存到 `./sentiment_model/` 目录。

```bash
python BERT_train.py
python BERT_train_large.py
```

### 消融实验

`train_ablation.py` 脚本用于运行消融研究。您可以使用 `--ablation_mode` 命令行参数选择所需的实验模式。

- **完整微调 (默认):**

  ```bash
  python train_ablation.py --ablation_mode full
  ```

- **从零训练:**

  ```bash
  python train_ablation.py --ablation_mode scratch
  ```

- **冻结 Transformer 层:**

  ```bash
  python train_ablation.py --ablation_mode frozen
  ```

- **单向注意力:**

  ```bash
  python train_ablation.py --ablation_mode unidirectional
  ```

每个实验都会将训练好的模型保存到独立的目录中（例如 `./sentiment_model_frozen/`），以避免冲突。

#### 一次性运行所有消融实验

如果您想依次运行所有四个消融模式并对比结果，可以使用以下命令：



```bash
CUDA_VISIBLE_DEVICES=5 python train_ablation.py --ablation_mode scratch && CUDA_VISIBLE_DEVICES=5 python train_ablation.py --ablation_mode frozen && CUDA_VISIBLE_DEVICES=5 python train_ablation.py --ablation_mode unidirectional
```

所有实验完成后，您可以：
- 在 SwanLab 平台查看所有实验的对比图表
- 在各自的结果目录查看评估指标：`results_full/`, `results_scratch/`, `results_frozen/`, `results_unidirectional/`

#### 查看消融实验结果对比

使用 `check_results.py` 脚本可以快速查看所有消融实验的训练状态：

```bash
python check_results.py
```

该脚本会显示各个模式的模型是否已训练完成。

#### 评估所有模型准确率

训练完成后，使用 `evaluate_all_models.py` 在 IMDB 测试集上评估所有模型的准确率：

```bash
python evaluate_all_models.py
```

该脚本会：
- 在完整的 IMDB 测试集（25,000条）上评估每个模型
- 输出详细的准确率对比
- 计算与完整模型（full）的性能差距


我们的评估结果如下
```
================================================================================
模式                   准确率             状态
--------------------------------------------------------------------------------
full                 0.9402 (94.02%) ✓ 完成
scratch              0.5000 (50.00%) ✓ 完成
frozen               0.6841 (68.41%) ✓ 完成
unidirectional       0.5000 (50.00%) ✓ 完成
================================================================================

与完整模型的性能差距:
  scratch             : -44.02%
  frozen              : -25.62%
  unidirectional      : -44.02%
```

**注意**：完整评估需要 10-20 分钟（取决于 GPU 性能）。

### 模型推理

本项目提供两个推理脚本：

1. **本地推理 (无需 SwanLab):**
   如果您只想在本地快速查看模型预测结果，请使用 `BERT_play_local.py`。

   ```bash
   # 使用默认模型 (sentiment_model_standard)
   python BERT_play_local.py
   
   # 指定模型路径
   python BERT_play_local.py --model_path ./sentiment_model_large

   ```

   该脚本会加载指定模型，在控制台打印预测结果，并生成一个本地的混淆矩阵图像。

2. **使用 SwanLab 进行推理和记录:**
   如果您想将推理结果记录到 SwanLab 以便跟踪和比较，请使用 `BERT_play.py`。

   ```bash
   # 使用默认模型 (sentiment_model_standard)
   python BERT_play.py
   
   # 指定模型路径
   python BERT_play.py --model_path ./sentiment_model_large

   ```

   该脚本会将预测的文本和混淆矩阵上传到您的 SwanLab 项目中。

**参数说明:**
- `--model_path`: 模型路径，可以是任何训练好的模型目录，默认为 `./sentiment_model_standard`

### 可视化混淆矩阵

要根据特定数据生成混淆矩阵的可视化结果，可以修改并运行 `plot_matrix.py` 脚本。

```bash
python plot_matrix.py
```

该脚本将显示混淆矩阵图，您可以将其保存用于分析。

---

## BERT Sentiment Analysis Project

English | [中文](#bert-情感分析项目)

### Project Overview

This project provides a comprehensive suite for fine-tuning and evaluating BERT-based models for sentiment analysis tasks. It is built upon the Hugging Face `transformers` library and utilizes the IMDB dataset for training and evaluation. The primary goal is to demonstrate standard fine-tuning procedures and explore the impact of different model configurations through ablation studies.

The project also integrates with `SwanLab` for experiment tracking, allowing for detailed logging and visualization of training metrics.

## Features

- **Standard Fine-Tuning**: A script (`BERT_train.py`) for fine-tuning a standard `bert-base-uncased` model on the IMDB sentiment analysis task.
- **Ablation Studies**: A dedicated script (`train_ablation.py`) to conduct experiments on different BERT configurations:
  - **Full Fine-Tuning**: Standard end-to-end fine-tuning.
  - **Train from Scratch**: Training the model without pre-trained weights.
  - **Frozen BERT**: Freezing the Transformer layers and only training the classification head.
  - **Unidirectional Attention**: Modifying the attention mechanism to be causal (GPT-style).
- **Inference**:
  - `BERT_play.py`: Load the model for inference and upload results (including confusion matrix) to SwanLab.
  - `BERT_play_local.py`: Purely local inference script, does not rely on SwanLab, directly outputs results to the console and displays confusion matrix plot.
- **Experiment Tracking**: Integrated `SwanLab` callbacks to log metrics, configurations, and model predictions during training.
- **Data Visualization**: Includes a script (`plot_matrix.py`) to generate and display a confusion matrix for model evaluation.

### Installation

To set up the project environment, it is recommended to use Conda for environment management.

1. **Clone the repository (if applicable) and navigate to the project directory.**

2. **Create and activate a Conda environment:**

   ```bash
   conda create --name bert-sentiment python=3.9
   conda activate bert-sentiment
   ```

3. **Install the required dependencies:**

   This project relies on specific library versions for reproducibility. Install them using the following command:

   ```bash
   pip install -r requirements.txt
   ```

   The `requirements.txt` file specifies the minimum required versions for key packages:

   ```txt
   transformers>=4.41.0
   datasets>=2.19.1
   swanlab>=0.3.3
   torch
   numpy
   matplotlib
   seaborn
   scikit-learn
   ```

### Usage

### Standard Model Training

To train the standard BERT model, run the `BERT_train.py` script. This will fine-tune the `bert-base-uncased` model on the IMDB dataset and save the resulting model to the `./sentiment_model/` directory.

```bash
python BERT_train.py
```

### Ablation Experiments

The `train_ablation.py` script is used to run the ablation studies. You can select the desired experiment mode using the `--ablation_mode` command-line argument.

- **Full Fine-Tuning (Default):**

  ```bash
  python train_ablation.py --ablation_mode full
  ```

- **Train from Scratch:**

  ```bash
  python train_ablation.py --ablation_mode scratch
  ```

- **Frozen Transformer Layers:**

  ```bash
  python train_ablation.py --ablation_mode frozen
  ```

- **Unidirectional Attention:**

  ```bash
  python train_ablation.py --ablation_mode unidirectional
  ```

Each experiment will save the trained model to a separate directory (e.g., `./sentiment_model_frozen/`) to avoid conflicts.

### Inference

This project provides two scripts for inference:

1. **Local Inference (No SwanLab):**
   To quickly perform inference locally without logging to SwanLab, use the `BERT_play_local.py` script.

   ```bash
   # Use default model (sentiment_model_standard)
   python BERT_play_local.py
   
   # Specify model path
   python BERT_play_local.py --model_path ./sentiment_model_large
   python BERT_play_local.py --model_path ./sentiment_model_scratch
   python BERT_play_local.py --model_path ./sentiment_model_frozen
   ```

   This script will load the specified model, print predictions to the console, and display a locally generated confusion matrix.

2. **Inference with SwanLab Logging:**
   To log inference results to SwanLab for tracking and comparison, use the `BERT_play.py` script.

   ```bash
   # Use default model (sentiment_model_standard)
   python BERT_play.py
   
   # Specify model path
   python BERT_play.py --model_path ./sentiment_model_large
   python BERT_play.py --model_path ./sentiment_model_unidirectional
   ```

   This will upload the predicted texts and the confusion matrix to your SwanLab project.

**Parameter:**
- `--model_path`: Path to the trained model directory. Can be any trained model. Default is `./sentiment_model_standard`

### Visualizing a Confusion Matrix

To generate a confusion matrix visualization based on specific data, you can modify and run the `plot_matrix.py` script.

```bash
python plot_matrix.py
```

This will display a plot of the confusion matrix, which can be saved for analysis.
