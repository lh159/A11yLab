
# SenseVoice ASR 部署与推理指南

本项目基于阿里通义实验室的 [FunASR](https://github.com/alibaba-damo-academy/FunASR) 框架，使用 **SenseVoiceSmall** 模型进行语音识别。本项目经过定制化修改，支持输出**富文本格式（去除特定Emoji）**以及**字符级置信度（Probabilities）**。

## 📋 目录

1.  [环境准备](#1-环境准备)
2.  [关键步骤：核心文件替换](#2-关键步骤核心文件替换)
3.  [代码脚本](#3-代码脚本)
4.  [运行推理](#4-运行推理)
5.  [结果说明](#5-结果说明)

---

## 1. 环境准备

请确保您的系统已安装 Python 3.8+。强烈建议在虚拟环境中安装依赖并在有 NVIDIA GPU 时配置 CUDA（可选但推荐）。

### 推荐步骤（逐条执行）

```bash
# 1) 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

# 2) （可选）检查 NVIDIA 驱动与 CUDA 是否可用
# 如果有 GPU，运行：
nvidia-smi
# 在 Python 中检查 torch 是否能识别 CUDA：
python -c "import torch; print(torch.__version__, 'CUDA:', torch.cuda.is_available())"

# 3) 安装 PyTorch / torchaudio
# 根据您的 CUDA 版本选择合适的安装命令。可参考 PyTorch 官方安装页：`https://pytorch.org/get-started/locally/`
# CPU-only 示例：
pip install torch torchaudio
# 常见 CUDA 示例（仅作示例，请以官方命令为准）：
# pip install --index-url https://download.pytorch.org/whl/cu118 torch torchaudio

# 4) 安装 FunASR 和 ModelScope（项目依赖）
pip install funasr modelscope

# 5) 安装音频处理 Python 库
pip install ffmpeg-python soundfile

# 6) 安装系统级依赖（Ubuntu/Debian）
sudo apt update && sudo apt install -y ffmpeg libsndfile1

# 7) 验证安装
python -c "import funasr, modelscope; print('funasr', funasr.__version__, 'modelscope', modelscope.__version__)"
python -c "import torchaudio; print('torchaudio', torchaudio.__version__)"
```

如果遇到依赖版本冲突或需要在特定 CUDA 版本上安装，请优先参考 `https://pytorch.org/get-started/locally/` 的安装说明，并根据输出的 pip install 命令安装对应的 wheel。

---

## 2. 关键步骤：核心文件替换

**⚠️ 注意：这是本项目运行成功的必要步骤。**

我们需要替换 FunASR 库中的 `SenseVoice` 模型定义文件，以支持特定的推理逻辑或置信度输出。

1.  **准备修改后的 `model.py`**：
    确保您手中已经拥有了修改好的 `model.py` 文件。

2.  **定位 FunASR 安装路径**：
    在终端运行以下命令查看安装位置：
    ```bash
    pip show funasr
    ```
    *输出示例：`Location: /usr/local/lib/python3.10/site-packages`*

3.  **执行替换**：
    将您准备好的 `model.py` 覆盖到目标目录。
    
    *假设您的修改文件在当前目录下，目标路径参考上方查询结果：*
    ```bash
    # 路径仅供参考，请根据实际 pip show funasr 的结果修改
    cp ./model.py /usr/local/lib/python3.10/site-packages/funasr/models/sense_voice/model.py
    ```

---


## 3. 运行推理

**执行命令**：
    ```bash
    python inference.py
    ```

---

## 4. 结果说明

程序运行后将输出两部分内容：

1.  **识别文本 (Text)**：
    *   已自动进行 ITN (逆文本标准化，如将“一二三”转为“123”)。
    *   已移除 `😊`, `🎼`, `😔` 等特定情感符号。
    
2.  **字级置信度 (Prob)**：
    *   返回一个列表，包含每个字符及其对应的预测概率（0-1之间）。
    *   主要用于评估识别结果的可靠性，或用于后续的对齐任务。

### 输出示例

**文本：**
```text
这是一段实时流语音转写的测试音频，123456789。
```

**置信度：**
```python
[
    {'这': 0.9988}, 
    {'是': 0.9989}, 
    {'一': 0.9997}, 
    # ... 省略中间部分 ...
    {'9': 0.9983}, 
    {'。': 0.9999}
]
```