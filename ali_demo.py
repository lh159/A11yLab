# inference.py
import os
from funasr import AutoModel
from funasr.utils.postprocess_utils import rich_transcription_postprocess

# ---------------- 配置部分 ----------------
# 使用已替换到 site-packages 的模型类名（无需从 ModelScope 下载）
# 我们在 funasr 包中已注册 `SenseVoiceSmall`，因此直接使用该名称即可构建模型
model_origin_path = "/root/demo_1/xu_zhuxi_model/SenseVoiceSmall"
# 如果有本地微调后的模型目录，替换为该目录路径；否则保持与 origin 一致
model_trained_path = "/root/demo_1/xu_zhuxi_model/SenseVoiceSmall"

# 如果你希望使用本地的 `model.py` 作为 remote_code（通常不需要，因为已替换 site-packages）
# 可设置为相对/绝对路径；否则置为 None
local_model_file = None
audio_file_path = "test.mp3"  # 待测试音频文件

# ---------------- 模型加载 ----------------
print("正在加载模型...")

# 加载原始模型
modelOR = AutoModel(
    model=model_origin_path,
    trust_remote_code=False,
    vad_model=None,
    vad_kwargs={"max_single_segment_time": 30000},
    device="cuda:0",
)

# 加载训练后模型
modelTR = AutoModel(
    model=model_trained_path,
    trust_remote_code=False,
    vad_model=None,
    vad_kwargs={"max_single_segment_time": 30000},
    device="cuda:0",
)


# ---------------- 推理函数定义 ----------------

def asr_inference(model, path):
    """通用推理函数"""
    res = model.generate(
        input=path,
        cache={},
        language="auto",  # 支持 "zn", "en", "yue", "ja", "ko", "nospeech"
        use_itn=True,
        batch_size_s=60,
        merge_vad=True,
        merge_length_s=15,
    )

    # 后处理：使用官方工具处理富文本，并手动清理特定Emoji
    text = rich_transcription_postprocess(res[0]["text"]) \
        .replace("😊", "") \
        .replace("🎼", "") \
        .replace("😔", "")

    # 获取置信度 (Probabilities)
    prob = res[0].get("prob", [])  # 防止无prob时报错

    return text, prob


def asr_fileOR(path):
    return asr_inference(modelOR, path)


def asr_fileTR(path):
    return asr_inference(modelTR, path)


# ---------------- 执行测试 ----------------

if __name__ == "__main__":
    if not os.path.exists(audio_file_path):
        print(f"错误: 找不到音频文件 {audio_file_path}，请先准备音频。")
    else:
        print(f"\n开始推理文件: {audio_file_path}")

        # 这里演示使用原始模型进行推理
        text, prob = asr_fileOR(audio_file_path)

        print("\n--- 识别文本 ---")
        print(text)

        print("\n--- 字级置信度 ---")
        print(prob)