import os
import sys

# ==============================================================================
# 🟢 核心配置：强制使用阿里云镜像 (AutoDL 环境下的“内网”通道，最稳、最快)
# 必须在 import huggingface_hub 之前设置！
# ==============================================================================
os.environ["HF_ENDPOINT"] = "https://mirrors.aliyun.com/huggingface"

from huggingface_hub import snapshot_download
import config

# 引入 spacy 下载工具
try:
    import spacy.cli
    import spacy.util
except ImportError:
    print("正在安装 spacy 库...")
    os.system("pip install spacy")
    import spacy.cli
    import spacy.util

def download_all_models():
    print(f"📂 模型保存目录: {config.MODEL_DIR}")
    print(f"🌐 当前强制使用的镜像源: {os.environ.get('HF_ENDPOINT')}")
    
    # =========================================================
    # 1. 下载 Qwen (已存在会自动跳过)
    # =========================================================
    if not os.path.exists(config.LLM_MODEL_PATH):
        print(f"\n⬇️ Downloading Qwen: {config.LLM_MODEL_ID}...")
        try:
            snapshot_download(
                repo_id=config.LLM_MODEL_ID,
                local_dir=config.LLM_MODEL_PATH,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot"] 
            )
        except Exception as e:
            print(f"⚠️ Qwen 下载警告: {e}")
    else:
        print(f"✅ Qwen 已存在: {config.LLM_MODEL_PATH}")

    # =========================================================
    # 2. 下载 Embedding 模型
    # =========================================================
    if not os.path.exists(config.EMBEDDING_MODEL_PATH):
        print(f"\n⬇️ Downloading Embedding: {config.EMBEDDING_MODEL_ID}...")
        try:
            snapshot_download(
                repo_id=config.EMBEDDING_MODEL_ID,
                local_dir=config.EMBEDDING_MODEL_PATH,
                ignore_patterns=["*.msgpack", "*.h5", "*.ot"]
            )
        except Exception as e:
            print(f"⚠️ Embedding 下载警告: {e}")
    else:
        print(f"✅ Embedding Model 已存在: {config.EMBEDDING_MODEL_PATH}")

    # =========================================================
    # 3. 下载 BERT (MC-BERT)
    # =========================================================
    print(f"\n⬇️ Checking/Downloading BERT: {config.BERT_MODEL_ID}...")
    try:
        snapshot_download(
            repo_id=config.BERT_MODEL_ID,
            local_dir=config.BERT_MODEL_PATH,
            ignore_patterns=["*.h5", "*.ot", "*.msgpack"] # 关键修改：不下载 TF/Flax 版本
        )
        print(f"✅ BERT 下载成功")
    except Exception as e:
        print(f"❌ BERT 下载失败: {e}")

    # =========================================================
    # 4. [新增] 下载 spaCy 中文模型 (用于 Step 4 的动态窗口)
    # =========================================================
    print(f"\n⬇️ Checking spaCy model: zh_core_web_sm...")
    if not spacy.util.is_package("zh_core_web_sm"):
        print("   正在下载 spaCy 中文模型 (zh_core_web_sm)...")
        try:
            spacy.cli.download("zh_core_web_sm")
            print("✅ spaCy 模型下载成功！")
        except Exception as e:
            print(f"❌ spaCy 模型下载失败: {e}")
            print("   请尝试在终端手动运行: python -m spacy download zh_core_web_sm")
    else:
        print("✅ spaCy 模型 (zh_core_web_sm) 已存在，跳过下载。")

    print("\n🎉 所有模型检查/下载步骤结束！")

if __name__ == "__main__":
    download_all_models()