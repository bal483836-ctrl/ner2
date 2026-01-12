import pandas as pd
import torch
import os
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer
from datasets import Dataset

# ================= 配置 =================
class Config:
    def __init__(self):
        self.BASE_DIR = "/root/autodl-tmp/MedNER_Project"
        # 🟢 修正：指向 Step 6 训练好的断言模型路径
        self.MODEL_PATH = os.path.join(self.BASE_DIR, "models", "bert_finetuned", "final")
        
        # 数据路径 (使用 Step 5 生成的原始数据，或最终训练数据)
        self.DATA_PATH = os.path.join(self.BASE_DIR, "outputs", "step5_assertion_results.csv")
        
        self.MAX_LEN = 128
        self.BATCH_SIZE = 16

config = Config()

def load_and_prepare_data(file_path):
    print(f"📖 正在加载数据: {file_path}")
    if not os.path.exists(file_path):
        print("❌ 数据文件不存在")
        return None
        
    df = pd.read_csv(file_path)
    
    # 1. 生成标签 (Label)
    if 'label' not in df.columns:
        if 'assertion' in df.columns:
            # 简单的关键词匹配逻辑，与训练时保持一致
            df['label'] = df['assertion'].apply(lambda x: 1 if any(k in str(x) for k in ['Present', 'Positive', 'Possible']) else 0)
        else:
            print("❌ 数据缺少 label/assertion 列")
            return None

    # 2. 生成输入文本 (Input Text)
    if 'input_text' not in df.columns:
        if 'entity' in df.columns and 'context' in df.columns:
             df['input_text'] = "实体: " + df['entity'].astype(str) + " [SEP] 语境: " + df['context'].astype(str)
        elif 'assertion' in df.columns: # 兜底
             df['input_text'] = df['assertion'].astype(str)
    
    # 清洗
    df = df[['input_text', 'label']].dropna()
    df['label'] = df['label'].astype(int)
    
    print(f"✅ 有效样本数: {len(df)}")
    print(f"   阴性(0): {len(df[df['label']==0])} | 阳性(1): {len(df[df['label']==1])}")
    
    return df

def evaluate():
    # 1. 加载模型
    print(f"\n🤖 正在加载模型: {config.MODEL_PATH}")
    if not os.path.exists(config.MODEL_PATH):
        print(f"❌ 模型路径不存在: {config.MODEL_PATH}")
        print("   请确认 Step 6 是否成功运行并保存了 'final' 文件夹。")
        return

    try:
        tokenizer = AutoTokenizer.from_pretrained(config.MODEL_PATH)
        model = AutoModelForSequenceClassification.from_pretrained(config.MODEL_PATH).to('cuda' if torch.cuda.is_available() else 'cpu')
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        return

    # 2. 准备测试数据
    # 这里我们加载全部数据，取 20% 作为测试集 (保持随机种子与训练时一致，确保测试集未被训练过)
    df = load_and_prepare_data(config.DATA_PATH)
    if df is None: return
    
    # 划分测试集
    from sklearn.model_selection import train_test_split
    _, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    print(f"📊 测试集大小: {len(test_df)}")
    
    test_dataset = Dataset.from_pandas(test_df)

    # 3. Tokenize
    def tokenize(batch):
        return tokenizer(batch["input_text"], padding="max_length", truncation=True, max_length=config.MAX_LEN)

    tokenized_test = test_dataset.map(tokenize, batched=True)
    
    # 4. 推理
    from transformers import TrainingArguments
    
    # 只需要一个简单的 Trainer 用于推理
    eval_args = TrainingArguments(
        output_dir="/tmp/eval",
        per_device_eval_batch_size=config.BATCH_SIZE,
    )
    
    trainer = Trainer(
        model=model,
        args=eval_args,
        tokenizer=tokenizer
    )
    
    print("🚀 开始推理...")
    predictions = trainer.predict(tokenized_test)
    
    # 获取预测结果
    preds = np.argmax(predictions.predictions, axis=-1)
    labels = predictions.label_ids

    # 5. 打印报告
    print("\n" + "="*50)
    print("🏆 断言分类 (Assertion Classification) 评估结果")
    print("="*50)
    
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average='macro')
    
    print(f"✅ Accuracy (准确率): {acc:.4f}")
    print(f"✅ Macro F1 (宏平均F1): {macro_f1:.4f}")
    print("\n详细分类报告:")
    print(classification_report(labels, preds, target_names=["阴性 (Absent)", "阳性 (Present/Possible)"]))
    
    print("\n混淆矩阵 (Confusion Matrix):")
    cm = confusion_matrix(labels, preds)
    print(f"TN: {cm[0][0]} | FP: {cm[0][1]}")
    print(f"FN: {cm[1][0]} | TP: {cm[1][1]}")

if __name__ == "__main__":
    evaluate()