import argparse
import pandas as pd
import torch
import numpy as np
import gc
import os
from torch import nn
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    AutoModelForCausalLM,
    Trainer, 
    TrainingArguments,
    DataCollatorWithPadding
)
from datasets import Dataset

# ==========================================
# 🟢 全局配置
# ==========================================
# Qwen 模型路径 (用于数据增强 + 重新断言校验)
QWEN_MODEL_PATH = "/root/autodl-tmp/MedNER_Project/models/Qwen2.5-7B-Instruct"
# RoBERTa 模型路径 (用于最终训练)
ROBERTA_MODEL_PATH = "/root/autodl-tmp/MedNER_Project/models/chinese-roberta-wwm-ext"

# 定义中间文件存储路径
TEMP_AUG_FILE = "outputs/temp_aug_data.csv"
FINAL_TRAIN_FILE = "outputs/final_train_data.csv"

parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, default=ROBERTA_MODEL_PATH)
parser.add_argument("--input_file", type=str, default="outputs/step5_assertion_results.csv")
parser.add_argument("--output_dir", type=str, default="models/bert_finetuned")
parser.add_argument("--epochs", type=int, default=3)
parser.add_argument("--batch_size", type=int, default=16)
args = parser.parse_args()

# ==========================================
# 1. LLM 增强 + 重新断言校验
# ==========================================
def generate_and_save_to_disk(minority_df, target_count, output_path):
    print(f"\n🤖 [LLM] 正在加载 Qwen 模型...")
    print(f"🎯 目标生成数量: {target_count} (已开启重新断言校验)")
    
    if os.path.exists(output_path):
        os.remove(output_path)

    try:
        tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_PATH, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            QWEN_MODEL_PATH, 
            device_map="auto", 
            torch_dtype="auto", 
            trust_remote_code=True
        )
        model.eval()
    except Exception as e:
        print(f"❌ 加载 Qwen 失败: {e}\n⚠️ 降级方案：使用随机过采样直接写入文件。")
        aug_data = minority_df.sample(n=target_count, replace=True, random_state=42)
        aug_data.to_csv(output_path, index=False, encoding='utf-8-sig')
        return

    # --- Prompt 模板 ---
    # 1. 改写 Prompt
    rewrite_template = """你是一个医疗记录员。请改写下面的医疗文本，保持原意不变（即患者依然存在该症状/疾病），但使用不同的措辞或句式。
原始文本：{context}
改写后的文本（仅输出一句话，不要包含其他解释）："""

    # 2. 校验 Prompt (重新断言)
    verify_template = """请判断以下医疗文本中，患者是否存在某种症状或疾病。
文本：{text}
如果患者**存在**或**可能存在**该症状/疾病，请输出 "Positive"。
如果患者**没有**、**否认**或**排除**该症状/疾病，请输出 "Negative"。
仅输出 "Positive" 或 "Negative"，不要输出其他内容。
回答："""

    # 为了保证经过筛选后数量足够，我们稍微多采样一点 (例如 1.5 倍)，因为有些生成的可能会校验失败
    oversample_factor = 1.5 
    sample_pool_size = int(target_count * oversample_factor)
    source_samples = minority_df.sample(n=sample_pool_size, replace=True, random_state=42)
    
    print(f"💾 数据将实时写入: {output_path}")
    print("🤖 [LLM] 开始流式生成与校验...")

    batch_buffer = []
    FLUSH_THRESHOLD = 32
    valid_count = 0  # 记录通过校验的数量

    pbar = tqdm(total=target_count) # 进度条以目标数量为准

    for _, row in source_samples.iterrows():
        # 如果已经生成够了，提前退出
        if valid_count >= target_count:
            break

        try:
            # === 解析输入 ===
            parts = row['input_text'].split("[SEP] 语境:")
            entity_part = parts[0].strip()
            context_part = parts[1].strip() if len(parts) > 1 else ""
            
            if not context_part:
                continue

            # === 步骤 1: 生成改写文本 ===
            messages_rewrite = [
                {"role": "system", "content": "You are a helpful medical assistant."},
                {"role": "user", "content": rewrite_template.format(context=context_part)}
            ]
            text_rewrite = tokenizer.apply_chat_template(messages_rewrite, tokenize=False, add_generation_prompt=True)
            inputs_rewrite = tokenizer([text_rewrite], return_tensors="pt").to(model.device)

            with torch.no_grad():
                gen_ids = model.generate(**inputs_rewrite, max_new_tokens=128, do_sample=True, temperature=0.7)
            
            gen_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs_rewrite.input_ids, gen_ids)]
            new_context = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()

            # === 步骤 2: 重新断言校验 (Re-Assertion) ===
            messages_verify = [
                {"role": "user", "content": verify_template.format(text=new_context)}
            ]
            text_verify = tokenizer.apply_chat_template(messages_verify, tokenize=False, add_generation_prompt=True)
            inputs_verify = tokenizer([text_verify], return_tensors="pt").to(model.device)

            with torch.no_grad():
                verify_ids = model.generate(**inputs_verify, max_new_tokens=10, do_sample=False) # 校验不需要随机性
            
            verify_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs_verify.input_ids, verify_ids)]
            verify_result = tokenizer.batch_decode(verify_ids, skip_special_tokens=True)[0].strip().lower()

            # === 步骤 3: 判定逻辑 ===
            original_label = row['label'] # 1 (阳性) 或 0 (阴性)
            is_valid = False

            if original_label == 1: # 原文是阳性
                if "positive" in verify_result:
                    is_valid = True
            elif original_label == 0: # 原文是阴性
                if "negative" in verify_result:
                    is_valid = True
            
            # 只有校验通过才保存
            if is_valid:
                new_input_text = f"{entity_part} [SEP] 语境: {new_context}"
                new_row = row.copy()
                new_row['input_text'] = new_input_text
                batch_buffer.append(new_row)
                valid_count += 1
                pbar.update(1)
            # else:
            #     print(f"⚠️ 校验失败 (Drop): 原标签 {original_label} vs 预测 {verify_result}")

        except Exception as e:
            # print(f"Error processing row: {e}")
            continue

        # === 写入磁盘 ===
        if len(batch_buffer) >= FLUSH_THRESHOLD:
            df_chunk = pd.DataFrame(batch_buffer)
            header = not os.path.exists(output_path)
            df_chunk.to_csv(output_path, mode='a', header=header, index=False, encoding='utf-8-sig')
            batch_buffer = []

    pbar.close()

    # 写入剩余 buffer
    if batch_buffer:
        df_chunk = pd.DataFrame(batch_buffer)
        header = not os.path.exists(output_path)
        df_chunk.to_csv(output_path, mode='a', header=header, index=False, encoding='utf-8-sig')

    print(f"✅ 生成完成。目标: {target_count}, 实际有效生成: {valid_count}")
    print("🧹 [System] 释放 Qwen 模型显存...")
    del model
    del tokenizer
    torch.cuda.empty_cache()
    gc.collect()

# ==========================================
# 2. 数据准备流程
# ==========================================

if os.path.exists(FINAL_TRAIN_FILE):
    print(f"\n✅ 检测到已存在的最终训练数据: {FINAL_TRAIN_FILE}")
    print("🚀 跳过数据增强步骤，直接加载数据进行训练...")
else:
    print(f"📂 读取原始文件: {args.input_file}")
    if not os.path.exists(args.input_file):
        print("❌ 文件不存在")
        exit(1)

    df = pd.read_csv(args.input_file)

    # 标签处理
    if 'label' not in df.columns:
        if 'assertion' in df.columns:
            df['label'] = df['assertion'].apply(lambda x: 1 if any(k in str(x) for k in ['Present', 'Positive', 'Possible']) else 0)
        else:
            print("❌ 缺少 label 列"); exit(1)

    # 文本构建
    if 'input_text' not in df.columns:
        if 'entity' in df.columns and 'context' in df.columns:
             df['input_text'] = "实体: " + df['entity'].astype(str) + " [SEP] 语境: " + df['context'].astype(str)
        else:
             df['input_text'] = df['assertion'].astype(str)

    df = df[['input_text', 'label']].dropna()
    df['label'] = df['label'].astype(int)

    count_0 = len(df[df['label'] == 0])
    count_1 = len(df[df['label'] == 1])
    print(f"\n📊 原始分布 -> 阴性(0): {count_0} | 阳性(1): {count_1}")

    # 确定少样本类别
    if count_0 > count_1:
        major_df, minor_df = df[df['label'] == 0], df[df['label'] == 1]
        minor_count = count_1
    else:
        major_df, minor_df = df[df['label'] == 1], df[df['label'] == 0]
        minor_count = count_0

    ratio = len(major_df) / len(minor_df) if len(minor_df) > 0 else 0
    print(f"⚖️ 当前比例: {ratio:.2f}")

    # 🟢 修改点：增强逻辑修改 (允许最大 5 倍)
    # 我们希望平衡数据，或者至少补充到原来的 5 倍
    MAX_MULTIPLIER = 5.0 
    
    # 逻辑：如果比例失衡，且需要增强
    if ratio > 1.2: # 稍微失衡就开始增强
        print(f"⚠️ 触发 LLM 数据增强！(目标: 补充至少 {MAX_MULTIPLIER} 倍于少样本的数量)")
        
        # 计算需要生成的数量
        # 目标总数 = min(多数类数量, 少样本类 * 5)
        # 这样既能尝试平衡，又限制了倍数
        target_total_minority = min(len(major_df), int(minor_count * MAX_MULTIPLIER))
        target_aug_count = target_total_minority - minor_count
        
        # 兜底：至少生成 1 条
        target_aug_count = max(target_aug_count, 1)
        
        print(f"🎯 计划生成新样本数: {target_aug_count}")
        
        if os.path.exists(QWEN_MODEL_PATH):
            generate_and_save_to_disk(minor_df, target_aug_count, TEMP_AUG_FILE)
        else:
            print("⚠️ 未找到 Qwen 模型，使用随机过采样并保存。")
            aug_df = minor_df.sample(n=target_aug_count, replace=True, random_state=42)
            aug_df.to_csv(TEMP_AUG_FILE, index=False, encoding='utf-8-sig')
        
        if os.path.exists(TEMP_AUG_FILE):
            print(f"📖 读取增强数据: {TEMP_AUG_FILE}")
            aug_df_loaded = pd.read_csv(TEMP_AUG_FILE)
            final_df = pd.concat([df, aug_df_loaded])
        else:
            final_df = df
    else:
        print("✅ 比例良好，无需增强。")
        final_df = df

    print(f"💾 保存最终训练集至: {FINAL_TRAIN_FILE}")
    final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
    final_df.to_csv(FINAL_TRAIN_FILE, index=False, encoding='utf-8-sig')
    
    del df, major_df, minor_df, final_df
    gc.collect()

# ==========================================
# 3. 重新加载数据进行训练
# ==========================================
print(f"\n📂 加载训练数据: {FINAL_TRAIN_FILE}")
train_data_df = pd.read_csv(FINAL_TRAIN_FILE)

print(f"📈 最终训练集分布 -> 阴性: {len(train_data_df[train_data_df['label']==0])} | 阳性: {len(train_data_df[train_data_df['label']==1])}")

classes = np.unique(train_data_df['label'])
weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_data_df['label'])
class_weights_list = weights.tolist()
print(f"⚖️ 最终 Loss 权重: {class_weights_list}")

train_df, val_df = train_test_split(train_data_df, test_size=0.2, random_state=42, stratify=train_data_df['label'])
train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)

print("\n🚀 正在加载 BERT 分类器...")
model_path_to_use = args.model_name
if not os.path.exists(model_path_to_use):
    print(f"⚠️ 路径 {model_path_to_use} 不存在，尝试使用 hardcoded 本地路径: {ROBERTA_MODEL_PATH}")
    model_path_to_use = ROBERTA_MODEL_PATH

tokenizer = AutoTokenizer.from_pretrained(model_path_to_use)

def tokenize(batch):
    return tokenizer(batch["input_text"], padding="max_length", truncation=True, max_length=128)

tokenized_train = train_dataset.map(tokenize, batched=True)
tokenized_val = val_dataset.map(tokenize, batched=True)

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1_macro": f1_score(labels, predictions, average='macro')
    }

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        device = logits.device
        weight_tensor = torch.tensor(class_weights_list).float().to(device)
        loss_fct = nn.CrossEntropyLoss(weight=weight_tensor)
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss

model = AutoModelForSequenceClassification.from_pretrained(model_path_to_use, num_labels=2)
model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))

training_args = TrainingArguments(
    output_dir=args.output_dir,
    num_train_epochs=args.epochs,
    per_device_train_batch_size=args.batch_size,
    per_device_eval_batch_size=args.batch_size,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    logging_steps=50,
    learning_rate=2e-5,
    save_total_limit=2
)

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics
)

print("💪 开始训练...")
trainer.train()
trainer.save_model(os.path.join(args.output_dir, "final"))
tokenizer.save_pretrained(os.path.join(args.output_dir, "final"))
print("🎉 流程全部完成！")