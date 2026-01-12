import pandas as pd
import os
import re
import ast
import spacy
from tqdm import tqdm

# ================= 配置 =================
BASE_DIR = "/root/autodl-tmp/MedNER_Project"

# 输入：Step 3 结果
NER_OUTPUT_PATH = os.path.join(BASE_DIR, "outputs", "final_kg_expanded.csv")
# 输出：Step 4 结果
SAVE_PATH = os.path.join(BASE_DIR, "outputs", "step4_context_extracted.csv")

# 🟢 窗口策略配置
TARGET_WINDOW_SIZE = 256  # 目标窗口大小 (尽量凑够这么多字)
FORCE_EXPAND_LEN = 64     # 如果凑不够，强制向左右各扩展多少字

# 加载 spaCy 中文模型
try:
    print("🤖 正在加载 spaCy 中文模型...")
    # disable 不需要组件以加速
    nlp = spacy.load("zh_core_web_sm", disable=["ner", "textcat"])
    nlp.max_length = 3000000 
except Exception as e:
    print(f"❌ 加载 spaCy 失败: {e}")
    print("👉 请运行: python download_models.py 或 python -m spacy download zh_core_web_sm")
    exit(1)
# =======================================

def parse_entity_column(val):
    """解析实体列"""
    val = str(val).strip()
    if not val or val.lower() == 'nan': return []
    if val.startswith('[') and val.endswith(']'):
        try:
            parsed = ast.literal_eval(val)
            if isinstance(parsed, list): return [str(i).strip() for i in parsed if str(i).strip()]
        except: pass
    return [x.strip() for x in re.split(r'[,，、]\s*', val) if x.strip()]

def extract_hybrid_context(row):
    """
    🟢 混合窗口策略 (Hybrid Context Extraction)
    逻辑：
    1. 定位实体所在的句子。
    2. 以句子为单位向左右扩张，直到总长度接近 TARGET_WINDOW_SIZE (256)。
    3. 如果所有句子加起来还不够 256，则强制向原始文本左右各再抓取 FORCE_EXPAND_LEN (64) 个字符。
    """
    text = str(row['text'])
    target = str(row['target_word'])
    
    if not text or not target: return ""

    # 1. 使用 spaCy 处理文本，获取句子对象和字符偏移量
    doc = nlp(text)
    sentences = list(doc.sents) # 转为列表方便索引
    
    # 2. 定位实体所在的句子索引 (基于字符位置)
    # 先找到实体在原文的 char index
    start_char = text.find(target)
    if start_char == -1: 
        # 兜底：找不到实体，直接硬截取
        return text[:TARGET_WINDOW_SIZE]
    
    end_char = start_char + len(target)
    
    # 找到包含这个实体的句子
    target_sent_idx = -1
    for i, sent in enumerate(sentences):
        # 判断区间重叠：SentStart <= EntityStart < SentEnd
        if sent.start_char <= start_char and sent.end_char >= end_char:
            target_sent_idx = i
            break
            
    # 如果 spaCy 分词把实体切碎了导致找不到特定的包含句，
    # 就找包含实体起始位置的那个句子
    if target_sent_idx == -1:
        for i, sent in enumerate(sentences):
            if sent.start_char <= start_char < sent.end_char:
                target_sent_idx = i
                break
    
    # 再次兜底
    if target_sent_idx == -1:
        l = max(0, start_char - 128)
        r = min(len(text), end_char + 128)
        return text[l:r]

    # =========================================================
    # 3. 🟢 阶段一：句子级扩张 (凑够 256)
    # =========================================================
    
    # 初始化当前窗口的 句子索引范围
    curr_sent_start = target_sent_idx
    curr_sent_end = target_sent_idx # 包含
    
    # 计算当前字符长度
    def get_len(s_idx, e_idx):
        # 字符级长度 = 最后一个句子的结束位 - 第一个句子的开始位
        return sentences[e_idx].end_char - sentences[s_idx].start_char

    current_len = get_len(curr_sent_start, curr_sent_end)
    
    # 双指针向外扩张
    while current_len < TARGET_WINDOW_SIZE:
        can_expand_left = (curr_sent_start > 0)
        can_expand_right = (curr_sent_end < len(sentences) - 1)
        
        if not can_expand_left and not can_expand_right:
            break # 没句子可加了
            
        # 简单策略：左右轮流加，或者看哪边更需要
        # 这里采用轮流加，优先加前文 (Context bias)
        if can_expand_left:
            curr_sent_start -= 1
        
        if can_expand_right:
            # 检查加了左边后是否够了，不够再加右边
            if get_len(curr_sent_start, curr_sent_end) < TARGET_WINDOW_SIZE:
                curr_sent_end += 1
                
        # 更新长度
        current_len = get_len(curr_sent_start, curr_sent_end)

    # 获取当前基于句子的窗口的 字符级索引
    final_window_start = sentences[curr_sent_start].start_char
    final_window_end = sentences[curr_sent_end].end_char

    # =========================================================
    # 4. 🟢 阶段二：强制扩展 (如果不够 256，再扩 64)
    # =========================================================
    
    if (final_window_end - final_window_start) < TARGET_WINDOW_SIZE:
        # 向左强制扩展
        final_window_start = max(0, final_window_start - FORCE_EXPAND_LEN)
        # 向右强制扩展
        final_window_end = min(len(text), final_window_end + FORCE_EXPAND_LEN)

    # 5. 最终截取
    context = text[final_window_start : final_window_end]
    
    # 去除首尾空白
    return context.strip()

def run_extraction():
    print(f"📖 正在读取 Step 3 结果: {NER_OUTPUT_PATH}")
    
    input_path = NER_OUTPUT_PATH
    if not os.path.exists(input_path):
        fallback_path = os.path.join(BASE_DIR, "outputs", "step2_ner_filtered.csv")
        if os.path.exists(fallback_path):
            print(f"⚠️ Step 3 缺失，使用: {fallback_path}")
            input_path = fallback_path
        else:
            print("❌ 找不到输入文件")
            return

    df = pd.read_csv(input_path)
    
    col_map = {'original_text': 'text', 'sentence': 'text', 'context': 'text',
               'filtered_entities': 'target_word', 'entity': 'target_word', 'entities': 'target_word'}
    df.rename(columns=col_map, inplace=True)

    print("⚙️ 正在拆分实体列表...")
    df['target_word_list'] = df['target_word'].apply(parse_entity_column)
    df = df.explode('target_word_list')
    df['target_word'] = df['target_word_list']
    df = df.dropna(subset=['target_word', 'text'])
    df = df[df['target_word'] != '']

    # 🟢 应用混合窗口抽取
    tqdm.pandas(desc="🚀 混合窗口抽取 (Target 256 + Expand 64)")
    df['context'] = df.progress_apply(extract_hybrid_context, axis=1)

    df = df[df['context'].str.strip() != '']
    
    # 保存结果
    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)
    cols_to_keep = ['target_word', 'context', 'text']
    if 'kg_knowledge' in df.columns: cols_to_keep.append('kg_knowledge')
    
    df_final = df[cols_to_keep].drop_duplicates()
    df_final.to_csv(SAVE_PATH, index=False, encoding='utf-8-sig')

    print(f"\n✅ 处理完成！")
    print(f"📂 结果保存: {SAVE_PATH}")
    if len(df_final) > 0:
        print("\n👀 效果预览:")
        print("-" * 50)
        for i in range(min(3, len(df_final))):
            sample = df_final.iloc[i]
            print(f"🎯 [实体]: {sample['target_word']}")
            print(f"📄 [原文长度]: {len(str(sample['text']))}")
            print(f"🔍 [最终窗口长度]: {len(sample['context'])}")
            print(f"📝 [内容]: {sample['context'][:100]}...") # 只打印前100字预览
            print("-" * 50)

if __name__ == "__main__":
    run_extraction()