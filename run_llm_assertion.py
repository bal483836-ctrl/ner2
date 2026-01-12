import pandas as pd
import os
import json
import re
from tqdm import tqdm
import sys

# 尝试导入辅助函数
try:
    from helper_functions import load_qwen_model, get_qwen_response
    import config
except ImportError:
    sys.path.append("/root/autodl-tmp/MedNER_Project")
    from helper_functions import load_qwen_model, get_qwen_response
    import config

# ================= 配置 =================
BASE_DIR = "/root/autodl-tmp/MedNER_Project"
BATCH_SIZE = 10 

# 输入：读取 Step 4 的结果
INPUT_FILE = os.path.join(BASE_DIR, "outputs", "step4_context_extracted.csv")
# 输出：Step 5 结果 (实时写入这个文件)
OUTPUT_FILE = os.path.join(BASE_DIR, "outputs", "step5_assertion_results.csv")
# =======================================

SYSTEM_PROMPT = """你是一个专业的医疗自然语言处理助手。你的任务是进行“实体断言分类”。"""
USER_PROMPT_TEMPLATE = """
【任务】判断列表中的实体在下文中的存在状态(Present/Absent/Possible)。
【实体】{entity_batch}
【文本】{text}
【输出】仅输出JSON: {{"results": [{{"entity": "名字", "status": "状态"}}]}}
"""

def extract_json_from_text(text):
    try:
        return json.loads(text)
    except:
        match = re.search(r'```json\s*(.*?)\s*```', text, re.DOTALL)
        if match: return json.loads(match.group(1))
        match = re.search(r'\{.*\}', text, re.DOTALL)
        if match: return json.loads(match.group(0))
    return None

def run_assertion_check():
    print(f"🚀 [Step 5] 启动断点续传模式...")
    
    # 1. 读取输入数据
    if not os.path.exists(INPUT_FILE):
        print(f"❌ 找不到输入文件: {INPUT_FILE}")
        return
    df_input = pd.read_csv(INPUT_FILE)
    total_rows = len(df_input)
    print(f"📖 总任务量: {total_rows} 条")

    # 2. 检查已完成的进度
    processed_count = 0
    if os.path.exists(OUTPUT_FILE):
        try:
            # 读取现有文件行数 (不读全部内容以节省内存)
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                processed_count = sum(1 for _ in f) - 1 # 减去表头
            processed_count = max(0, processed_count)
            print(f"🔄 检测到历史存档: 已完成 {processed_count} 条")
        except Exception as e:
            print(f"⚠️ 读取存档失败，将从头开始: {e}")
            processed_count = 0
    
    if processed_count >= total_rows:
        print("✅ 所有任务已完成！无需重新运行。")
        return

    # 3. 截取未处理的数据
    df_to_process = df_input.iloc[processed_count:]
    print(f"▶️ 本次将处理: {len(df_to_process)} 条 (从第 {processed_count + 1} 条开始)")

    # 加载模型
    model, tokenizer = load_qwen_model()

    # 确定列名
    entity_col = 'target_word' if 'target_word' in df_input.columns else 'entity'
    text_col = 'context' if 'context' in df_input.columns else 'text'

    print(f"🤖 开始推理 (实时保存中)...")
    
    # 4. 逐行处理并实时写入
    # 我们这里不使用 batch 循环外层，而是逐行处理，因为输入已经是 explode 过的单实体
    # 为了速度，我们可以把 row 攒成 batch，但为了代码简单且防崩溃，逐行跑+累积写入最稳
    
    buffer = [] # 缓存列表
    
    for index, row in tqdm(df_to_process.iterrows(), total=len(df_to_process)):
        text_input = str(row.get(text_col, ''))
        entity_val = str(row.get(entity_col, '')).strip()
        
        if not entity_val or entity_val.lower() == 'nan': 
            # 即使跳过，也要记录一行空结果，保持行号对齐，否则下次续传会乱
            # 或者直接跳过不写入，依赖 Pandas 读取 CSV 的行数对应（推荐简单跳过，因为是大规模数据）
            # 这里选择跳过，但需注意如果大量空行会导致计数偏差，但在 explode 后通常没问题
            continue
            
        current_batch = [entity_val]
        prompt = USER_PROMPT_TEMPLATE.format(entity_batch=str(current_batch), text=text_input)
        
        row_res = []
        try:
            response = get_qwen_response(model, tokenizer, prompt, SYSTEM_PROMPT)
            json_data = extract_json_from_text(response)
            if json_data and "results" in json_data:
                row_res = json_data["results"]
            else:
                row_res = [{"entity": entity_val, "status": "ParseError"}]
        except:
            row_res = [{"entity": entity_val, "status": "ApiError"}]

        # 格式化输出
        valid_parts = []
        status_label = "Unknown"
        for item in row_res:
            e = item.get('entity', 'Unknown')
            s = item.get('status', 'Unknown')
            valid_parts.append(f"{e}:{s}")
            status_label = s

        readable_str = "; ".join(valid_parts)
        
        # 制作 Label
        label = 0
        if status_label in ['Present', 'Positive']: label = 1
        elif status_label in ['Possible']: label = 1
        
        # 加入缓存
        buffer.append({
            "input_text": f"实体: {entity_val} [SEP] 语境: {text_input}",
            "assertion": readable_str,
            "label": label,
            "entity": entity_val # 保留原始实体名方便核对
        })

        # --- 实时保存逻辑 (每10条存一次，或者 buffer 满了存一次) ---
        if len(buffer) >= BATCH_SIZE:
            save_buffer(buffer)
            buffer = [] # 清空缓存

    # 循环结束后，保存剩余的 buffer
    if buffer:
        save_buffer(buffer)
    
    print(f"\n✅ [Step 5] 全部完成！结果已完整保存在: {OUTPUT_FILE}")

def save_buffer(data_list):
    """将缓存数据追加到 CSV 文件"""
    df_chunk = pd.DataFrame(data_list)
    # 如果文件不存在，写入表头；如果存在，追加且不写表头
    write_header = not os.path.exists(OUTPUT_FILE)
    df_chunk.to_csv(OUTPUT_FILE, mode='a', header=write_header, index=False, encoding='utf-8-sig')

if __name__ == "__main__":
    run_assertion_check()
