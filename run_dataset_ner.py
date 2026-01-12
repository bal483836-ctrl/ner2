import json
import os
import pandas as pd
from tqdm import tqdm
import config
from helper_functions import load_qwen_model, get_qwen_response
import logging

# 配置日志
logging.basicConfig(
    filename=os.path.join(config.OUTPUT_DIR, 'extraction_log.txt'),
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def load_data_robust(file_path):
    """
    生产级鲁棒数据加载函数：
    1. 优先尝试标准 JSON 列表格式加载。
    2. 若失败，自动降级为 JSON Lines (逐行) 模式。
    3. 能够跳过损坏的行并记录日志。
    """
    print(f"正在读取数据文件: {file_path}")
    data = []
    
    # 模式 1: 尝试一次性读取 (标准 List[Dict])
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = json.load(f)
            if isinstance(content, list):
                data = content
            else:
                data = [content] # 单个对象的情况
        print(f"✅ 成功以标准 JSON 列表格式加载 {len(data)} 条数据。")
        return data
    except json.JSONDecodeError:
        print("⚠️ 标准读取失败，检测为 JSON Lines 或非标准格式，尝试逐行修复读取...")
    except Exception as e:
        print(f"❌ 文件读取发生未知错误: {e}")
        return []

    # 模式 2: 逐行读取 (JSON Lines) - 容错模式
    valid_count = 0
    error_count = 0
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f):
                line = line.strip()
                if not line: continue
                try:
                    # 尝试解析每一行
                    item = json.loads(line)
                    data.append(item)
                    valid_count += 1
                except json.JSONDecodeError:
                    # 尝试去除行尾逗号 (针对伪列表格式)
                    try:
                        if line.endswith(','):
                            item = json.loads(line[:-1])
                            data.append(item)
                            valid_count += 1
                        else:
                            raise ValueError("无法修复")
                    except:
                        error_count += 1
                        logging.warning(f"行 {line_num+1} 解析失败，已跳过: {line[:50]}...")
    except Exception as e:
        print(f"❌ 逐行读取过程中发生致命错误: {e}")
    
    print(f"✅ 逐行加载完成: 成功 {valid_count} 条，失败 {error_count} 条。")
    return data

def main():
    print("=== [Step 1] CMEEE 实体抽取 (生产环境版) ===")

    # 1. 路径检查
    if not os.path.exists(config.CMEEE_FILE):
        print(f"❌ 错误：找不到数据文件 {config.CMEEE_FILE}")
        print(f"请将 cmeee.json 上传至 {config.DATA_DIR}")
        return

    # 2. 鲁棒加载数据
    data = load_data_robust(config.CMEEE_FILE)
    if not data:
        print("❌ 数据加载失败或数据为空，程序终止。")
        return

    # 转换为 DataFrame
    df = pd.DataFrame(data)
    print(f"准备处理数据量: {len(df)}")

    # 3. 加载模型
    try:
        model, tokenizer = load_qwen_model()
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

    results = []
    
    # 4. 批量处理
    for index, row in tqdm(df.iterrows(), total=len(df), desc="实体抽取中"):
        # 兼容性处理：CMEEE 有时用 'text' 有时用 'sentence'
        text = row.get('text', '') or row.get('sentence', '')
        
        # 如果文本过短，通常没有提取价值，跳过以节省时间
        if not text or len(str(text)) < 2:
            results.append({
                "original_text": text,
                "raw_ner_output": ""
            })
            continue

        # 生产级 Prompt：强调准确性和格式控制
        prompt = f"""任务：从中文临床文本中提取【医疗实体】。
实体类别包括：疾病、症状、药物、手术、身体部位、诊疗手段、检查项目。

要求：
1. 仅输出实体名称。
2. 多个实体用英文逗号 ',' 分隔。
3. 如果没有相关实体，直接输出“无”。
4. 严禁输出任何解释、无关文字或标点符号。

文本：{text}
实体："""

        try:
            # 调用推理
            res = get_qwen_response(model, tokenizer, prompt)
            
            # 后处理清洗
            res = res.replace("。", "").replace("，", ",").strip()
            if "无" in res and len(res) < 5:
                res = ""
            
            results.append({
                "original_text": text,
                "raw_ner_output": res
            })
        except Exception as e:
            logging.error(f"索引 {index} 处理出错: {e}")
            # 即使出错也保留原始文本，确保行数对应
            results.append({
                "original_text": text,
                "raw_ner_output": ""
            })

    # 5. 安全保存结果
    try:
        out_path = os.path.join(config.OUTPUT_DIR, "step1_ner_raw_output.csv")
        # 使用 utf-8-sig 防止 Excel 打开中文乱码
        pd.DataFrame(results).to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f"✅ 抽取任务完成！结果已保存至: {out_path}")
        print(f"日志已保存至: {os.path.join(config.OUTPUT_DIR, 'extraction_log.txt')}")
    except Exception as e:
        print(f"❌ 结果保存失败: {e}")

if __name__ == "__main__":
    main()