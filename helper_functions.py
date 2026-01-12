import torch
import numpy as np
import os
import logging
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModel
import config

# 设置日志格式
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def load_qwen_model():
    """加载 Qwen2.5 大语言模型"""
    model_path = config.LLM_MODEL_PATH
    if not os.path.exists(model_path):
        logging.info(f"本地模型 {model_path} 未找到，尝试使用 HF ID: {config.LLM_MODEL_ID}")
        model_path = config.LLM_MODEL_ID
    
    logging.info(f"Loading Qwen from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    
    # 自动选择精度
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        device_map="auto",
        torch_dtype=dtype,
        trust_remote_code=True
    )
    return model, tokenizer

def load_embedding_model():
    """加载 Embedding 模型 (BGE) 用于相似度计算"""
    # 注意：这里加载的是 EMBEDDING_MODEL_PATH (BGE) 而不是 BERT
    model_path = config.EMBEDDING_MODEL_PATH
    if not os.path.exists(model_path):
        logging.info(f"本地模型 {model_path} 未找到，尝试使用 HF ID: {config.EMBEDDING_MODEL_ID}")
        model_path = config.EMBEDDING_MODEL_ID

    logging.info(f"Loading Embedding Model (BGE) from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(model_path).to(config.DEVICE)
    model.eval()
    return model, tokenizer

def get_qwen_response(model, tokenizer, content, system_prompt="你是一名资深的临床医生。"):
    """Qwen 推理封装"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": content}
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=512,
            temperature=0.1,  
            top_p=0.9,
            do_sample=False   
        )
    
    generated_ids = [output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    return response.strip()

def get_embeddings(text_list, model, tokenizer, batch_size=64):
    """批量计算文本向量 (BGE使用CLS Token表示)"""
    all_embeddings = []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i:i + batch_size]
        encoded_input = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt').to(config.DEVICE)
        
        with torch.no_grad():
            model_output = model(**encoded_input)
            # BGE 使用 CLS token 作为句向量
            sentence_embeddings = model_output.last_hidden_state[:, 0, :]
            # L2 归一化
            sentence_embeddings = torch.nn.functional.normalize(sentence_embeddings, p=2, dim=1)
            all_embeddings.append(sentence_embeddings.cpu().numpy())
            
    if all_embeddings:
        return np.concatenate(all_embeddings, axis=0)
    else:
        return np.array([])