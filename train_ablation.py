"""
用于BERT消融实验的训练脚本。
支持四种模式：
1. full: 完整的BERT微调 (默认)
2. scratch: 从零开始训练，不使用预训练权重
3. frozen: 冻结BERT的Transformer层，只训练分类器
4. unidirectional: 使用单向（GPT-style）注意力机制
"""

import argparse
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments, BertConfig
from swanlab.integration.huggingface import SwanLabCallback
import swanlab

def predict(text, model, tokenizer, CLASS_NAME):
    """对单个文本进行预测的函数"""
    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_class = torch.argmax(logits).item()

    print(f"Input Text: {text}")
    print(f"Predicted class: {int(predicted_class)} {CLASS_NAME[int(predicted_class)]}")
    return int(predicted_class)

def main():
    parser = argparse.ArgumentParser(description="BERT Ablation Study Training Script")
    parser.add_argument(
        '--ablation_mode',
        type=str,
        default='full',
        choices=['full', 'scratch', 'frozen', 'unidirectional'],
        help='Select the ablation mode to run.'
    )
    args = parser.parse_args()

    print(f"Running training in '{args.ablation_mode}' mode.")

    # --- 1. 数据集加载和预处理 ---
    dataset = load_dataset('imdb')
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')

    def tokenize(batch):
        return tokenizer(batch['text'], padding=True, truncation=True)

    tokenized_datasets = dataset.map(tokenize, batched=True)
    tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
    tokenized_datasets.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])

    # --- 2. 模型加载与配置 (根据消融模式) ---
    model_name = 'bert-base-uncased'
    
    if args.ablation_mode == 'full':
        # 完整模型: 直接加载预训练模型
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    elif args.ablation_mode == 'scratch':
        # 从零训练: 只加载配置，然后随机初始化模型
        config = BertConfig.from_pretrained(model_name, num_labels=2)
        model = AutoModelForSequenceClassification.from_config(config)

    elif args.ablation_mode == 'frozen':
        # 冻结层: 加载预训练模型，然后冻结bert部分的参数
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
        for param in model.bert.parameters():
            param.requires_grad = False
            
    elif args.ablation_mode == 'unidirectional':
        # 单向注意力: 加载配置，修改为类似解码器的模式，然后加载预训练权重
        # is_decoder=True 会让模型在内部创建和使用因果（单向）注意力掩码
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2, is_decoder=True)

    # --- 3. 训练参数和回调设置 ---
    training_args = TrainingArguments(
        output_dir=f'./results_{args.ablation_mode}',
        eval_strategy='epoch',
        save_strategy='no',  # 不保存中间检查点，节省空间
        learning_rate=2e-5,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        num_train_epochs=3,  # 消融实验固定3轮
        weight_decay=0.01,
        report_to="none",
    )

    CLASS_NAME = {0: "negative", 1: "positive"}
    
    # SwanLab 回调
    swanlab_callback = SwanLabCallback(
        project='BERT-Ablation',
        experiment_name=f'BERT-IMDB-{args.ablation_mode}',
        config={**training_args.to_dict(), 'ablation_mode': args.ablation_mode}
    )

    # --- 4. 定义Trainer并开始训练 ---
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_datasets['train'],
        eval_dataset=tokenized_datasets['test'],
        callbacks=[swanlab_callback],
    )

    trainer.train()

    # --- 5. 保存模型和Tokenizer ---
    output_model_dir = f'./sentiment_model_{args.ablation_mode}'
    model.save_pretrained(output_model_dir)
    tokenizer.save_pretrained(output_model_dir)
    print(f"Model for '{args.ablation_mode}' mode saved to {output_model_dir}")

    # --- 6. 推理部分 (与原脚本保持一致) ---
    test_reviews = [
        "I absolutely loved this movie! The storyline was captivating and the acting was top-notch.",
        "This movie was a complete waste of time. The plot was predictable and the characters were poorly developed.",
    ]

    model.to('cpu')
    text_list = []
    for review in test_reviews:
        label = predict(review, model, tokenizer, CLASS_NAME)
        text_list.append(swanlab.Text(review, caption=f"{label}-{CLASS_NAME[label]}"))

    if text_list:
        swanlab.log({"predict": text_list})

    swanlab.finish()

if __name__ == '__main__':
    main()
