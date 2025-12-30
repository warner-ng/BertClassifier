"""
用预训练的大尺寸Bert模型（bert-large-uncased）微调IMDB数据集，并使用SwanLabCallback回调函数将结果上传到SwanLab。
IMDB数据集的1是positive，0是negative。
"""

import os
# 在导入torch之前设置环境变量，确保只使用指定的GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "7"

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
from swanlab.integration.transformers import SwanLabCallback
import swanlab


def predict(text, model, tokenizer, CLASS_NAME):
    inputs = tokenizer(text, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        predicted_class = torch.argmax(logits).item()

    print(f"Input Text: {text}")
    print(f"Predicted class: {int(predicted_class)} {CLASS_NAME[int(predicted_class)]}")
    return int(predicted_class)

# 加载IMDB数据集
dataset = load_dataset('imdb')

# 加载更大参数量的BERT tokenizer（核心修改：bert-large-uncased）
tokenizer = AutoTokenizer.from_pretrained('bert-large-uncased')

# 定义tokenize函数
def tokenize(batch):
    return tokenizer(batch['text'], padding=True, truncation=True)

# 对数据集进行tokenization
tokenized_datasets = dataset.map(tokenize, batched=True)

# 设置模型输入格式
tokenized_datasets = tokenized_datasets.rename_column("label", "labels")
tokenized_datasets.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])

# 加载更大参数量的BERT模型（核心修改：bert-large-uncased，与tokenizer名称一致）
model = AutoModelForSequenceClassification.from_pretrained(
    'bert-large-uncased',
    num_labels=2
)

# 启用梯度检查点以节省显存
model.gradient_checkpointing_enable()

# 设置训练参数（已做大模型显存适配优化）
training_args = TrainingArguments(
    output_dir='./results',
    eval_strategy='epoch',
    save_strategy='epoch',
    learning_rate=1e-5,  # 大模型适当降低学习率，提升训练稳定性
    per_device_train_batch_size=8,  # 增大批次大小，充分利用显存
    per_device_eval_batch_size=8,   # 同步增大评估批次大小
    logging_first_step=100,
    # 总的训练轮数（设置为大数字以持续训练，手动停止）
    num_train_epochs=10,  # 实际训练中手动 Ctrl+C 停止
    weight_decay=0.01,
    report_to="none",
    # 单卡训练
    gradient_accumulation_steps=2,  # 梯度累积步数
    fp16=True,  # 混合精度训练，大幅降低显存占用（仅GPU训练有效）
    dataloader_num_workers=2,  # 数据加载器worker数量
    gradient_checkpointing=True,  # 启用梯度检查点，用计算换显存
)

CLASS_NAME = {0: "negative", 1: "positive"}

# 设置swanlab回调函数
swanlab_callback = SwanLabCallback(project='BERT',
                                   experiment_name='BERT-LARGE-IMDB',
                                   config={'dataset': 'IMDB', "CLASS_NAME": CLASS_NAME})

# 定义Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets['train'],
    eval_dataset=tokenized_datasets['test'],
    callbacks=[swanlab_callback],
)

# 训练模型
trainer.train()

# 保存模型
model.save_pretrained('./sentiment_model')
tokenizer.save_pretrained('./sentiment_model')

# 测试模型
test_reviews = [
    "I absolutely loved this movie! The storyline was captivating and the acting was top-notch. A must-watch for everyone.",
    "This movie was a complete waste of time. The plot was predictable and the characters were poorly developed.",
    "An excellent film with a heartwarming story. The performances were outstanding, especially the lead actor.",
    "I found the movie to be quite boring. It dragged on and didn't really go anywhere. Not recommended.",
    "A masterpiece! The director did an amazing job bringing this story to life. The visuals were stunning.",
    "Terrible movie. The script was awful and the acting was even worse. I can't believe I sat through the whole thing.",
    "A delightful film with a perfect mix of humor and drama. The cast was great and the dialogue was witty.",
    "I was very disappointed with this movie. It had so much potential, but it just fell flat. The ending was particularly bad.",
    "One of the best movies I've seen this year. The story was original and the performances were incredibly moving.",
    "I didn't enjoy this movie at all. It was confusing and the pacing was off. Definitely not worth watching."
]

model.to('cpu')
text_list = []
for review in test_reviews:
    label = predict(review, model, tokenizer, CLASS_NAME)
    text_list.append(swanlab.Text(review, caption=f"{label}-{CLASS_NAME[label]}"))

if text_list:
    swanlab.log({"predict": text_list})

swanlab.finish()