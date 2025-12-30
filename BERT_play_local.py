"""
用加载的Bert模型在本地测试IMDB情感分析。
IMDB数据集的1是positive，0是negative。
此脚本不依赖SwanLab。
"""

import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import confusion_matrix
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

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

# 解析命令行参数
parser = argparse.ArgumentParser(description="BERT 情感分析推理脚本（本地版）")
parser.add_argument('--model_path', type=str, default='./sentiment_model_standard',
                    help='模型路径，例如：./sentiment_model_standard, ./sentiment_model_large, ./sentiment_model_scratch')
args = parser.parse_args()

print(f"正在加载模型: {args.model_path}")

# 加载保存的tokenizer和model
tokenizer = AutoTokenizer.from_pretrained(args.model_path)
model = AutoModelForSequenceClassification.from_pretrained(args.model_path)

CLASS_NAME = {0: "negative", 1: "positive"}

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
    "I didn't enjoy this movie at all. It was confusing and the pacing was off. Definitely not worth watching.",
    "Fantastic movie with great twists and turns. Highly engaging!",
    "The acting was superb, and the plot kept me on the edge of my seat.",
    "A beautiful story of love and redemption. Loved it!",
    "Incredible visuals and soundtrack. A cinematic gem.",
    "Hilarious comedy that had me laughing throughout.",
    "Boring and unoriginal. Don't waste your time.",
    "Poor directing and weak storyline. Very disappointing.",
    "The characters were flat and uninteresting.",
    "Overhyped movie that didn't live up to expectations.",
    "Confusing plot with no real resolution.",
    "This film is a true work of art. Every scene was perfectly crafted.",
    "Absolute rubbish. I regret watching this.",
    "Inspiring and uplifting. A feel-good movie for all ages.",
    "The worst movie I've ever seen. Complete disaster.",
    "Brilliant direction and amazing performances.",
    "Mediocre at best. Nothing special here.",
    "A thrilling adventure that kept me hooked from start to finish.",
    "Dull and lifeless. No energy in the story.",
    "Heartwarming and touching. Brought tears to my eyes.",
    "Pathetic attempt at storytelling. Avoid at all costs.",
    "Epic scale and stunning effects. A visual feast.",
    "Lame jokes and poor execution. Not funny at all.",
    "Profound and thought-provoking. Makes you think.",
    "Shallow and superficial. No depth whatsoever.",
    "Exhilarating action sequences. Non-stop excitement.",
    "Slow-paced and tedious. Fell asleep halfway.",
    "Charming characters and clever dialogue.",
    "Ridiculous plot holes. Made no sense.",
    "A cinematic triumph. Deserves all the awards.",
    "Utterly forgettable. Waste of time and money.",
    "Magical and enchanting. Perfect family entertainment.",
    "Horrendous acting. Couldn't take it seriously.",
    "Intense and gripping thriller. Edge-of-your-seat stuff.",
    "Bland and uninspired. Lacked creativity.",
    "Beautiful cinematography and score. A sensory delight.",
    "Annoying characters and forced humor.",
    "Emotional rollercoaster. Laughed and cried.",
    "Pointless and meandering plot.",
    "Outstanding ensemble cast. Chemistry was perfect.",
    "Cheap production values. Looked amateurish.",
    "Innovative storytelling. Fresh and original.",
    "Cliché-ridden and predictable.",
    "Powerful message about humanity.",
    "Silly and nonsensical. Not worth watching.",
    "Breathtaking locations and sets.",
    "Terrible special effects. Looked fake.",
    "Witty and intelligent script.",
    "Dumb and juvenile humor.",
    "A modern classic. Timeless appeal.",
    "Outdated and irrelevant. Didn't age well.",
    "Electrifying performances from the leads.",
    "Wooden acting and stiff delivery.",
    "Suspenseful and mysterious. Kept me guessing.",
    "Obvious twists. Saw it coming a mile away.",
    "Joyful and uplifting experience.",
    "Depressing and bleak without purpose.",
    "Masterful editing and pacing.",
    "Choppy and disjointed narrative.",
    "Iconic moments that will be remembered.",
    "Forgettable scenes. Nothing stood out.",
    "Passionate and romantic tale.",
    "Cold and unemotional characters.",
    "Adventurous spirit. Fun for all.",
    "Monotonous and repetitive.",
    "Poignant and moving drama.",
    "Overacted and melodramatic.",
    "Spectacular action. Adrenaline rush.",
    "Lacking in excitement. Too tame.",
    "Clever twists that surprised me.",
    "Predictable from beginning to end.",
    "Gorgeous animation and design.",
    "Ugly visuals. Poor quality.",
    "Inspirational true story adaptation.",
    "Fictional nonsense. Not believable.",
    "Hilarious satire. Spot on.",
    "Unfunny attempts at comedy.",
    "Deep and philosophical themes.",
    "Superficial treatment of ideas.",
    "Thrilling chase scenes.",
    "Slow and dragging pursuits.",
    "Memorable quotes and dialogues.",
    "Forgettable lines. Nothing quotable.",
    "Epic journey of self-discovery.",
    "Lost in its own confusion.",
    "Vibrant and colorful world-building.",
    "Drab and gray atmosphere.",
    "Triumphant ending. Satisfying conclusion.",
    "Unsatisfying cliffhanger. Left hanging.",
    "An absolute delight from start to finish. Highly recommended!",
    "Total flop. Didn't meet any expectations."
]

model.to('cpu')
predicted_labels = []
# 假设的真实标签，用于生成混淆矩阵
# 注意：这只是一个示例。在实际应用中，您需要有与test_reviews对应的真实标签。
true_labels = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]

print("--- Starting Local Inference ---")
for review in test_reviews:
    label = predict(review, model, tokenizer, CLASS_NAME)
    predicted_labels.append(label)
print("--- Local Inference Complete ---")


# --- (可选) 本地生成并显示混淆矩阵 ---
if true_labels and predicted_labels:
    cm = confusion_matrix(true_labels, predicted_labels)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=CLASS_NAME.values(),
        yticklabels=CLASS_NAME.values()
    )
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix_local.png')
    print("\nConfusion matrix saved to 'confusion_matrix_local.png'")
    plt.show()
