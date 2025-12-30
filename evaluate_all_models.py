"""
评估所有消融实验模型的准确率
使用 IMDB 测试集进行评估，对比不同模式的性能
"""
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path
from tqdm import tqdm

def evaluate_model(model_path, model_name="Model"):
    """评估单个模型的准确率"""
    print(f"\n正在评估 {model_name}...")
    
    # 检查模型是否存在
    if not Path(model_path).exists():
        print(f"  ⚠️  模型不存在: {model_path}")
        return None
    
    try:
        # 加载模型和tokenizer
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        model.eval()
        
        # 设置设备
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        
        # 加载IMDB测试集
        print(f"  加载测试集...")
        dataset = load_dataset('imdb', split='test')
        
        correct = 0
        total = 0
        
        print(f"  开始评估 (共 {len(dataset)} 条)...")
        with torch.no_grad():
            for example in tqdm(dataset, desc=f"  评估进度", leave=False):
                text = example['text']
                true_label = example['label']
                
                # Tokenize
                inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # 预测
                outputs = model(**inputs)
                predicted_label = torch.argmax(outputs.logits, dim=-1).item()
                
                if predicted_label == true_label:
                    correct += 1
                total += 1
        
        accuracy = correct / total
        print(f"  ✓ 准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"  正确: {correct}/{total}")
        
        return accuracy
        
    except Exception as e:
        print(f"  ❌ 评估失败: {e}")
        return None

def main():
    print("=" * 80)
    print("BERT 消融实验 - 模型准确率评估")
    print("=" * 80)
    
    # 定义模型路径映射 (使用 standard 作为 full)
    models = {
        'full': './sentiment_model_standard',
        'scratch': './sentiment_model_scratch',
        'frozen': './sentiment_model_frozen',
        'unidirectional': './sentiment_model_unidirectional',
    }
    
    results = {}
    
    # 评估每个模型
    for mode, model_path in models.items():
        accuracy = evaluate_model(model_path, mode)
        results[mode] = accuracy
    
    # 输出汇总结果
    print("\n" + "=" * 80)
    print("评估结果汇总")
    print("=" * 80)
    print(f"{'模式':<20} {'准确率':<15} {'状态'}")
    print("-" * 80)
    
    for mode in ['full', 'scratch', 'frozen', 'unidirectional']:
        accuracy = results.get(mode)
        if accuracy is not None:
            acc_str = f"{accuracy:.4f} ({accuracy*100:.2f}%)"
            status = "✓ 完成"
        else:
            acc_str = "N/A"
            status = "未评估"
        
        print(f"{mode:<20} {acc_str:<15} {status}")
    
    print("=" * 80)
    
    # 计算性能差距
    if results.get('full') is not None:
        print("\n与完整模型的性能差距:")
        full_acc = results['full']
        for mode in ['scratch', 'frozen', 'unidirectional']:
            if results.get(mode) is not None:
                diff = results[mode] - full_acc
                diff_pct = diff * 100
                sign = "+" if diff >= 0 else ""
                print(f"  {mode:<20}: {sign}{diff_pct:.2f}%")
    
    print()

if __name__ == '__main__':
    main()
