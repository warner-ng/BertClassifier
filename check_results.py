"""
查看所有消融实验的最终评估结果
"""
import json
import os
from pathlib import Path

def check_model_exists(mode):
    """检查模型目录是否存在"""
    model_dir = Path(f'./sentiment_model_{mode}')
    if model_dir.exists() and (model_dir / 'model.safetensors').exists():
        return True
    return False

def read_swanlab_logs(mode):
    """从 SwanLab 日志读取训练信息"""
    # 查找对应模式的最新 swanlab 运行记录
    swanlog_dir = Path('./swanlog')
    if not swanlog_dir.exists():
        return None
    
    # 查找包含该模式的运行目录
    for run_dir in sorted(swanlog_dir.iterdir(), reverse=True):
        if run_dir.is_dir():
            metadata_file = run_dir / 'files' / 'swanlab-metadata.json'
            if metadata_file.exists():
                try:
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                        # 检查是否匹配当前模式
                        if mode.lower() in str(metadata.get('run_name', '')).lower():
                            return metadata
                except:
                    continue
    return None

def print_results():
    modes = ['full', 'scratch', 'frozen', 'unidirectional']
    
    print("=" * 80)
    print("BERT 消融实验结果对比")
    print("=" * 80)
    print(f"{'模式':<20} {'模型状态':<20} {'备注'}")
    print("-" * 80)
    
    for mode in modes:
        model_exists = check_model_exists(mode)
        
        if model_exists:
            model_path = f'./sentiment_model_{mode}'
            status = "✓ 已完成"
            note = f"模型已保存"
        else:
            status = "未开始"
            note = "尚未训练"
        
        print(f"{mode:<20} {status:<20} {note}")
    
    print("=" * 80)
    print("\n提示：")
    print("- 如需查看详细指标，请访问 SwanLab 平台")
    print("- 模型保存位置：./sentiment_model_{模式}/")
    print("- 要获取准确率，可运行推理脚本或查看训练日志")

if __name__ == '__main__':
    print_results()
