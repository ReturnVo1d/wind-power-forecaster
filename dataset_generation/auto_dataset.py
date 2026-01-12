import os
import shutil
import re
import argparse
import subprocess
import sys
from pathlib import Path

def get_unique_station_ids(source_dir):
    """
    扫描文件名提取唯一ID
    """
    station_ids = set()
    pattern = re.compile(r'^(\d+)')
    
    if not source_dir.exists():
        print(f"[错误] 源目录不存在: {source_dir}")
        return []

    print(f"正在扫描原始数据目录: {source_dir} ...")
    for file_path in source_dir.glob('*.csv'):
        match = pattern.match(file_path.name)
        if match:
            station_ids.add(match.group(1))
    
    return sorted(list(station_ids))

def run_process(script_path, dataset_id, root_dir):
    """
    调用子进程运行数据生成脚本
    """
    if not script_path.exists():
        raise FileNotFoundError(f"脚本未找到: {script_path}")

    cmd = [
        sys.executable, 
        str(script_path),
        '--dataset_id', dataset_id,
        '--root_dir', str(root_dir)
    ]
    
    # print(f"  -> 执行: {script_path.name}...") 
    # 使用 subprocess.run 执行，若出错则抛出异常
    subprocess.run(cmd, check=True)

def main():
    parser = argparse.ArgumentParser(description="自动化风功率数据生成与归档")
    
    # 修正：默认源目录在 datasets/origin_data
    parser.add_argument('--source_dir', type=str, default='datasets/origin_data', 
                        help='存放原始CSV文件的目录')
    # 输出目录在 datasets/
    parser.add_argument('--output_root', type=str, default='datasets', 
                        help='数据集输出根目录')
    
    args = parser.parse_args()
    
    source_dir = Path(args.source_dir)
    output_root = Path(args.output_root)
    
    # 定义脚本路径
    script_process = Path('dataset_generation/data_process.py')
    script_forecast = Path('dataset_generation/forcast_generate_datasets.py') 
    
    # 1. 获取ID
    ids = get_unique_station_ids(source_dir)
    if not ids:
        print("[警告] 未找到任何场站数据文件，请检查 datasets/origin_data 目录。")
        return

    processed_ids = []

    # 2. 循环处理
    for s_id in ids:
        print(f"\n>>> 处理场站: {s_id}")
        
        # 目标目录: datasets/1301110503
        target_dir = output_root / s_id
        target_dir.mkdir(parents=True, exist_ok=True)
        
        # 复制文件
        related_files = list(source_dir.glob(f'{s_id}*.csv'))
        for file_p in related_files:
            dest_p = target_dir / file_p.name
            if not dest_p.exists() or file_p.stat().st_mtime > dest_p.stat().st_mtime:
                shutil.copy2(file_p, dest_p)
                print(f"  [复制] {file_p.name}")
        
        # 运行脚本
        try:
            print("  [运行] data_process.py")
            run_process(script_process, s_id, target_dir)
            
            print("  [运行] forcast_generate_datasets.py")
            run_process(script_forecast, s_id, target_dir)
            
            processed_ids.append(s_id)
            print(f"  [完成] {s_id} 数据集生成成功")
            
        except subprocess.CalledProcessError:
            print(f"  [失败] 脚本执行出错，跳过该场站")
        except Exception as e:
            print(f"  [错误] {e}")

    # 3. 最终输出格式化列表 (供 Bash 使用)
    print("\n" + "="*30)
    print("生成的场站ID列表 (可直接用于Bash脚本):")
    print("="*30)
    
    print("(")
    for pid in processed_ids:
        print(f"'{pid}'")
    print(")")
    
    print("="*30)

if __name__ == "__main__":
    main()