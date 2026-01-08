"""
诊断脚本：检查DINOv3路径和模块
"""
import sys
import os
from pathlib import Path

print("="*80)
print("DINOv3 路径诊断")
print("="*80)

# 检查repo_dir
repo_dir = "/data/serverI/segdino/dinov3"
print(f"\n[1/4] 检查repo_dir: {repo_dir}")

if not os.path.exists(repo_dir):
    print(f"  ✗ 目录不存在！")
    print(f"  请检查路径是否正确")
    sys.exit(1)
else:
    print(f"  ✓ 目录存在")

# 列出目录内容
print(f"\n[2/4] 目录内容:")
try:
    items = os.listdir(repo_dir)
    for item in sorted(items):
        item_path = os.path.join(repo_dir, item)
        if os.path.isdir(item_path):
            print(f"  📁 {item}/")
        else:
            print(f"  📄 {item}")
except Exception as e:
    print(f"  ✗ 无法列出目录: {e}")
    sys.exit(1)

# 检查dinov2模块
print(f"\n[3/4] 检查dinov2模块:")
dinov2_path = os.path.join(repo_dir, "dinov2")
if os.path.exists(dinov2_path):
    print(f"  ✓ dinov2/ 存在")
    
    # 检查vision_transformer
    vit_path = os.path.join(dinov2_path, "models", "vision_transformer.py")
    if os.path.exists(vit_path):
        print(f"  ✓ dinov2/models/vision_transformer.py 存在")
    else:
        print(f"  ✗ dinov2/models/vision_transformer.py 不存在")
        print(f"  检查 dinov2/models/ 内容:")
        models_path = os.path.join(dinov2_path, "models")
        if os.path.exists(models_path):
            for item in os.listdir(models_path):
                print(f"    - {item}")
else:
    print(f"  ✗ dinov2/ 不存在")
    print(f"  可能需要的替代方案:")
    
    # 检查是否有models目录
    models_path = os.path.join(repo_dir, "models")
    if os.path.exists(models_path):
        print(f"  ✓ models/ 存在（可能直接在根目录）")
        vit_path = os.path.join(models_path, "vision_transformer.py")
        if os.path.exists(vit_path):
            print(f"  ✓ models/vision_transformer.py 存在")
            print(f"  建议使用: import models.vision_transformer")
    
    # 检查是否有vision_transformer直接在根目录
    vit_path = os.path.join(repo_dir, "vision_transformer.py")
    if os.path.exists(vit_path):
        print(f"  ✓ vision_transformer.py 在根目录")

# 尝试导入
print(f"\n[4/4] 尝试导入:")
sys.path.insert(0, repo_dir)

try:
    import dinov2.models.vision_transformer as vits
    print(f"  ✓ 成功导入: dinov2.models.vision_transformer")
except Exception as e:
    print(f"  ✗ 导入失败: {e}")
    
    # 尝试替代导入
    try:
        import models.vision_transformer as vits
        print(f"  ✓ 成功导入: models.vision_transformer")
    except Exception as e2:
        print(f"  ✗ 替代导入也失败: {e2}")

print("\n" + "="*80)
print("诊断完成")
print("="*80)

