#!/usr/bin/env python3
"""运行所有测试 - 验证项目完整性"""
import subprocess
import sys


def main():
    print("=" * 60)
    print("🚀 SpaceCar 项目测试运行器")
    print("=" * 60)
    print()
    
    # 检查Python版本
    print(f"Python版本: {sys.version}")
    print()
    
    # 运行语法检查
    print("1. 运行语法检查...")
    try:
        import ast
        files = [
            'src/spacecar/config.py',
            'src/spacecar/env.py',
            'src/spacecar/agent.py',
            'src/spacecar/train.py',
            'src/spacecar/ui.py',
            'src/spacecar/audio.py',
            'src/spacecar/particles.py',
            'src/spacecar/logger.py',
            'src/spacecar/levels.py',
        ]
        for f in files:
            with open(f) as file:
                ast.parse(file.read())
        print("   ✓ 所有文件语法正确")
    except Exception as e:
        print(f"   ✗ 语法错误: {e}")
        return 1
    print()
    
    # 运行单元测试
    print("2. 运行单元测试...")
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        capture_output=True,
        text=True
    )
    
    if result.returncode == 0:
        print("   ✓ 所有测试通过")
        # 提取测试数量
        lines = result.stdout.split('\n')
        for line in lines:
            if 'passed' in line:
                print(f"   {line.strip()}")
    else:
        print("   ✗ 有测试失败:")
        print(result.stdout)
        print(result.stderr)
        return 1
    print()
    
    # 检查必需文件
    print("3. 检查项目文件...")
    import os
    required_files = [
        'README.md',
        'REPORT.md',
        'requirements.txt',
        'src/spacecar/__init__.py',
        'src/spacecar/config.py',
        'src/spacecar/env.py',
        'src/spacecar/agent.py',
        'src/spacecar/ui.py',
        'tests/test_agent.py',
        'tests/test_env.py',
        'scripts/play.py',
        'scripts/train.py',
    ]
    
    missing = []
    for f in required_files:
        if not os.path.exists(f):
            missing.append(f)
    
    if missing:
        print(f"   ✗ 缺少文件: {missing}")
        return 1
    else:
        print(f"   ✓ 所有必需文件存在 ({len(required_files)}个)")
    print()
    
    # 统计代码行数
    print("4. 代码统计...")
    result = subprocess.run(
        ["find", "src", "tests", "scripts", "-name", "*.py", "-exec", "wc", "-l", "{}", "+"],
        capture_output=True,
        text=True
    )
    lines = result.stdout.strip().split('\n')
    if lines:
        total_line = lines[-1]
        total = total_line.strip().split()[0]
        print(f"   总代码行数: {total}行")
    print()
    
    # 最终报告
    print("=" * 60)
    print("✅ 项目验证完成！")
    print("=" * 60)
    print()
    print("项目状态: 可以提交")
    print()
    print("下一步:")
    print("  1. 创建GitHub仓库并上传代码")
    print("  2. 录制3-5分钟演示视频")
    print("  3. 将文件夹重命名为 'Assignment 1 - Your Name'")
    print("  4. 提交到Moodle")
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
