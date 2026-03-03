#!/usr/bin/env python3
"""
Multi-Agent Code Polish System
使用 Claude CLI、Gemini CLI 和 Kimi 协同打磨代码
"""

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional


@dataclass
class ReviewComment:
    """审查意见"""
    file: str
    line: Optional[int]
    severity: str  # critical, major, minor, suggestion
    category: str  # bug, performance, style, architecture
    message: str
    suggested_fix: Optional[str] = None
    from_agent: str = ""


@dataclass
class PolishRound:
    """一轮打磨记录"""
    round_num: int
    file_path: str
    code_before: str
    reviews: List[ReviewComment] = field(default_factory=list)
    synthesized_plan: str = ""
    code_after: str = ""
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class MultiAgentOrchestrator:
    """多智能体协调器"""
    
    def __init__(self, max_rounds: int = 3):
        self.max_rounds = max_rounds
        self.history: List[PolishRound] = []
        self.work_dir = Path(".code_polish")
        self.work_dir.mkdir(exist_ok=True)
        
    def call_claude(self, prompt: str, files: List[str] = None, timeout: int = 120) -> str:
        """调用 Claude Code CLI"""
        print("🤖 调用 Claude Code...")
        
        cmd = ["claude", "--print"]
        if files:
            for f in files:
                cmd.extend(["--file", f])
        cmd.append(prompt)
        
        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout
            )
            return result.stdout if result.returncode == 0 else f"Error: {result.stderr}"
        except subprocess.TimeoutExpired:
            return "Error: Claude Code timed out"
        except Exception as e:
            return f"Error calling Claude: {e}"
    
    def call_gemini(self, prompt: str, code: str = "", timeout: int = 90) -> str:
        """调用 Gemini CLI"""
        print("🌟 调用 Gemini...")
        
        full_prompt = f"{prompt}\n\n```python\n{code[:15000]}\n```" if code else prompt
        
        try:
            result = subprocess.run(
                ["gemini", "generate", "--prompt", full_prompt],
                capture_output=True,
                text=True,
                timeout=timeout
            )
            return result.stdout if result.returncode == 0 else f"Error: {result.stderr}"
        except Exception as e:
            return f"Error calling Gemini: {e}"
    
    def parallel_review(self, file_path: str, focus: str = "general") -> List[ReviewComment]:
        """并行审查 - 多个AI同时检查"""
        code = Path(file_path).read_text()
        filename = Path(file_path).name
        
        # Claude 审查
        claude_prompt = f"""Review this Python code for {focus} issues.
Focus on: bugs, logic errors, edge cases, type safety.
List each issue with LINE NUMBER and SEVERITY (critical/major/minor).

Code to review ({filename}):
```python
{code}
```

Output format:
LINE <number>: [SEVERITY] <category> - <description>
FIX: <suggested fix>"""
        
        claude_output = self.call_claude(claude_prompt)
        reviews = self._parse_claude_review(claude_output, file_path)
        
        # Gemini 审查
        gemini_prompt = f"""Analyze this code for {focus} improvements.
Focus on: performance, Pythonic style, best practices.
Be concise, list top 5 issues with line numbers.

Code:
```python
{code[:10000]}
```"""
        
        gemini_output = self.call_gemini(gemini_prompt)
        reviews.extend(self._parse_gemini_review(gemini_output, file_path))
        
        return reviews
    
    def _parse_claude_review(self, output: str, file_path: str) -> List[ReviewComment]:
        """解析 Claude 的审查输出"""
        comments = []
        pattern = r'LINE\s+(\d+):\s*\[(CRITICAL|MAJOR|MINOR)\]\s*(\w+)\s*-\s*(.+?)(?=\nLINE|\nFIX|$)'
        matches = re.findall(pattern, output, re.IGNORECASE | re.DOTALL)
        
        for line_num, severity, category, message in matches:
            fix_pattern = rf'LINE\s+{line_num}.*?\nFIX:\s*(.+?)(?=\nLINE|\Z)'
            fix_match = re.search(fix_pattern, output, re.DOTALL)
            suggested_fix = fix_match.group(1).strip() if fix_match else None
            
            comments.append(ReviewComment(
                file=file_path,
                line=int(line_num),
                severity=severity.lower(),
                category=category.lower(),
                message=message.strip(),
                suggested_fix=suggested_fix,
                from_agent="Claude"
            ))
        
        return comments
    
    def _parse_gemini_review(self, output: str, file_path: str) -> List[ReviewComment]:
        """解析 Gemini 的审查输出"""
        comments = []
        lines = output.split('\n')
        
        for line in lines:
            match = re.search(r'(?:line|@)\s*(\d+)[:\)]\s*(.+)', line, re.IGNORECASE)
            if match:
                line_num = int(match.group(1))
                message = match.group(2).strip()
                
                severity = "minor"
                if any(w in message.lower() for w in ["bug", "error", "crash", "critical"]):
                    severity = "critical"
                elif any(w in message.lower() for w in ["performance", "slow", "memory"]):
                    severity = "major"
                
                comments.append(ReviewComment(
                    file=file_path,
                    line=line_num,
                    severity=severity,
                    category="style" if "style" in message.lower() else "general",
                    message=message,
                    from_agent="Gemini"
                ))
        
        return comments
    
    def synthesize_reviews(self, reviews: List[ReviewComment], file_path: str):
        """综合多个AI的审查意见"""
        print("🧠 综合审查意见...")
        
        severity_order = {"critical": 0, "major": 1, "minor": 2, "suggestion": 3}
        reviews.sort(key=lambda r: severity_order.get(r.severity, 4))
        
        # 去重
        unique_reviews = []
        seen = set()
        for r in reviews:
            key = (r.line, r.message[:50])
            if key not in seen:
                seen.add(key)
                unique_reviews.append(r)
        
        # 生成改进计划
        critical = [r for r in unique_reviews if r.severity == "critical"]
        major = [r for r in unique_reviews if r.severity == "major"]
        
        code = Path(file_path).read_text()
        improvement_prompt = f"""Based on these review comments, generate improved code.

Original code:
```python
{code}
```

Issues to fix:
{chr(10).join([f"- Line {r.line}: {r.message}" for r in critical[:3] + major[:3]])}

Output the COMPLETE improved code."""
        
        improved_code = self.call_claude(improvement_prompt, timeout=180)
        
        # 提取代码块
        code_match = re.search(r'```python\s*(.+?)\s*```', improved_code, re.DOTALL)
        if code_match:
            improved_code = code_match.group(1)
        
        plan = f"# 改进计划\n\n## 关键问题 ({len(critical)})\n"
        for r in critical:
            plan += f"- 第{r.line}行: {r.message}\n"
        plan += f"\n## 主要改进 ({len(major)})\n"
        for r in major:
            plan += f"- 第{r.line}行: {r.message}\n"
        
        return plan, improved_code
    
    def apply_changes(self, file_path: str, new_code: str, dry_run: bool = False) -> bool:
        """应用修改"""
        if dry_run:
            diff_path = self.work_dir / f"{Path(file_path).stem}_proposed.py"
            diff_path.write_text(new_code)
            print(f"📄 提议的修改: {diff_path}")
            return False
        
        backup_path = self.work_dir / f"{Path(file_path).name}.{int(time.time())}.bak"
        backup_path.write_text(Path(file_path).read_text())
        
        Path(file_path).write_text(new_code)
        print(f"✅ 已应用: {file_path}")
        return True
    
    def polish_file(self, file_path: str, rounds: int = None, auto_apply: bool = False):
        """打磨文件"""
        rounds = rounds or self.max_rounds
        print(f"\n🚀 开始打磨: {file_path} ({rounds}轮)")
        
        for round_num in range(1, rounds + 1):
            print(f"\n--- 第 {round_num}/{rounds} 轮 ---")
            
            reviews = self.parallel_review(file_path)
            if not reviews:
                print("✨ 无新问题，完成！")
                break
            
            print(f"   发现问题: {len(reviews)}个")
            
            plan, improved_code = self.synthesize_reviews(reviews, file_path)
            
            self.history.append(PolishRound(
                round_num=round_num,
                file_path=file_path,
                code_before=Path(file_path).read_text(),
                reviews=reviews,
                synthesized_plan=plan,
                code_after=improved_code
            ))
            
            proposal_path = self.work_dir / f"{Path(file_path).stem}_round{round_num}.py"
            proposal_path.write_text(improved_code)
            
            if auto_apply and round_num < rounds:
                self.apply_changes(file_path, improved_code)
            elif round_num < rounds:
                response = input("应用修改并继续? [Y/n]: ").strip().lower()
                if response not in ['n', 'no']:
                    self.apply_changes(file_path, improved_code)
                else:
                    break
        
        self._generate_report(file_path)
    
    def _generate_report(self, file_path: str):
        """生成报告"""
        report_path = self.work_dir / f"report_{Path(file_path).stem}.md"
        
        report = f"""# 打磨报告: {file_path}
## 总轮数: {len(self.history)}
## 时间: {datetime.now().isoformat()}

"""
        for h in self.history:
            report += f"### 第 {h.round_num} 轮 ({len(h.reviews)}个问题)\n"
            for r in h.reviews[:5]:
                report += f"- [{r.severity.upper()}] 行{r.line}: {r.message}\n"
        
        all_reviews = [r for h in self.history for r in h.reviews]
        report += f"""
## 统计
- 总问题: {len(all_reviews)}
- Critical: {len([r for r in all_reviews if r.severity == 'critical'])}
- Major: {len([r for r in all_reviews if r.severity == 'major'])}
- Minor: {len([r for r in all_reviews if r.severity == 'minor'])}
"""
        
        report_path.write_text(report)
        print(f"\n📊 报告: {report_path}")


def main():
    parser = argparse.ArgumentParser(description='Multi-Agent Code Polish')
    parser.add_argument('files', nargs='+', help='Python files to polish')
    parser.add_argument('-r', '--rounds', type=int, default=3)
    parser.add_argument('-a', '--auto', action='store_true')
    
    args = parser.parse_args()
    
    orchestrator = MultiAgentOrchestrator(max_rounds=args.rounds)
    
    for file_path in args.files:
        if Path(file_path).exists():
            orchestrator.polish_file(file_path, args.rounds, args.auto)
        else:
            print(f"❌ 不存在: {file_path}")


if __name__ == "__main__":
    main()
