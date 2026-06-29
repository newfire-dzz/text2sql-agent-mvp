"""pytest 配置：把 packages/agent_core/src 加到 sys.path。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "packages" / "agent_core" / "src"))