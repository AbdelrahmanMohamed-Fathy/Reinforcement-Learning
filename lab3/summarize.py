"""Write results/summary_tables.md (all numbers quoted in REPORT.md) from the recorded results.

    uv run python summarize.py
"""
from dqn_lab.config import PROJECT_ROOT
from dqn_lab.report import build

if __name__ == "__main__":
    out = PROJECT_ROOT / "results" / "summary_tables.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(), encoding="utf-8")
    print("wrote", out)
