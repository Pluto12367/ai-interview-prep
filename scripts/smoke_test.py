r"""包一验收冒烟：fake LLM 全链路 + 参数校验。运行（Windows，两个终端）：
  cd backend
  LLM_PROVIDER=fake LLM_FALLBACK_PROVIDER= EMBEDDING_PROVIDER=fake \
  CHROMA_DIR=./data/chroma_fake RAG_HIT_THRESHOLD=0.08 \
  ..\.venv\Scripts\python -m uvicorn app.main:app --port 8001
  ..\.venv\Scripts\python ..\scripts\smoke_test.py
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))
import httpx

BASE = os.environ.get("SMOKE_BASE", "http://127.0.0.1:8001")
ROOT = Path(__file__).resolve().parent.parent
ok_count = 0


def check(name, cond, detail=""):
    global ok_count
    mark = "✅" if cond else "❌"
    print(f"{mark} {name}" + (f" | {detail}" if detail and not cond else ""))
    if cond:
        ok_count += 1


# 1. 上传简历
with open(ROOT / "samples" / "sample_resume.pdf", "rb") as f:
    r = httpx.post(f"{BASE}/api/resumes", files={"file": ("smoke.pdf", f, "application/pdf")}, timeout=30)
check("上传简历", r.status_code == 200 and "id" in r.json(), r.text)
rid = r.json()["id"]

# 2. JD 创建 + 校验
jd_text = (ROOT / "samples" / "sample_jd.md").read_text(encoding="utf-8")
jd_text = "\n".join(line for line in jd_text.splitlines() if not line.startswith("#") and not line.startswith(">") and line.strip())
r = httpx.post(f"{BASE}/api/jds", json={"content": jd_text}, timeout=30)
check("创建JD", r.status_code == 200, r.text)
jid = r.json()["id"]
r = httpx.post(f"{BASE}/api/jds", json={"content": "太短"}, timeout=30)
check("JD过短返回422", r.status_code == 422, f"got {r.status_code}")

# 3. 分析
r = httpx.post(f"{BASE}/api/analyses", json={"jd_id": jid, "resume_id": rid}, timeout=30)
check("触发分析", r.status_code == 200, r.text)
aid = r.json()["id"]
for _ in range(60):
    time.sleep(1)
    d = httpx.get(f"{BASE}/api/analyses/{aid}", timeout=30).json()
    if d["status"] != "running":
        break
check("分析完成", d["status"] == "done", d.get("error") or "")
topic = d["result"]["alignments"][0]["topic"]

# 4. 参数校验：count 非数字 → 422 而非 500
r = httpx.post(f"{BASE}/api/analyses/{aid}/questions", json={"topic": topic, "count": "abc"}, timeout=30)
check("count非数字返回422", r.status_code == 422, f"got {r.status_code}")

# 5. 出题（RAG 真实 embedding 路径）
r = httpx.post(f"{BASE}/api/analyses/{aid}/questions", json={"topic": topic, "count": 2}, timeout=120)
check("出题(RAG路径)", r.status_code == 200 and r.json()["questions"], r.text[:200])

# 6. 学习计划 + 打卡
r = httpx.post(f"{BASE}/api/plan", json={"analysis_id": aid, "days": 3}, timeout=30)
check("生成计划", r.status_code == 200 and r.json()["created"] > 0, r.text)
plan = httpx.get(f"{BASE}/api/analyses/{aid}/plan", timeout=30).json()
tid = plan[0]["tasks"][0]["task_id"]
r = httpx.post(f"{BASE}/api/tasks/{tid}/toggle", timeout=30)
check("打卡", r.status_code == 200 and r.json()["done"] is True, r.text)

# 7. 导出
r = httpx.get(f"{BASE}/api/analyses/{aid}/export", timeout=30)
check("导出复习册", r.status_code == 200 and "# 复习册" in r.text, r.text[:100])

# 8. 面试：发起 → 作答 → 显式 force_end
r = httpx.post(f"{BASE}/api/analyses/{aid}/interviews", json={"topic": topic, "max_rounds": 2}, timeout=60)
check("发起面试", r.status_code == 200 and r.json()["transcript"], r.text[:200])
iv = r.json()["interview_id"]
r = httpx.post(f"{BASE}/api/interviews/{iv}/answer", json={"answer": "我的回答内容"}, timeout=60)
check("作答", r.status_code == 200 and not r.json()["finished"], r.text[:150])
r = httpx.post(f"{BASE}/api/interviews/{iv}/answer",
               json={"answer": "（候选人提前结束面试）", "force_end": True}, timeout=60)
check("force_end结束评分", r.status_code == 200 and r.json()["finished"] and r.json()["report"], r.text[:150])

# 9. force_end 后再作答 → 400
r = httpx.post(f"{BASE}/api/interviews/{iv}/answer", json={"answer": "再答一次"}, timeout=30)
check("结束后作答返回400", r.status_code == 400, f"got {r.status_code}")

# 10. __FORCE_END__ 字面量作为普通回答不应终止面试
r = httpx.post(f"{BASE}/api/analyses/{aid}/interviews", json={"topic": topic, "max_rounds": 3}, timeout=60)
iv2 = r.json()["interview_id"]
r = httpx.post(f"{BASE}/api/interviews/{iv2}/answer", json={"answer": "__FORCE_END__"}, timeout=60)
check("字面量哨兵不再误触终止", r.status_code == 200 and not r.json()["finished"], r.text[:150])

print(f"\n通过 {ok_count}/15")
sys.exit(0 if ok_count == 15 else 1)
