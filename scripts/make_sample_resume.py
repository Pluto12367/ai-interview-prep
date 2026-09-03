r"""生成示例简历 PDF（samples/sample_resume.pdf）。

内容按「大二计算机在读 + LLM 工程实习一个月」的真实画像构造，
测全链路用；正式使用时改成你自己的简历。
重新生成：..\.venv\Scripts\python scripts\make_sample_resume.py
"""

import sys
from pathlib import Path

from fpdf import FPDF

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
]

ROOT = Path(__file__).resolve().parent.parent


def find_font() -> str:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return p
    sys.exit("未找到中文字体（simhei/msyh），无法生成中文简历 PDF")


class ResumePDF(FPDF):
    def section(self, title: str):
        self.set_font("zh", "", 12)
        self.set_text_color(9, 132, 227)
        self.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        self.set_draw_color(9, 132, 227)
        self.set_line_width(0.4)
        self.line(self.l_margin, self.get_y(), self.w - self.r_margin, self.get_y())
        self.ln(2)

    def line_item(self, left: str, right: str = ""):
        self.set_text_color(45, 52, 54)
        self.set_font("zh", "", 10.5)
        if right:
            self.cell(0, 6, left, align="L")
            self.cell(0, 6, right, align="R", new_x="LMARGIN", new_y="NEXT")
        else:
            self.cell(0, 6, left, new_x="LMARGIN", new_y="NEXT")

    def bullet(self, text: str):
        self.set_text_color(99, 110, 114)
        self.set_font("zh", "", 10)
        self.multi_cell(0, 5.5, f"· {text}", new_x="LMARGIN", new_y="NEXT")


def build() -> FPDF:
    pdf = ResumePDF()
    pdf.add_font("zh", "", find_font())
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    pdf.set_font("zh", "", 18)
    pdf.set_text_color(45, 52, 54)
    pdf.cell(0, 10, "张三", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("zh", "", 10)
    pdf.set_text_color(99, 110, 114)
    pdf.cell(0, 6, "求职意向：Agent 开发实习生  |  手机：138-xxxx-xxxx  |  邮箱：zhangsan@example.com",
              new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    pdf.section("教育经历")
    pdf.line_item("XX大学  计算机科学与技术  本科在读", "2024.09 - 2028.06（预计）")
    pdf.bullet("主修：数据结构、操作系统、计算机网络、数据库原理、机器学习")
    pdf.bullet("GPA 3.6/4.0，专业前 20%；获校级奖学金一次")

    pdf.section("实习经历")
    pdf.line_item("XX科技有限公司  LLM 应用开发实习生", "2026.08 - 至今")
    pdf.bullet("参与智能问答 Agent 工作流开发，基于 LangGraph 编排「意图识别→检索→生成→质检」多节点流水线")
    pdf.bullet("维护 RAG 知识库链路：编写文档清洗入库脚本，调整 chunk 切分策略，参与 badcase 归因分析")
    pdf.bullet("编写结构化输出 Prompt 模板与字段校验，配合团队搭建 200 条规模的评测集并跑回归")

    pdf.section("项目经历")
    pdf.line_item("AI 面试小助手（个人项目，FastAPI + LangGraph + Chroma）", "2026.09 - 至今")
    pdf.bullet("输入简历与目标岗位 JD，LangGraph 双子图完成「JD 解析→考点拆解→简历对齐」与 RAG 双路径出题")
    pdf.bullet("Chroma 向量知识库 + Markdown 按语义切块入库；LLM 主备双通道降级，fake 模式支持无 Key 联调")
    pdf.bullet("衍生学习计划打卡与 Markdown 复习册导出，已支撑本人日常备考")
    pdf.line_item("校园二手交易平台（团队项目，4 人）", "2025.10 - 2026.01")
    pdf.bullet("负责后端：FastAPI + SQLAlchemy + MySQL，设计 RESTful 接口 30+，实现 JWT 鉴权与 WebSocket 私聊")

    pdf.section("专业技能")
    pdf.bullet("语言与框架：Python（熟练）、FastAPI、SQLAlchemy；了解 Vue 基础")
    pdf.bullet("LLM 应用：LangGraph/LangChain、Prompt 工程、结构化输出、RAG（embedding/向量库/重排）")
    pdf.bullet("工具与协作：Git、Linux 基础命令、Postman；了解 Docker 基本用法")
    pdf.bullet("英语：CET-4，能阅读英文技术文档")
    return pdf


if __name__ == "__main__":
    out = ROOT / "samples" / "sample_resume.pdf"
    out.parent.mkdir(exist_ok=True)
    build().output(str(out))
    print(f"OK -> {out}")
