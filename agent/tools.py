from __future__ import annotations

from pathlib import Path

from langchain_core.tools import create_retriever_tool

from .retriever import setup_retriever


def get_retriever_tool():

    pdf_path = Path(__file__).resolve().parent / "data" / "robot_cleaner_manual.pdf"  # "product_manual.pdf"
    print(pdf_path)
    retriever = setup_retriever(str(pdf_path))

    return create_retriever_tool(
        retriever=retriever,
        name="product_manual_search",
        description=(
            "로봇청소기 제품 설명서, 사용법, 문제 해결 방법, 기능, 스펙에 대한 질문에 답변할 때 사용합니다. "
            "로봇청소기 제품과 관련된 구체적인 정보를 찾기 위해 사용하세요. 그 외 제품 정보는 포함되지 않습니다."
        ),
    )
