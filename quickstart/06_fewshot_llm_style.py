"""Case study 6: Custom style transfer with an LLM (few-shot Mimic).

Rewrite casual Vietnamese into formal administrative language, controlled by
custom axes defined through a few examples. Works with any OpenAI-compatible
endpoint (OpenAI, OpenRouter, DeepSeek, Ollama, vLLM, ...).

Environment variables:
    OPENAI_API_KEY   API key (any non-empty value for local servers)
    OPENAI_BASE_URL  optional, e.g. https://openrouter.ai/api/v1
    LLM_MODEL        optional, default gpt-4o-mini

Run: python quickstart/06_fewshot_llm_style.py
"""
import os

from openai import OpenAI

from vietquill import (
    FewshotModelForControllableParaphraseGeneration,
    Mimic,
    MimicControl,
    MimicExample,
)

client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL"))  # reads OPENAI_API_KEY
generator = FewshotModelForControllableParaphraseGeneration(
    client=client,
    model=os.getenv("LLM_MODEL", "gpt-4o-mini"),
    temperature=0.3,
)

mimic = Mimic(
    intent="Rewrite casual Vietnamese messages into formal administrative Vietnamese.",
    controls=[
        MimicControl(name="formality", description="Politeness and formal tone: low, medium, high."),
        MimicControl(name="conciseness", description="Brevity of the output: low, medium, high."),
    ],
    examples=[
        MimicExample(
            input_text="Mai mình nghỉ nha, bị ốm rồi.",
            output_text="Kính gửi anh/chị, tôi xin phép nghỉ làm ngày mai do sức khỏe không đảm bảo.",
            controls={"formality": "high", "conciseness": "medium"},
        ),
        MimicExample(
            input_text="Báo cáo gửi trễ xíu nha, đang sửa lại số liệu.",
            output_text="Báo cáo sẽ được gửi muộn do đang hiệu chỉnh số liệu.",
            controls={"formality": "high", "conciseness": "high"},
        ),
        MimicExample(
            input_text="Ê, họp lúc mấy giờ vậy?",
            output_text="Cho mình hỏi cuộc họp bắt đầu lúc mấy giờ nhé?",
            controls={"formality": "medium", "conciseness": "high"},
        ),
    ],
)

messages = [
    "Phòng mình hết giấy in rồi, ai mua thêm giùm với.",
    "Deadline dự án dời qua thứ sáu được không sếp?",
]
for text in messages:
    print("=" * 80)
    print(f"Input: {text}")
    for formality in ["medium", "high"]:
        out = generator.paraphrase(
            mimic=mimic,
            input_text=text,
            output_control={"formality": formality, "conciseness": "high"},
        )
        print(f"  formality={formality:<6} -> {out}")
