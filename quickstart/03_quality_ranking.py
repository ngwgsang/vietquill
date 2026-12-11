"""Case study 3: Generate, score and rank candidates.

Over-generate candidates, score each with the neural quality estimator and
keep the one closest to a target profile, e.g. "keep the meaning, change the
wording" for rewriting content without copying it verbatim.

Run: python quickstart/03_quality_ranking.py
"""
import torch

from vietquill import (
    EnsembleModelForParaphraseGeneration,
    EnsembleModelForParaphraseQualityEstimation,
)

SENTENCES = [
    "Chính phủ vừa công bố nhiều chính sách mới nhằm hỗ trợ doanh nghiệp nhỏ và vừa.",
    "Sinh viên cần nộp báo cáo trước ngày 30 tháng 6 để được chấm điểm.",
    "Làm thế nào để cải thiện khả năng đọc hiểu tiếng Nhật trong thời gian ngắn?",
]
# Target profile: high meaning preservation, low word overlap
TARGET = {"semantic_score": 90, "lexical_score": 40}
MIN_SEMANTIC = 75

torch.manual_seed(42)
model = EnsembleModelForParaphraseGeneration()
estimator = EnsembleModelForParaphraseQualityEstimation()


def distance(scores):
    return sum(abs(scores[k] - v) for k, v in TARGET.items())


for sentence in SENTENCES:
    candidates = model.paraphrase(
        sentence,
        lexical=40,
        semantic=90,
        num_candidates=6,
        do_sample=True,
        num_beams=1,
        top_p=0.95,
        temperature=1.0,
    )
    scored = [(cand, estimator.estimate(sentence, cand)) for cand in candidates]
    kept = [(c, s) for c, s in scored if s["semantic_score"] >= MIN_SEMANTIC]
    ranked = sorted(kept, key=lambda item: distance(item[1]))

    print("=" * 80)
    print(f"Original: {sentence}")
    for cand, s in sorted(scored, key=lambda item: distance(item[1])):
        mark = "*" if ranked and cand == ranked[0][0] else " "
        print(f" {mark} LEX={s['lexical_score']:5.1f} SYN={s['syntactic_score']:5.1f} "
              f"SEM={s['semantic_score']:5.1f} | {cand}")
    print(f"Best: {ranked[0][0] if ranked else '(no candidate passed MIN_SEMANTIC)'}")
