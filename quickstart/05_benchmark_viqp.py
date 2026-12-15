"""Case study 5: Benchmarking on the ViQP test set.

Paraphrase a sample of ViQP test questions and report:
- BLEU vs. the human reference (higher = closer to reference)
- Self-BLEU vs. the source (lower = more lexical diversity)
- BERTScore vs. the source (meaning preservation)

Run: python quickstart/05_benchmark_viqp.py
"""
from vietquill import EnsembleModelForParaphraseGeneration
from vietquill.data import ViQPDataset
from vietquill.evaluation import BERTScoreMetric, BLEUMetric

NUM_SAMPLES = 50
BATCH_SIZE = 16

test = ViQPDataset().load_pairs()["test"].shuffle(seed=42).select(range(NUM_SAMPLES))
sources, references = test["sentence1"], test["sentence2"]

model = EnsembleModelForParaphraseGeneration()
predictions = [cands[0] for cands in model.paraphrases(sources, batch_size=BATCH_SIZE)]

bleu_ref, self_bleu, bertscore = BLEUMetric(), BLEUMetric(), BERTScoreMetric()
for src, ref, pred in zip(sources, references, predictions):
    bleu_ref.update(ref, pred)
    self_bleu.update(src, pred)
bertscore.update_batch(sources, predictions)

for src, ref, pred in list(zip(sources, references, predictions))[:5]:
    print(f"SRC : {src}\nREF : {ref}\nPRED: {pred}\n")

print(f"ViQP test, {NUM_SAMPLES} samples")
print(f"BLEU (vs reference)    : {bleu_ref.compute():.4f}")
print(f"Self-BLEU (vs source)  : {self_bleu.compute():.4f}")
print(f"BERTScore F1 (vs src)  : {bertscore.compute():.4f}")
