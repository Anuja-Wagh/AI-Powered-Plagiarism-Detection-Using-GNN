import os
import statistics
import math

_pipe = None


def _hf():
    global _pipe
    if _pipe is None:
        from transformers import pipeline
        _pipe = pipeline("text-classification", truncation=True, max_length=512,
                         model=os.getenv("AI_MODEL", "openai-community/roberta-base-openai-detector"))
    return _pipe


def _sig(v):
    return 1 / (1 + math.exp(-v))


def detect_ai(sentences, lang):
    """English: RoBERTa detector. Other languages: weak stylometric heuristic (flagged as such)."""
    text = " ".join(sentences)
    if lang == "en" and os.getenv("USE_HF_AI_DETECTOR", "1") == "1":
        try:
            words = text.split()
            chunks = [" ".join(words[i:i + 250]) for i in range(0, len(words), 250)][:8]
            res = _hf()(chunks)
            probs = [r["score"] if r["label"].lower() in ("fake", "ai", "generated") else 1 - r["score"] for r in res]
            return {"probability": round(sum(probs) / len(probs), 4), "method": "roberta-base-openai-detector"}
        except Exception:
            pass
    lens = [len(s.split()) for s in sentences if s.split()]
    words = [w.lower() for w in text.split()]
    if len(lens) < 4 or not words:
        return {"probability": 0.5, "method": "heuristic (text too short, unreliable)"}
    burst = statistics.pstdev(lens) / (statistics.mean(lens) or 1)   # humans vary sentence length more
    ttr = len(set(words)) / len(words)
    p = 0.6 * _sig(4 * (0.45 - burst)) + 0.4 * _sig(6 * (0.55 - ttr))
    return {"probability": round(p, 4), "method": "heuristic (burstiness + lexical diversity, low reliability)"}
