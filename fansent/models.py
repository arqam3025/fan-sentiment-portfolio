"""Sentiment and emotion scorers behind one interface.

Every scorer returns a DataFrame with one probability column per class, a
predicted `label`, and, for sentiment, a continuous `score` = P(pos) - P(neg).

  VaderScorer      lexicon + rules, no training (classical baseline 1)
  TfidfLR          TF-IDF word+char n-grams -> logistic regression (classical baseline 2)
  HFScorer         pretrained Hugging Face transformer, used zero-shot
"""
import hashlib
import re

import numpy as np
import pandas as pd

from .config import PROC, SENTIMENTS


def _hf_clean(t):
    t = t.replace("<USER>", "@user").replace("<URL>", "http").replace("<EMAIL>", "email").replace("<PHONE>", "phone")
    t = re.sub(r"(?<!\w)@\w+", "@user", t)
    return re.sub(r"http\S+", "http", t)


class VaderScorer:
    name = "VADER"

    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self.a = SentimentIntensityAnalyzer()

    def predict(self, texts):
        c = np.array([self.a.polarity_scores(t)["compound"] for t in texts])
        lab = np.where(c >= 0.05, "positive", np.where(c <= -0.05, "negative", "neutral"))
        # pseudo-probabilities so VADER fits the same interface
        pos, neg = np.clip(c, 0, 1), np.clip(-c, 0, 1)
        return pd.DataFrame({"p_negative": neg, "p_neutral": 1 - pos - neg, "p_positive": pos,
                             "label": lab, "score": c})


class TfidfLR:
    def __init__(self, classes, name="TF-IDF+LR"):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline, make_union
        self.name, self.classes = name, list(classes)
        self.pipe = make_pipeline(
            make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                       TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True)),
            LogisticRegression(max_iter=2000, C=3.0, class_weight="balanced"))

    def fit(self, texts, labels):
        self.pipe.fit(list(texts), list(labels))
        return self

    def predict(self, texts):
        P = self.pipe.predict_proba(list(texts))
        cls = list(self.pipe.classes_)
        df = pd.DataFrame({f"p_{c}": P[:, cls.index(c)] if c in cls else 0.0 for c in self.classes})
        df["label"] = np.array(self.classes)[df.values.argmax(1)]
        if "p_positive" in df:
            df["score"] = df.p_positive - df.p_negative
        return df


class HFScorer:
    """Zero-shot inference with a pretrained transformer, with an on-disk cache."""

    def __init__(self, model_name, classes, name=None, batch_size=64, max_length=128):
        self.model_name, self.classes = model_name, list(classes)
        self.name = name or model_name.split("/")[-1]
        self.bs, self.maxlen = batch_size, max_length
        self._tok = self._model = None

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            self.device = "cuda" if torch.cuda.is_available() else "cpu"   # GPU optional; CPU gives near-identical scores
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).eval().to(self.device)
            id2l = self._model.config.id2label
            self._labels = [id2l[i].lower() for i in range(len(id2l))]

    def predict(self, texts, cache_key=None, verbose=True):
        texts = [_hf_clean(t) for t in texts]
        if cache_key:
            h = hashlib.md5(("\n".join(texts) + self.model_name).encode()).hexdigest()[:10]
            f = PROC / "cache" / f"{self.name}_{cache_key}_{h}.parquet"
            if f.exists():
                return pd.read_parquet(f)
        self._load()
        import torch
        out = []
        order = np.argsort([len(t) for t in texts])       # length-sorted batches are much faster
        for i in range(0, len(texts), self.bs):
            idx = order[i:i + self.bs]
            enc = self._tok([texts[j] for j in idx], padding=True, truncation=True,
                            max_length=self.maxlen, return_tensors="pt").to(self.device)
            with torch.no_grad():
                p = torch.softmax(self._model(**enc).logits.float(), -1).cpu().numpy()
            out.append((idx, p))
            if verbose and (i // self.bs) % 50 == 0:
                print(f"    {self.name}: {i:,}/{len(texts):,}", flush=True)
        P = np.zeros((len(texts), len(self._labels)))
        for idx, p in out:
            P[idx] = p
        df = pd.DataFrame({f"p_{c}": P[:, self._labels.index(c)] for c in self.classes})
        df["label"] = np.array(self.classes)[df.values.argmax(1)]
        if "p_positive" in df:
            df["score"] = df.p_positive - df.p_negative
        if cache_key:
            f.parent.mkdir(exist_ok=True)
            df.to_parquet(f, index=False)
        return df


def sentiment_transformer():
    from .config import SENT_MODEL
    return HFScorer(SENT_MODEL, SENTIMENTS, name="RoBERTa-tweets")


def emotion_transformer():
    from .config import EMO_MODEL, EMOTIONS
    return HFScorer(EMO_MODEL, EMOTIONS, name="DistilRoBERTa-emotion")
