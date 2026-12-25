import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, brier_score_loss)


def threshold(y, scores):
    # Validation only. Prefer the cutoff closest to 0.5 in a tie.
    return max([i / 100 for i in range(1, 100)],
               key=lambda t: (f1_score(y, np.asarray(scores) >= t, average="macro"),
                              -abs(t - .5)))


def measure(y, scores, cutoff):
    pred = np.asarray(scores) >= cutoff
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), macro_f1=float(f1_score(y, pred, average="macro")),
                precision=float(precision_score(y, pred, zero_division=0)),
                recall=float(recall_score(y, pred)), false_positive_rate=float(fp / (tn + fp)),
                average_precision=float(average_precision_score(y, scores)),
                brier=float(brier_score_loss(y, scores)), tn=int(tn), fp=int(fp),
                fn=int(fn), tp=int(tp))


def evaluate(data, predict):
    def labels(rows):
        return [r["label"] for r in rows]

    val = data["validation"]
    cutoff = threshold(labels(val), predict(val))
    result = {"cutoff": cutoff}
    for split in ("test", "challenge"):
        rows = data[split]
        scores = np.asarray(predict(rows))
        result[split] = measure(labels(rows), scores, cutoff)
        if split in ("test", "challenge"):
            for lang in sorted({r["language"] for r in rows}):
                mask = np.array([r["language"] == lang for r in rows])
                if len(set(np.array(labels(rows))[mask])) < 2:
                    continue
                result[lang if split == "challenge" else "test_" + lang] = measure(np.array(labels(rows))[mask], scores[mask], cutoff)
    return result
