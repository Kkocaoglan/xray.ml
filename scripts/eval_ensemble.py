# scripts/eval_ensemble.py
# =============================
# ROC/PR, Confusion Matrix, metrics.json
# Threshold (Youden & F1)
# Temperature scaling (calib.json)
# Reliability diagram
# Girdi: --logits .npy, --labels .npy
# =============================

import argparse, json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_curve, auc, precision_recall_curve, average_precision_score,
    confusion_matrix, classification_report, brier_score_loss
)
from sklearn.calibration import calibration_curve

REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)
CALIB_PATH = Path("calib.json")
THR_PATH = Path("threshold.json")


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> float:
    # Basit grid-search: T in [0.5, 3.0]
    best_T, best_nll = 1.0, 1e9
    for T in np.linspace(0.5, 3.0, 26):
        p = sigmoid(logits / T)
        eps = 1e-7
        nll = -np.mean(labels * np.log(p + eps) + (1 - labels) * np.log(1 - p + eps))
        if nll < best_nll:
            best_nll, best_T = nll, T
    return float(best_T)


def find_threshold(y_true, y_prob):
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    youden = tpr - fpr
    t_youden = thr[np.argmax(youden)]
    # F1 için grid
    best_f1, t_f1 = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 19):
        y_pred = (y_prob >= t).astype(int)
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        prec = tp / (tp + fp + 1e-7)
        rec = tp / (tp + fn + 1e-7)
        f1 = 2 * prec * rec / (prec + rec + 1e-7)
        if f1 > best_f1:
            best_f1, t_f1 = f1, t
    return float(t_youden), float(t_f1)


def plot_reliability(y_true, y_prob, out_png):
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10, strategy="uniform")
    plt.figure()
    plt.plot([0, 1], [0, 1], "--", lw=1)
    plt.plot(prob_pred, prob_true, marker="o")
    plt.xlabel("Predicted probability")
    plt.ylabel("Empirical probability")
    plt.title("Reliability diagram")
    plt.savefig(out_png, bbox_inches="tight", dpi=150)
    plt.close()


def plot_confusion_matrix_matplotlib(cm: np.ndarray, out_png: Path):
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["normal", "fracture"])
    plt.yticks(tick_marks, ["normal", "fracture"])
    th = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > th else "black"
            )
    plt.ylabel("True")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close()


def main(a):
    logits = np.load(a.logits)
    labels = np.load(a.labels).astype(int)

    # --- Platt scaling (logistic regression on logits) ---
    from sklearn.linear_model import LogisticRegression

    logits_arr = logits.astype(np.float64).reshape(-1, 1)  # [N,1]
    labels_arr = labels.astype(int)

    clf = LogisticRegression(max_iter=2000).fit(logits_arr, labels_arr)
    a_platt = float(clf.coef_[0][0])
    b_platt = float(clf.intercept_[0])

    # calib.json yaz (Platt)
    with open("calib.json", "w", encoding="utf-8") as f:
        json.dump({"type": "platt", "a": a_platt, "b": b_platt}, f, indent=2)
    print(f"[calib] Platt a={a_platt:.4f}, b={b_platt:.4f} -> calib.json")

    # Temperature scaling
    T = temperature_scaling(logits, labels)
    probs = sigmoid(logits / T)

    # Metrikler
    fpr, tpr, thr = roc_curve(labels, probs)
    roc_auc = auc(fpr, tpr)
    prec, rec, _ = precision_recall_curve(labels, probs)
    ap = average_precision_score(labels, probs)

    t_youden, t_f1 = find_threshold(labels, probs)

    y_pred = (probs >= t_youden).astype(int)
    cm = confusion_matrix(labels, y_pred)
    cls_report = classification_report(
        labels, y_pred, target_names=["normal", "fracture"], output_dict=True
    )
    brier = brier_score_loss(labels, probs)

    # Grafikleri kaydet
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"ROC AUC={roc_auc:.3f}")
    plt.savefig(REPORT_DIR / "roc_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    plt.plot(rec, prec)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"PR AP={ap:.3f}")
    plt.savefig(REPORT_DIR / "pr_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    plot_reliability(labels, probs, REPORT_DIR / "reliability.png")
    plot_confusion_matrix_matplotlib(cm, REPORT_DIR / "confusion_matrix.png")

    metrics = {
        "roc_auc": float(roc_auc),
        "pr_ap": float(ap),
        "brier": float(brier),
        "threshold_youden": float(t_youden),
        "threshold_f1": float(t_f1),
        "classification_report": cls_report,
        "temperature": float(T),
    }
    (REPORT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # UI’nin okuyacağı dosyalar
    THR_PATH.write_text(json.dumps({"threshold": float(t_youden)}))
    CALIB_PATH.write_text(json.dumps({"temperature": float(T)}))

    print("Saved:", REPORT_DIR)
    print("threshold.json and calib.json updated.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits", type=str, required=True, help="Val logits .npy (sigmoid öncesi)")
    ap.add_argument("--labels", type=str, required=True, help="Val labels .npy (0/1)")
    main(ap.parse_args())
