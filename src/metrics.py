import numpy as np
def accuracy_score_np(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float((y_true == y_pred).mean())
def confusion_matrix_np(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tn = np.sum((y_true==0)&(y_pred==0)); fp = np.sum((y_true==0)&(y_pred==1))
    fn = np.sum((y_true==1)&(y_pred==0)); tp = np.sum((y_true==1)&(y_pred==1))
    return np.array([[tn, fp],[fn, tp]])
def classification_report_np(y_true, y_pred, labels=("fracture","normal")):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred); rows=[]
    for i,name in enumerate(labels):
        tp = np.sum((y_true==i)&(y_pred==i)); fp = np.sum((y_true!=i)&(y_pred==i)); fn = np.sum((y_true==i)&(y_pred!=i))
        prec = tp/(tp+fp+1e-12); rec = tp/(tp+fn+1e-12); f1 = 2*prec*rec/(prec+rec+1e-12); sup = int(np.sum(y_true==i))
        rows.append((name,prec,rec,f1,sup))
    return rows
def roc_auc_score_np(y_true, y_score):
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    pos = (y_true==1).sum(); neg = (y_true==0).sum()
    if pos==0 or neg==0: return float("nan")
    order = np.argsort(-y_score); y = y_true[order].astype(int)
    tps = np.cumsum(y==1); fps = np.cumsum(y==0)
    tpr = tps/pos; fpr = fps/neg
    return float(np.trapz(tpr, fpr))
