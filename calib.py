# طبقة تعلّم من النتائج الفعلية: score.py يدرّبها وforecast.py يطبّقها
import numpy as np

KEYS_X = ("x_up", "x_dn", "x_both")
KEYS_MAX = ("max_up", "max_dn")
MIN_N = 60          # أقل عدد نتائج قبل أي معايرة
PRIOR_N = 150       # وزن تقدير المحاكاة الأصلي مقابل الفعلي
DIR_MIN_TEST = 150  # أقل عدد اختبارات مستقبلية قبل تفعيل نموذج الاتجاه
L2 = 20.0

def raw(b, k):
    """قيمة المحاكاة قبل المعايرة (تمنع معايرة المعايرة)"""
    return b.get("raw_" + k, b[k])

# ---------- ×3 ومجال المضاعف ----------
def fit_sim(data):
    """data = {m: [(المتوقع b, الفعلي a)]}"""
    out = {}
    for m, v in data.items():
        n = len(v)
        if n < MIN_N:
            continue
        w = n / (n + PRIOR_N)
        e = {"w": w}
        for k in KEYS_X:
            e[k] = w * float(np.mean([bool(a[k]) for _, a in v]) - np.mean([raw(b, k) for b, _ in v]))
        for k in KEYS_MAX:
            r = np.array([a[k] / raw(b, k)[1] for b, a in v])
            base = np.array([np.array(raw(b, k)) / raw(b, k)[1] for b, _ in v]).mean(0)
            e[k] = ((1 - w) * base + w * np.quantile(r, [0.25, 0.5, 0.75])).tolist()
        out[str(m)] = e
    return out

def apply_sim(sim, table, m):
    sim = dict(sim)
    for k in KEYS_X + KEYS_MAX:
        sim["raw_" + k] = sim[k]
    e = (table or {}).get(str(m))
    if not e:
        return sim
    for k in KEYS_X:
        sim[k] = float(np.clip(sim[k] + e[k], 0.01, 0.99))
    sim["x_both"] = min(sim["x_both"], sim["x_up"], sim["x_dn"])
    sim["x_both"] = max(sim["x_both"], sim["x_up"] + sim["x_dn"] - 1)
    for k in KEYS_MAX:
        med = sim[k][1]
        sim[k] = [round(float(max(med * f, 1.0)), 2) for f in e[k]]
    return sim

# ---------- الاتجاه ----------
def features(b, ob):
    votes = list(b.get("models", {}).values())
    g = lambda k: float((ob or {}).get(k, 0.0))
    return [1.0, float(np.mean(votes) - 0.5) * 4 if votes else 0.0, (b.get("raw_p_up", b["p_up"]) - 0.5) * 4,
            g("imb5"), g("imb20"), float(np.clip(g("micro_bps") * 50, -2, 2)), g("tb5") * 2, g("tb15") * 4]

def _fit(X, y):
    w = np.zeros(X.shape[1])
    for _ in range(25):
        p = 1 / (1 + np.exp(-X @ w))
        H = (X * (p * (1 - p))[:, None]).T @ X + L2 * np.eye(len(w))
        w -= np.linalg.solve(H, X.T @ (p - y) + L2 * w)
    return w

def fit_direction(samples):
    """samples = {m: [(t0 بالثواني, features, صعد؟)]}. يُفعَّل فقط إذا نجح على بيانات لاحقة لم يرها"""
    out, report = {}, []
    for m, v in sorted(samples.items()):
        v = sorted(v)
        t = np.array([s[0] for s in v])
        X = np.array([s[1] for s in v], float)
        y = np.array([s[2] for s in v], float)
        preds, truth = [], []
        for i in range(MIN_N, len(v)):
            past = t + 60 * m <= t[i]          # نتائج كانت معروفة وقت التوقع
            if past.sum() < MIN_N:
                continue
            preds.append(1 / (1 + np.exp(-X[i] @ _fit(X[past], y[past]))))
            truth.append(y[i])
        n = len(preds)
        if not n:
            continue
        p, q = np.clip(preds, 1e-6, 1 - 1e-6), np.array(truth)
        acc = float(np.mean((p > 0.5) == q))
        ll = -(q * np.log(p) + (1 - q) * np.log(1 - p))
        gain = np.log(2) - ll
        se = float(gain.std() / np.sqrt(n))
        on = bool(n >= DIR_MIN_TEST and acc > 0.5 and gain.mean() > 2 * se)
        report.append((m, n, acc, on))
        if on:
            out[str(m)] = _fit(X, y).tolist()
    return out, report

def apply_direction(p_up, b, ob, table, m):
    w = (table or {}).get(str(m))
    if not w:
        return p_up
    return float(1 / (1 + np.exp(-np.dot(features(b, ob), w))))
