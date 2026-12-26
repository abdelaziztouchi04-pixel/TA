# دراسة الفريمات: الفائز عند نهاية كل فترة + احتمال ظهور ×3 + أعلى مضاعف متوقع لكل اتجاه
# المضاعفات تُحسب من "سعر عادل" على مسارات محاكاة بتقلب وانجراف النماذج (ليست أسعار MEXC الفعلية)
import numpy as np, pandas as pd
from scipy.special import ndtr

PERIOD = 5                             # فترات متتالية: 0–5، 5–10، ... 25–30
FRAMES = [5, 10, 15, 20, 25, 30]       # دقيقة نهاية كل فترة من t0

def step(center, sd, m):
    """مركز وانحراف حركة الفترة وحدها (من سعر بدايتها إلى نهايتها). center وsd تراكميان من t0"""
    a = m - PERIOD
    if a == 0:
        return float(center[m - 1]), float(sd[m - 1])
    var = max(sd[m - 1] ** 2 - sd[a - 1] ** 2, 0.5 * sd[m - 1] ** 2 * PERIOD / m)   # حد أدنى إن اختلت المعايرة
    return float(center[m - 1] - center[a - 1]), float(np.sqrt(var))
TARGET_X = 3.0
FACTOR = 0.98          # مضاعف المنصة ≈ 0.98 / الاحتمال
CUTOFF_S = 60          # تُستبعد آخر دقيقة (فيها يصل الخاسر إلى مضاعف ضخم دائمًا فلا يفيد)
DT, PATHS = 5, 20000

def p_up(center_bps, sd_bps):
    return float(ndtr(center_bps / max(sd_bps, 1e-9)))

def simulate(minutes, x0, center_bps, sd_bps, seed=0):
    """x0 = لوغاريتم (السعر اللحظي / سعر الافتتاح) بنقاط الأساس"""
    rng = np.random.default_rng(seed)
    T = minutes * 60
    n = T // DT
    var_s = sd_bps ** 2 / (T - 40)                # تباين الثانية (متوسط الدقيقة الأخيرة يقلل التباين)
    mu_s = center_bps / T
    x = np.full(PATHS, float(x0))
    lo, hi = np.full(PATHS, 1.0), np.zeros(PATHS)
    for i in range(1, (T - CUTOFF_S) // DT + 1):
        x += mu_s * DT + rng.standard_normal(PATHS) * np.sqrt(var_s * DT)
        rem = T - i * DT
        p = ndtr((x + mu_s * rem) / np.sqrt(var_s * max(rem - 40, 10)))
        lo, hi = np.minimum(lo, p), np.maximum(hi, p)
    up = FACTOR / np.clip(lo, 0.01, 1)            # أعلى مضاعف للصاعد
    dn = FACTOR / np.clip(1 - hi, 0.01, 1)        # أعلى مضاعف للهابط
    low_up = FACTOR / np.clip(hi, 0.01, 0.99)     # أدنى مضاعف للصاعد
    low_dn = FACTOR / np.clip(1 - lo, 0.01, 0.99)
    q = lambda a: [round(float(v), 2) for v in np.quantile(a, [0.25, 0.5, 0.75])]
    return {"x_up": float((up >= TARGET_X).mean()), "x_dn": float((dn >= TARGET_X).mean()),
            "x_both": float(((up >= TARGET_X) & (dn >= TARGET_X)).mean()),
            "max_up": q(up), "max_dn": q(dn),
            "min_up": q(low_up), "min_dn": q(low_dn)}

def mults(p_up_list, p_dn_list):
    """المضاعف الأدنى والأعلى لكل اتجاه من قائمة أسعار"""
    c = lambda p: float(FACTOR / np.clip(p, 0.01, 0.99))
    return {"min_up": c(max(p_up_list)), "max_up": c(min(p_up_list)),
            "min_dn": c(max(p_dn_list)), "max_dn": c(min(p_dn_list))}

def actual_fair(minutes, x_sec, center_bps, sd_bps):
    """نفس معادلة المحاكاة على المسار الفعلي. x_sec[i] = لوغاريتم (السعر/الافتتاح) بعد i ثانية"""
    T = minutes * 60
    var_s, mu_s = sd_bps ** 2 / (T - 40), center_bps / T
    ps = []
    for s in range(DT, T - CUTOFF_S + 1, DT):
        rem = T - s
        ps.append(float(ndtr((x_sec[s - 1] + mu_s * rem) / np.sqrt(var_s * max(rem - 40, 10)))))
    return mults(ps, [1 - p for p in ps])

def p_agree(a, b, rho):
    """احتمال أن يتحرك الأصلان بنفس الإشارة (طبيعي ثنائي). a و b = المركز/الانحراف"""
    rho = float(np.clip(rho, -0.99, 0.99))
    z = np.linspace(-7, 7, 1401)
    w = np.exp(-z * z / 2); w /= w.sum()
    up2 = ndtr((b + rho * z) / np.sqrt(1 - rho * rho))      # احتمال صعود الثاني بشرط الأول
    first_up = z > -a
    return float((w * np.where(first_up, up2, 1 - up2)).sum())

def c_sd(rec, b):
    """مركز وانحراف الفترة (bps): من الدراسة، أو يُستنتجان من نطاق 90% للسجلات الأقدم"""
    if "sd" in b:
        return b["c"], b["sd"]
    i = b["m"] - 1
    return (float(np.log(rec["mid"][i] / rec["p0"]) * 1e4),
            float(np.log(rec["hi"][i] / rec["lo"][i]) / (2 * 1.65) * 1e4))

def period_path(xs, b):
    """مسار الفترة منسوبًا إلى سعر بدايتها (متوسط الدقيقة السابقة لها)، أو None إن لم يكتمل"""
    a = b.get("a", 0)
    part = xs.iloc[60 * a:60 * b["m"]]
    if a:
        part = part - xs.iloc[60 * a - 60:60 * a].mean()
    return None if (len(part) < 60 * (b["m"] - a) or part.isna().any()) else part.to_numpy()

def comparable(b):
    """الفترة الأولى، أو فترة محسوبة من سعر بدايتها. تُستبعد السجلات ذات التعريف القديم"""
    return b["m"] == PERIOD or bool(b.get("rel"))

def actual_record(rec, close, k):
    """الفعلي لكل فترة مكتملة. close = أسعار الثانية، k = معامل المعايرة على Chainlink"""
    t0 = pd.Timestamp(rec["t0"])
    base = close[(close.index >= t0 - pd.Timedelta(seconds=60)) & (close.index < t0)].mean()
    xs = np.log(close.reindex(pd.date_range(t0, periods=1800, freq="1s")).ffill(limit=30) / base) * 1e4
    out = {}
    for b in filter(comparable, rec.get("study_b", [])):
        part = period_path(xs, b)
        if part is None:
            continue
        a = actual_fair(len(part) // 60, part, *c_sd(rec, b))
        a["x_up"], a["x_dn"] = a["max_up"] >= TARGET_X, a["max_dn"] >= TARGET_X
        a["x_both"] = a["x_up"] and a["x_dn"]
        out[b["m"]] = a
    return out
