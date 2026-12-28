# توقع متعدد النماذج للبيتكوين: Timestral + Chronos-2 + TimesFM-3 + T0-gamma + (GARCH + GBM-Q + TiRex + Kronos) ثم دمجها بأوزان
# الأوزان ومعاير النطاق والتقليص تُقرأ من data/weights.json (يكتبه score.py من أداء التوقعات السابقة)، وبدونه يكون الدمج بالتساوي.
# كل نموذج مستقل (try/except)، والمتوسط يُحسب من النماذج التي نجحت فقط.
# الآفاق: 5، 10، ... 60 دقيقة (شموع دقيقة من Yahoo). سياق أقصى لكل نموذج ضمن ما تتيحه البيانات (نحو 7 أيام).
import json, os, shutil, time, traceback
os.environ["HF_HUB_DISABLE_XET"] = "1"
import numpy as np, pandas as pd
import torch
import models_extra as mx
import data_feed as feed
import frames as fr
import calib

HF_CACHE = os.path.abspath("hf_cache")          # أوزان Timestral
HIST = "data/forecast_history_twap.jsonl"
os.makedirs("data", exist_ok=True)

TICKER = "BTC-USD"
DAYS = 10              # أيام شموع الثانية
ALIGN_MIN = 5          # يبدأ التوقع عند حدّ 5 دقائق ليطابق فريمات السوق
LABEL = "بيتكوين — TWAP 60 ثانية (مثل تسوية السوق)"
STEP_MIN = 1
REPORT = [2 * k for k in range(1, 11)]        # الدراسة 1: كل دقيقتين حتى 20
HORIZONS = sorted(set(REPORT) | set(fr.FRAMES))  # مع فترات دراسة الفريمات حتى 30
STEPS = [m // STEP_MIN for m in HORIZONS]
H, SCALE = max(STEPS), 1e4
# أقصى سياق لكل نموذج بالشموع. الحد الفعلي = الأصغر بين هذا الرقم وما تتيحه بيانات Yahoo (نحو 7 أيام ≈ 10 آلاف شمعة)
CTX_MAX = {"Timestral": 32768,   # حد Timestral المعتمد في دفترك الأول
           "Chronos-2": 8192,    # أقصى سياق موثّق لـ Chronos-2
           "TimesFM-3": 2048,    # أقصى سياق تذكره وثائق Google لـ TimesFM-3
           "T0-gamma": 32768,    # لم أجد حدًا موثّقًا لـ T0-gamma
           **mx.CTX_EXTRA}       # GARCH / GBM-Q / TiRex / Kronos
ENABLED = ["Timestral", "Chronos-2", "TimesFM-3", "T0-gamma", "GARCH", "GBM-Q", "TiRex", "Kronos",
           "DVOL-RW", "Chronos-2@5m", "TiRex@5m"]   # TimesFM-3 ترخيصه غير تجاري: احذفه من القائمة عند أي استخدام تجاري
SHRINK = 0.5             # نسبة الأخذ من انحراف متوسط النماذج عن السعر الحالي (1 = كما هو)
Z90 = 1.65               # مضاعف نطاق 90% (يُعاد ضبطه لاحقًا من نتائج التحقق)
Z_10_90 = 2.5631         # الفرق بين الكوانتايل 0.9 و0.1 بوحدة الانحراف المعياري للتوزيع الطبيعي
K_EXT = float(np.sqrt(2 / np.pi))   # متوسط أقصى/أدنى مسار عشوائي = 0.8 × الانحراف المعياري
LV3 = [0.1, 0.5, 0.9]    # الشبكة المشتركة بين كل النماذج
FREQ = f"{STEP_MIN}min"
STEP = pd.Timedelta(minutes=STEP_MIN)
LOCAL_TZ = "Africa/Algiers"
SPIKE_BPS = 300
SETTLE_SEC = 3
FRESH_TIMEOUT = 90

out_md = []
def say(s=""):
    print(s, flush=True)

WEIGHTS_FILE = "data/weights_twap.json"
def load_weights():
    try:
        with open(WEIGHTS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def md_table(df, idx):
    cols = [idx] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [f"{v:,.2f}" if isinstance(v, float) else str(v) for v in r]) + " |")
    return "\n".join(lines)

def write_summary():
    p = os.environ.get("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.write("\n".join(out_md) + "\n")

def to_np(x):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64)

# ---------- محوّلات النماذج: كل محوّل يعيد دالة predict(y_nan, y_fill, tk) ترجع مصفوفة (H, 3) = كوانتايلات 0.1/0.5/0.9 ----------
def cache_state(d):
    sizes = []
    for r, _, fs in os.walk(d):
        for f in fs:
            if f.endswith(".safetensors"):
                try: sizes.append(os.path.getsize(os.path.join(r, f)))
                except OSError: sizes.append(0)
    if not sizes: return "empty"
    return "ok" if max(sizes) > 50_000_000 else "bad"

def load_timestral():
    from timestral import TimestralForecaster
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    for i in (1, 2):
        try:
            if cache_state(HF_CACHE) == "bad":
                shutil.rmtree(HF_CACHE, ignore_errors=True)
            os.makedirs(HF_CACHE, exist_ok=True)
            model = TimestralForecaster.from_pretrained("mistralai/Timestral-209M", device=device, cache_dir=HF_CACHE)
            if cache_state(HF_CACHE) == "bad":
                raise RuntimeError("ملف الأوزان ناقص بعد التحميل")
            break
        except Exception as e:
            say(f"Timestral محاولة {i} فشلت: {type(e).__name__}: {e}")
            shutil.rmtree(HF_CACHE, ignore_errors=True)
            model = None
    assert model is not None, "تعذر تحميل Timestral"
    def predict(y_nan, y_fill, tk):
        fc = model.forecast(y_nan[None, None, :], prediction_length=H, known_covariates=tk[None])
        Q = to_np(fc.quantiles)[0, 0]
        LV = np.array(fc.quantile_levels, dtype=float)
        assert Q.shape == (H, 21) and len(LV) == 21, Q.shape
        return Q[:, [int(np.argmin(abs(LV - q))) for q in LV3]]
    return predict

def load_chronos2():
    from chronos import Chronos2Pipeline
    pipe = mx.get_chronos2()          # نسخة مشتركة مع Chronos-2@5m (تُحمَّل مرة واحدة)
    def predict(y_nan, y_fill, tk):
        x = torch.tensor(y_fill, dtype=torch.float32)[None, None, :]
        q, _ = pipe.predict_quantiles(x, prediction_length=H, quantile_levels=LV3)
        return to_np(q[0])[0]
    return predict

def load_timesfm3():
    from timesfm3 import TimesFM3Evaluator, ModelConfig
    fc = TimesFM3Evaluator(ModelConfig(checkpoint_path="google/timesfm-3.0-pytorch", per_core_batch_size=1, device="cpu"))
    def predict(y_nan, y_fill, tk):
        o = list(fc.predict_batch([y_fill], horizon=H, return_quantiles=True, use_symmetric_averaging=False))[0]
        return np.asarray(o.quantiles, dtype=np.float64)[:, [0, 4, 8]]      # المستويات 0.1 و0.5 و0.9
    return predict

def load_t0():
    from t0 import T0Forecaster
    model = T0Forecaster.from_pretrained("theforecastingcompany/t0-gamma").eval()
    def predict(y_nan, y_fill, tk):
        out = model.predict(y_fill[None, :], horizon=H, quantile_levels=LV3)
        return to_np(out.quantiles)[0]
    return predict

LOADERS = {"Timestral": load_timestral, "Chronos-2": load_chronos2, "TimesFM-3": load_timesfm3, "T0-gamma": load_t0}
LOADERS.update(mx.LOADERS_EXTRA)

# ---------- تحميل النماذج (قبل انتظار إغلاق الدقيقة، حتى لا يتأخر التوقع) ----------
say(f"\n{'='*50}\n  {LABEL}\n{'='*50}")
out_md.append(f"## توقع متعدد النماذج — {LABEL}\n")
predictors, load_s, failed = {}, {}, {}
for name in ENABLED:
    t = time.time()
    try:
        predictors[name] = LOADERS[name]()
        load_s[name] = time.time() - t
        say(f"✅ {name} جاهز ({load_s[name]:.1f} ثانية)")
    except Exception as e:
        failed[name] = f"تحميل: {type(e).__name__}: {str(e)[:150]}"
        say(f"❌ {name} فشل التحميل:\n{traceback.format_exc()}")
assert predictors, "لم يُحمَّل أي نموذج"

# ---------- أدوات البيانات ----------
def time_feats(ix):
    tod = (ix.hour.values * 60 + ix.minute.values) / 1440
    d = ix.dayofweek.values
    return np.stack([np.sin(2*np.pi*tod), np.cos(2*np.pi*tod),
                     np.sin(2*np.pi*d/7), np.cos(2*np.pi*d/7)]).astype(np.float32)

DVOL, DVOL_LAST = None, None
try:
    DVOL, DVOL_LAST = mx.get_dvol(days=30)
    say(f"DVOL: آخر قيمة {DVOL_LAST:.2f}%")
except Exception as e:
    say(f"تعذر جلب DVOL (يتوقف DVOL-RW ويكمل الباقي): {type(e).__name__}: {str(e)[:350]}")

# التاريخ الطويل أولًا، ثم ننتظر حدّ 5 دقائق ونكمل الثواني الأخيرة
start = int(time.time()) - DAYS * 86400
start -= start % 60
SEC = feed.seconds(start, int(time.time()) // 60 * 60)
ESEC = feed.seconds(start, int(time.time()) // 60 * 60, "ETHUSDT")
EDVOL, EDVOL_LAST = None, None
try:
    EDVOL, EDVOL_LAST = mx.get_dvol(days=30, currency="ETH")
except Exception as e:
    say(f"تعذر جلب DVOL للإيثيريوم: {type(e).__name__}")
boundary = (int(time.time()) // (ALIGN_MIN * 60) + 1) * ALIGN_MIN * 60
say(f"انتظار بداية الفريم ({boundary - time.time():.0f} ثانية)...")
time.sleep(max(boundary - time.time() + SETTLE_SEC, 0))
tail = feed.seconds(int(SEC.index[-1].timestamp()) - 120, boundary)
SEC = pd.concat([SEC, tail])
SEC = SEC[~SEC.index.duplicated(keep="last")].sort_index()
ESEC = pd.concat([ESEC, feed.seconds(int(ESEC.index[-1].timestamp()) - 120, boundary, "ETHUSDT")])
ESEC = ESEC[~ESEC.index.duplicated(keep="last")].sort_index()
mins = feed.minutes(SEC)
K, n_anchor = feed.calibration(mins)
say(f"المعايرة على Chainlink: ×{K:.6f} من {n_anchor} نقطة رسمية")
if not n_anchor:
    say("⚠️ لم تتوفر قيم Chainlink؛ المستوى هو سعر Binance (USDT) بلا معايرة.")
mins = feed.scale(mins, K)

# ---------- البيانات ----------
raw = mins[["Open", "High", "Low", "Close", "Volume"]]
now_utc = pd.Timestamp.now(tz="UTC")
raw = raw.reindex(pd.date_range(raw.index[0], raw.index[-1], freq=FREQ))
bad = (raw["Low"] <= 0) | (raw["High"] < raw["Low"]) | (raw["Close"] <= 0)
raw.loc[bad, :] = np.nan
ret = np.log(raw["Close"]).diff() * SCALE
spike = ret.abs() > SPIKE_BPS
ret[spike] = np.nan
qual = (f"جودة البيانات: {int(bad.sum())} شمعة معيبة | {int(spike.sum())} قفزة شاذة | "
        f"{int(raw['Close'].isna().sum())} فجوة")
say(qual)
raw, ret = raw.iloc[1:], ret.iloc[1:]

t0 = raw.index[-1] + STEP
elapsed_min = (now_utc - t0).total_seconds() / 60
say(f"مضى {elapsed_min:.1f} دقيقة على t0 حتى لحظة التشغيل.")
warn = None
already_done = [m for m in HORIZONS if m <= elapsed_min]
if already_done:
    warn = "⚠️ نوافذ انتهت أصلًا قبل صدور التوقع (البيانات أو النماذج تأخرت): " + " ، ".join(f"+{m}د" for m in already_done)
elif elapsed_min > 2:
    warn = "⚠️ التشغيل متأخر؛ جزء من الأفق الأول قد يكون مضى قبل صدور التوقع."
if warn:
    say(warn)

ext_idx = raw.index.append(pd.date_range(t0, periods=H, freq=FREQ))
y_all = ret.to_numpy(np.float32)
TK_all = time_feats(ext_idx)
n = len(y_all)
ctx_used = {k: min(n, CTX_MAX[k]) for k in predictors}
say("السياق المستخدم (شموع): " + " | ".join(f"{k} {v:,} (~{v / 1440:.1f} يوم)" for k, v in ctx_used.items()))

# ---------- توقع كل نموذج على حدة ----------
P0 = feed.official(int(t0.timestamp())) or float(raw["Close"].dropna().iloc[-1])   # سعر افتتاح الفريم
SPOT = float(SEC["Close"].iloc[-1]) * K
px = lambda r: P0 * np.exp(r / SCALE)
# أحدث شموع Binance + لقطة دفتر الأوامر وتدفق الأوامر (تُحفظ مع التوقع لاختبار قيمتها لاحقًا في score.py)
BN = mins[mins.index <= raw.index[-1]]
OB = {}
try:
    OB.update(mx.flow_snapshot(BN))
    OB.update(mx.get_orderbook_features())
except Exception as e:
    say(f"تعذر جلب دفتر الأوامر: {type(e).__name__}: {str(e)[:100]}")
mx.DATA.update(raw=raw, long=raw, P0=P0, t0=t0, H=H,
               HORIZONS=HORIZONS, STEPS=STEPS, STEP_MIN=STEP_MIN,   # نماذج OHLCV/التاريخ الأطول تقرؤها من هنا
               bn=BN, dvol=DVOL, dvol_last=DVOL_LAST)
cum, csd_m, pred_s = {}, {}, {}
for name, predict in predictors.items():
    t = time.time()
    try:
        c = ctx_used[name]
        y_nan_k = y_all[n - c:n]
        y_fill_k = np.nan_to_num(y_nan_k, nan=0.0).astype(np.float32)      # النماذج الجديدة تتغذى بنسخة بلا فراغات
        Q = np.asarray(predict(y_nan_k, y_fill_k, TK_all[:, n - c:n + H]), dtype=np.float64)
        assert Q.shape == (H, 3) and np.all(np.isfinite(Q)), f"شكل/قيم غير سليمة {Q.shape}"
        Q = np.sort(Q, axis=1)                                  # منع تقاطع الكوانتايلات
        sig = np.maximum((Q[:, 2] - Q[:, 0]) / Z_10_90, 1e-6)
        if getattr(predict, "cumulative", False):               # نماذج تُخرج عوائد تراكمية مباشرة (GARCH/GBM-Q/Kronos)
            cum[name] = Q[:, 1]
            csd_m[name] = sig
        else:                                                   # نماذج تُخرج عائد كل خطوة: نجمع الوسيط، ونجمع التباين
            cum[name] = np.cumsum(Q[:, 1])
            csd_m[name] = np.sqrt(np.cumsum(sig ** 2))
        pred_s[name] = time.time() - t
        say(f"✅ {name}: {pred_s[name]:.1f} ثانية")
    except Exception as e:
        failed[name] = f"توقع: {type(e).__name__}: {str(e)[:150]}"
        say(f"❌ {name} فشل التوقع:\n{traceback.format_exc()}")
assert cum, "لم ينجح أي نموذج في التوقع"
used = list(cum.keys())
done_after_min = (pd.Timestamp.now(tz="UTC") - t0).total_seconds() / 60

def build(center, csd):
    # مراكز وانحرافات تراكمية (bps) إلى أسعار ونطاقات وأدنى/أعلى متوقع
    return {"mid": px(center), "lo": px(center - Z90 * csd), "hi": px(center + Z90 * csd),
            "emin": px(center / 2 - K_EXT * csd), "emax": px(center / 2 + K_EXT * csd)}

def table(res):
    rows = []
    for m, s in zip(REPORT, REPORT):
        rows.append({"الأفق": f"+{m}د",
                     "متوسط السعر المتوقع": round(float(res["mid"][:s].mean()), 2),
                     "آخر سعر متوقع": round(float(res["mid"][s - 1]), 2),
                     "أدنى محتمل (90%)": round(float(res["lo"][s - 1]), 2),
                     "أعلى محتمل (90%)": round(float(res["hi"][s - 1]), 2),
                     "أدنى سعر متوقع": round(float(res["emin"][s - 1]), 2),
                     "أعلى سعر متوقع": round(float(res["emax"][s - 1]), 2)})
    return pd.DataFrame(rows).set_index("الأفق")

# مخرجات كل نموذج كما هي (بلا تقليص)
per_model = {k: build(cum[k], csd_m[k]) for k in used}

# الدمج: متوسط موزون لمراكز النماذج، وتباين = متوسط موزون للتباينات + تباين المراكز (يتسع النطاق إذا اختلفت النماذج)
# الأوزان/معاير النطاق/التقليص من data/weights.json إن وُجد (نموذج بلا وزن مسجَّل يأخذ متوسط الأوزان المعروفة)
WD = load_weights()
wm = WD.get("weights", {})
wmh = WD.get("weights_h", {})                           # أوزان لكل أفق (قائمة من 12 قيمة لكل نموذج) إن وُجدت
def _wrow(k):
    if k in wmh and len(wmh[k]) == len(STEPS):
        return np.interp(np.arange(1, H + 1), STEPS, wmh[k])
    if k in wm:
        return np.full(H, float(wm[k]))
    return None
rows_w = [_wrow(k) for k in used]
known = [r for r in rows_w if r is not None]
dflt_row = np.mean(known, axis=0) if known else np.ones(H)    # نموذج جديد بلا سجل يأخذ متوسط الأوزان المعروفة
Wm = np.stack([r if r is not None else dflt_row for r in rows_w])           # (النماذج، الخطوات)
Wm = Wm / Wm.sum(0, keepdims=True)
w = Wm.mean(1)                                          # للعرض والتسجيل
shrink = float(WD.get("shrink", SHRINK))
sc_pts = WD.get("sigma_scale")
sig_scale = (np.interp(np.arange(1, H + 1), STEPS, sc_pts) if sc_pts and len(sc_pts) == len(STEPS) else np.ones(H))
C = np.stack([cum[k] for k in used])
S2 = np.stack([csd_m[k] ** 2 for k in used])
center_raw = (Wm * C).sum(0)
csd_e = np.sqrt((Wm * S2).sum(0) + (Wm * (C - center_raw) ** 2).sum(0))
final = build(shrink * center_raw, csd_e * sig_scale)

# ---------- العرض ----------
head = (f"السعر الحالي: {P0:,.2f} عند t0 = {t0:%Y-%m-%d %H:%M:%S} UTC "
        f"(= {t0.tz_convert(LOCAL_TZ):%H:%M:%S} بتوقيت الجزائر)")
say("\n" + head)
df_final = table(final)
say(df_final.to_string())

out_md.append(f"**{head}**\n")
for k in used:
    out_md.append(f"\n### نموذج {k} (مخرجاته كما هي، قبل التقليص)\n")
    out_md.append(md_table(table(per_model[k]), "الأفق"))
out_md.append(f"\n### الجدول الجامع: المتوسط النهائي لـ {len(used)} نماذج ({'، '.join(used)}) بعد التقليص {int(shrink*100)}%\n")
out_md.append(md_table(df_final, "الأفق"))

out_md.append(f"\n{qual}")
times = " ، ".join(f"{k}: تحميل {load_s.get(k, 0):.0f}ث وتوقع {pred_s.get(k, 0):.1f}ث" for k in used)
out_md.append(f"\nالنماذج المشاركة: {len(used)} من {len(ENABLED)} | {times}")
if failed:
    out_md.append("\n⚠️ نماذج لم تشارك: " + " | ".join(f"{k} ({v})" for k, v in failed.items()))
out_md.append("\nأوزان الدمج: " + " ، ".join(f"{k} {x:.2f}" for k, x in zip(used, w))
              + (f" | من weights.json ({WD.get('n_records', '?')} توقعًا مقيَّمًا)" if WD else " | متساوية (لا يوجد weights.json بعد)")
              + f" | معاير النطاق عند 30د: ×{sig_scale[-1]:.2f}")
if OB:
    out_md.append("\nلقطة السوق (تُحفظ للاختبار لاحقًا): " + " ، ".join(f"{k}={v}" for k, v in OB.items()))
out_md.append("\nالشموع المستخدمة: " + " ، ".join(f"{k} {ctx_used[k]:,} (~{ctx_used[k] / 1440:.1f} يوم)" for k in used))
out_md.append(f"\nالإعدادات: النهائي = متوسط النماذج × {int(shrink*100)}% (تقليص) | بدء التوقع بعد {elapsed_min:.1f} دقيقة من t0 واكتماله بعد {done_after_min:.1f} دقيقة")
if warn:
    out_md.append(f"\n{warn}")
out_md.append("\n> \"متوسط السعر المتوقع\" = متوسط الأسعار المتوقعة داخل الفترة. \"آخر سعر متوقع\" = السعر عند انتهائها. "
              "\"أدنى/أعلى سعر متوقع\" = تقدير تقريبي لمتوسط أدنى وأعلى سعر خلال الفترة. نطاق 90% يتسع إذا اختلفت النماذج. ليس نصيحة مالية.")

# ---------- الدراسة 2: الفائز عند نهاية كل فترة والمضاعفات ----------
# تقدّم السعر اللحظي على متوسط آخر 60 ثانية (سعر الافتتاح): معلوم عند t0 ويؤثر في الفائز. من Binance وحده فلا يتأثر بفرق المنصتين
lead = lambda s: float(np.log(s["Close"].iloc[-1] / s["Close"].iloc[-60:].mean()) * SCALE)
x0, ex0 = lead(SEC), lead(ESEC)
say(f"تقدم السعر على الافتتاح عند t0: BTC {x0:+.2f} bps | ETH {ex0:+.2f} bps")
final_c, final_sd = shrink * center_raw, csd_e * sig_scale
clock = lambda m: (t0 + pd.Timedelta(minutes=m)).tz_convert(LOCAL_TZ).strftime("%H:%M")
period = lambda m: f"{clock(m - fr.PERIOD)}→{clock(m)}"

def lead_of(m, lead0):
    return lead0 if m == fr.PERIOD else 0.0      # تقدم السعر معلوم للفترة الأولى فقط

def p_btc(m):
    c, s = fr.step(final_c, final_sd, m)
    return fr.p_up(lead_of(m, x0) + c, s)
name_of = lambda p: "محايد" if abs(p - 0.5) < 0.005 else ("صاعد" if p > 0.5 else "هابط")
say("\nالبيتكوين (قبل نموذج الاتجاه): " + " | ".join(f"{period(m)} {name_of(p_btc(m))} {p_btc(m):.0%}" for m in fr.FRAMES))

# ---------- نفس النماذج على الإيثيريوم ----------
emins = feed.minutes(ESEC)
EK, e_anchor = feed.calibration(emins, coin="eth")
emins = feed.scale(emins, EK)
eraw = emins[["Open", "High", "Low", "Close", "Volume"]].reindex(raw.index)
eret = np.log(eraw["Close"]).diff() * SCALE
eret[eret.abs() > SPIKE_BPS] = np.nan
e_y = eret.to_numpy(np.float32)
E_P0 = feed.official(int(t0.timestamp()), "eth") or float(eraw["Close"].dropna().iloc[-1])
mx.DATA.update(raw=eraw, long=eraw, bn=emins[emins.index <= raw.index[-1]], P0=E_P0, dvol=EDVOL, dvol_last=EDVOL_LAST)
e_cum, e_sd = {}, {}
for name in used:
    try:
        c = ctx_used[name]
        yk = e_y[n - c:n]
        Q = np.sort(np.asarray(predictors[name](yk, np.nan_to_num(yk).astype(np.float32), TK_all[:, n - c:n + H]), dtype=np.float64), axis=1)
        assert Q.shape == (H, 3) and np.all(np.isfinite(Q))
        sig = np.maximum((Q[:, 2] - Q[:, 0]) / Z_10_90, 1e-6)
        cumul = getattr(predictors[name], "cumulative", False)
        e_cum[name] = Q[:, 1] if cumul else np.cumsum(Q[:, 1])
        e_sd[name] = sig if cumul else np.sqrt(np.cumsum(sig ** 2))
    except Exception as ex:
        say(f"❌ {name} فشل على الإيثيريوم: {type(ex).__name__}: {str(ex)[:100]}")
assert e_cum, "لم ينجح أي نموذج على الإيثيريوم"
EW = np.stack([Wm[used.index(k)] for k in e_cum]); EW = EW / EW.sum(0, keepdims=True)
EC = np.stack(list(e_cum.values()))
e_center = (EW * EC).sum(0)
e_csd = np.sqrt((EW * np.stack([v ** 2 for v in e_sd.values()])).sum(0) + (EW * (EC - e_center) ** 2).sum(0))

def rho_h(m):
    """ارتباط عوائد m دقيقة بين العملتين خلال فترة البيانات"""
    a = np.log(mins["Close"]).diff(m).iloc[::-m]
    b = np.log(emins["Close"]).diff(m).iloc[::-m]
    return float(a.corr(b))

STUDY_B, rows, rows_m, rows_e = [], [], [], []
rng_txt = lambda lo, hi: f"×{lo[1]:.2f} → ×{hi[1]:.1f}"
q_txt = lambda q: f"{q[0]:.2f}–{q[2]:.2f}"
for m in fr.FRAMES:
    a = m - fr.PERIOD
    ld, eld = lead_of(m, x0), lead_of(m, ex0)
    c, s = fr.step(final_c, final_sd, m)
    ec, es = fr.step(shrink * e_center, e_csd * sig_scale, m)
    p_raw = p_btc(m)
    votes = {k: fr.p_up(ld + fr.step(cum[k], csd_m[k], m)[0], fr.step(cum[k], csd_m[k], m)[1]) for k in used}
    directional = [v for v in votes.values() if abs(v - 0.5) > 0.005]   # النماذج بلا اتجاه لا تصوّت
    nu = sum(v > 0.5 for v in directional)
    p = calib.apply_direction(p_raw, {"p_up": p_raw, "models": votes}, OB, WD.get("direction"), m)
    sim = calib.apply_sim(fr.simulate(fr.PERIOD, ld, c, s, seed=m), WD.get("sim_cal"), m)
    rho = rho_h(fr.PERIOD)
    agree = fr.p_agree((ld + c) / s, (eld + ec) / es, rho)
    e_votes = {k: fr.p_up(eld + fr.step(e_cum[k], e_sd[k], m)[0], fr.step(e_cum[k], e_sd[k], m)[1]) for k in e_cum}
    both = [(votes[k] > 0.5) == (e_votes[k] > 0.5) for k in e_cum
            if abs(votes[k] - 0.5) > 0.005 and abs(e_votes[k] - 0.5) > 0.005]
    start_price = float(P0 * np.exp((final_c[a - 1] if a else 0.0) / SCALE))   # للعرض فقط
    STUDY_B.append({"m": m, "a": a, "rel": True, "start_price": start_price,
                    "p_up": p, "raw_p_up": p_raw, "models": votes,
                    "btc_end": float(P0 * np.exp(final_c[m - 1] / SCALE)),
                    "eth_end": float(E_P0 * np.exp(shrink * e_center[m - 1] / SCALE)), "eth_p_up": fr.p_up(eld + ec, es), "eth_models": e_votes,
                    "p_agree": agree, "rho": rho, "c": c, "sd": s, **sim})
    label = period(m)
    rows.append({"الفترة": label, "السعر المتوقع عند البداية": f"{start_price:,.2f}", "الفائز المرجح": name_of(p), "احتمال الصاعد": f"{p:.1%}",
                 "تصويت صاعد/هابط": f"{nu}/{len(directional) - nu}",
                 f"ظهور ×{fr.TARGET_X:g} صاعد": f"{sim['x_up']:.0%}", f"ظهور ×{fr.TARGET_X:g} هابط": f"{sim['x_dn']:.0%}",
                 "الاثنان معًا": f"{sim['x_both']:.0%}"})
    rows_m.append({"الفترة": label,
                   "مجال × الصاعد": rng_txt(sim["min_up"], sim["max_up"]), "نصف الحالات: أدنى الصاعد": q_txt(sim["min_up"]), "نصف الحالات: أعلى الصاعد": q_txt(sim["max_up"]),
                   "مجال × الهابط": rng_txt(sim["min_dn"], sim["max_dn"]), "نصف الحالات: أدنى الهابط": q_txt(sim["min_dn"]), "نصف الحالات: أعلى الهابط": q_txt(sim["max_dn"])})
    rows_e.append({"الفترة": label, "BTC": name_of(p), "ETH": name_of(fr.p_up(eld + ec, es)),
                   "الحكم": "يوافق" if agree >= 0.5 else "يخالف", "احتمال التوافق": f"{agree:.1%}",
                   "ارتباط العملتين": f"{rho:.2f}", "نماذج توافق/تخالف": f"{sum(both)}/{len(both) - sum(both)}"})
for title, data_rows in (("الفائز وظهور ×3", rows), ("مجال المضاعف لكل اتجاه", rows_m), ("هل يوافق الإيثيريوم البيتكوين؟", rows_e)):
    df_b = pd.DataFrame(data_rows).set_index("الفترة")
    say(f"\n== {title} ==\n" + df_b.to_string())
    out_md.append(f"\n## {title}\n")
    out_md.append(md_table(df_b, "الفترة"))
late = (pd.Timestamp.now(tz="UTC") - t0).total_seconds() / 60
out_md.append(f"\n> فترات متتالية من {clock(0)}، كل منها {fr.PERIOD} دقائق، وصدرت النتائج بعد {late:.1f} دقيقة من {clock(0)}. "
              "كل فترة تُقاس من سعرها الفعلي عند بدايتها؛ و\"صاعد\" تعني أن سعر نهايتها يساويه أو يعلوه. السعر المتوقع عند البداية للاطلاع فقط. "
              "المضاعفات محاكاة لسعر عادل (بدون آخر دقيقة) وليست أسعار MEXC.\n")

# ---------- الجدول الختامي ----------
final_rows = []
for b in STUDY_B:
    final_rows.append({
        "الفترة": period(b["m"]),
        "السعر المتوقع عند البداية": f"{b['start_price']:,.2f}",
        "الاتجاه": name_of(b["p_up"]),
        "صاعد / هابط": f"{b['p_up']:.0%} / {1 - b['p_up']:.0%}",
        "× الصاعد (أقل → أعلى)": f"×{b['min_up'][1]:.2f} → ×{b['max_up'][1]:.1f}",
        "× الهابط (أقل → أعلى)": f"×{b['min_dn'][1]:.2f} → ×{b['max_dn'][1]:.1f}",
        f"×{fr.TARGET_X:g} للاتجاهين": f"{b['x_both']:.0%}",
        "توافق الإيثيريوم": f"{b['p_agree']:.0%}"})
df_f = pd.DataFrame(final_rows).set_index("الفترة")
say("\n== الخلاصة ==\n" + df_f.to_string())
out_md.append("\n# الخلاصة\n")
out_md.append(md_table(df_f, "الفترة"))

# ---------- سعر نهاية كل فترة ----------
def end_txt(p0, c, sd):
    px_ = lambda r: p0 * np.exp(r / SCALE)
    return f"{px_(c):,.2f}", f"{px_(c - 0.674 * sd):,.2f} – {px_(c + 0.674 * sd):,.2f}"
price_rows = []
for m in fr.FRAMES:
    bm, br = end_txt(P0, final_c[m - 1], final_sd[m - 1])
    em, er = end_txt(E_P0, shrink * e_center[m - 1], (e_csd * sig_scale)[m - 1])
    price_rows.append({"الفترة": period(m), "BTC آخر سعر": bm, "BTC مجال 50%": br, "ETH آخر سعر": em, "ETH مجال 50%": er})
df_p = pd.DataFrame(price_rows).set_index("الفترة")
say("\n== سعر نهاية كل فترة ==\n" + df_p.to_string())
out_md.append("\n## سعر نهاية كل فترة\n")
out_md.append(md_table(df_p, "الفترة"))

# ---------- السجل ----------
rnd = lambda a: np.round(a, 3).tolist()
with open(HIST, "a", encoding="utf-8") as f:
    f.write(json.dumps({"made_at": pd.Timestamp.now(tz="UTC").isoformat(), "last_candle": raw.index[-1].isoformat(),
                        "t0": t0.isoformat(), "ticker": TICKER, "interval": "1m", "source": "twap60", "study_b": STUDY_B, "spot": SPOT,
                        "step_min": STEP_MIN, "p0": P0, "horizons": HORIZONS, "ctx": ctx_used, "shrink": shrink,
                        "weights": {k: round(float(x), 4) for k, x in zip(used, w)},
                        "sigma_scale": rnd(sig_scale[np.array(STEPS) - 1]), "center_raw": rnd(center_raw),
                        "ob": OB, "bn_ok": BN is not None, "dvol": DVOL_LAST,
                        "models_used": used, "models_failed": list(failed.keys()),
                        "mid": rnd(final["mid"]), "lo": rnd(final["lo"]), "hi": rnd(final["hi"]),
                        "emin": rnd(final["emin"]), "emax": rnd(final["emax"]),
                        "models": {k: {"mid": rnd(v["mid"]), "lo": rnd(v["lo"]), "hi": rnd(v["hi"]),
                                       "emin": rnd(v["emin"]), "emax": rnd(v["emax"])} for k, v in per_model.items()}}) + "\n")
say(f"\nتم حفظ التوقع في: {HIST}")
write_summary()
