# نماذج إضافية تختلف في الجوهر عن Timestral / Chronos-2 / TimesFM-3 / T0-gamma (كلها Transformers على عوائد الدقيقة فقط):
#   GARCH  : نموذج تقلّب اقتصادي قياسي بانجراف صفري = المعيار الذي يجب أن يتفوق عليه أي نموذج آخر
#   GBM-Q  : انحدار كوانتايلي بتعزيز التدرج على ميزات يدوية (زخم/تقلب/مدى/حجم/وقت) وبتاريخ أطول (حتى ~27 يومًا)
#   TiRex  : نموذج أساس مبني على xLSTM (بنية تكرارية، ليست Transformer)
#   Kronos : نموذج أساس مدرَّب على شموع OHLCV الحقيقية (يرى الفتائل والحجم لا الإغلاق فقط)
#   DVOL-RW: نطاق مبني على التقلب الضمني من سوق الخيارات (Deribit DVOL)، بانجراف صفري
#   Chronos-2@5m / TiRex@5m: نفس النموذجين لكن على شموع 5 دقائق (12 خطوة فقط بدل 60، وسياق 7 أيام في 2048 شمعة)
# بيانات إضافية: تدفق الأوامر (حجم الشراء بالهجوم) من Binance Spot، ومؤشر DVOL، ولقطة دفتر الأوامر.
# واجهة كل نموذج: predict(y_nan, y_fill, tk) -> مصفوفة (H, 3) = كوانتايلات 0.1/0.5/0.9
#   إن كانت predict.cumulative = True فالقيم تراكمية (عائد من P0 إلى نهاية كل خطوة)، وإلا فهي لكل خطوة على حدة.
import json, os, sys, time, urllib.error, urllib.parse, urllib.request
import numpy as np, pandas as pd

DATA = {}                    # يملؤه forecast.py قبل بدء التوقع: raw, long, P0, t0, H, HORIZONS, STEPS
SCALE = 1e4
Z10 = 1.2815515655446004     # كوانتايل 0.9 للتوزيع الطبيعي

KRONOS_VARIANT = "small"     # "small" (سياق 512، أبطأ) أو "mini" (سياق 2048، أخف بكثير)
KRONOS_CTX = 256             # عدد الشموع التي يراها Kronos (كلما قلّ سرع على CPU)
KRONOS_PATHS = 12            # عدد المسارات العشوائية لاستخراج الكوانتايلات
FIVE_CTX = 2048              # عدد شموع الـ5 دقائق للنماذج الخماسية (~7 أيام)
BN = "https://data-api.binance.vision/api/v3"        # مرآة بيانات Binance Spot (تعمل من خوادم GitHub الأمريكية)
DERIBIT = "https://www.deribit.com/api/v2/public"
DVOL_BPS = 100.0 / np.sqrt(525600.0)                  # DVOL (% سنوي) -> انحراف الدقيقة بنقاط الأساس


# ---------------------------------------------------------------- أدوات البيانات
def fetch_1m(ticker, retries=3, say=print, **kw):
    """يجلب شموع الدقيقة من Yahoo (period= أو start=/end=) ويعيدها بتوقيت UTC بلا تكرار، أو None."""
    import yfinance as yf
    for k in range(retries):
        try:
            d = yf.download(ticker, interval="1m", progress=False, auto_adjust=True, **kw)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(d) > 50:
                d.index = d.index.tz_localize("UTC") if d.index.tz is None else d.index.tz_convert("UTC")
                d.index = d.index.floor("1min")
                return d[~d.index.duplicated(keep="last")].sort_index()
        except Exception as e:
            say(f"محاولة فاشلة (تاريخ أطول): {type(e).__name__}: {str(e)[:100]}")
        time.sleep(2 * (k + 1))
    return None


def get_old_bars(ticker, days=27, say=print):
    """شموع دقيقة أقدم من الأسبوع الأخير (Yahoo يسمح بنحو 30 يومًا وبـ7 أيام كحد أقصى لكل طلب)."""
    end = pd.Timestamp.now(tz="UTC").floor("1min") - pd.Timedelta(days=6)
    parts = []
    for k in range(max((days - 6) // 7, 1)):
        e = end - pd.Timedelta(days=7 * k)
        s = e - pd.Timedelta(days=7)
        d = fetch_1m(ticker, say=say, start=s.to_pydatetime(), end=e.to_pydatetime())
        if d is not None:
            parts.append(d)
    if not parts:
        return None
    d = pd.concat(parts)
    return d[~d.index.duplicated(keep="last")].sort_index()


def build_long(old, raw):
    """يدمج القديم مع raw (الأحدث والأنظف) في سلسلة دقيقة متصلة."""
    if old is None or old.empty:
        return raw
    old = old[old.index < raw.index[0]]
    d = pd.concat([old, raw[["Open", "High", "Low", "Close", "Volume"]]])
    d = d[~d.index.duplicated(keep="last")].sort_index()
    return d.reindex(pd.date_range(d.index[0], d.index[-1], freq="1min"))


def _get_json(url, params=None, retries=3, timeout=20):
    if params:
        url += "?" + urllib.parse.urlencode(params)
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            last = e
            if isinstance(e, urllib.error.HTTPError):     # نص الرد يوضح سبب الرفض
                last = RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:250]}")
            time.sleep(1.5 * (k + 1))
    raise last


def _klines_df(rows):
    """صفوف klines من Binance -> DataFrame بشموع مغلقة فقط، فيه Trades وTakerBuy (حجم الشراء بالهجوم)."""
    if not rows:
        return None
    a = pd.DataFrame(rows).iloc[:, :11]
    d = pd.DataFrame({"Open": a[1], "High": a[2], "Low": a[3], "Close": a[4], "Volume": a[5],
                      "Trades": a[8], "TakerBuy": a[9]}).astype(float)
    d.index = pd.DatetimeIndex(pd.to_datetime(a[0].astype("int64"), unit="ms", utc=True)).floor("1min")
    closed = a[6].astype("int64").values < int(time.time() * 1000)
    d = d[closed]
    return d[~d.index.duplicated(keep="last")].sort_index()


def get_binance_history(days=27, symbol="BTCUSDT", say=print):
    end_ms = int(time.time() * 1000)
    start = end_ms - days * 86400000
    rows = []
    while start < end_ms:
        part = _get_json(f"{BN}/klines", {"symbol": symbol, "interval": "1m", "startTime": start, "limit": 1000})
        if not part:
            break
        rows += part
        nxt = int(part[-1][0]) + 60000
        if nxt <= start or len(part) < 1000:
            break
        start = nxt
    return _klines_df(rows)


def get_binance_recent(symbol="BTCUSDT", limit=1000):
    return _klines_df(_get_json(f"{BN}/klines", {"symbol": symbol, "interval": "1m", "limit": limit}))


def merge_bn(old, new):
    parts = [x for x in (old, new) if x is not None and len(x)]
    if not parts:
        return None
    d = pd.concat(parts)
    return d[~d.index.duplicated(keep="last")].sort_index()


def get_dvol(days=30, currency="BTC"):
    """مؤشر DVOL بالساعة (قيمة الفتح لا الإغلاق كي لا نسرّب المستقبل) + آخر قيمة بالدقيقة."""
    end = int(time.time() * 1000)
    def q(res, start):
        j = _get_json(f"{DERIBIT}/get_volatility_index_data",
                      {"currency": currency, "start_timestamp": start, "end_timestamp": end, "resolution": res})
        return j["result"]["data"]
    h = q("3600", end - days * 86400000)
    ser = pd.Series([float(x[1]) for x in h], index=pd.DatetimeIndex(pd.to_datetime([x[0] for x in h], unit="ms", utc=True)))
    ser = ser[~ser.index.duplicated(keep="last")].sort_index()
    try:
        m = q("60", end - 3 * 3600 * 1000)
        last = float(m[-1][1]) if m else float(ser.iloc[-1])
    except Exception:
        last = float(ser.iloc[-1])
    return ser, last


def get_orderbook_features(symbol="BTCUSDT"):
    """لقطة من دفتر أوامر Binance Spot: لا تاريخ لها، لذلك تُحفظ مع كل توقع لتتراكم وتُختبر لاحقًا في score.py."""
    j = _get_json(f"{BN}/depth", {"symbol": symbol, "limit": 100})
    b, a = np.array(j["bids"], dtype=float), np.array(j["asks"], dtype=float)
    mid = (b[0, 0] + a[0, 0]) / 2
    out = {"spread_bps": (a[0, 0] - b[0, 0]) / mid * 1e4}
    for n in (5, 20, 100):
        bq, aq = b[:n, 1].sum(), a[:n, 1].sum()
        out[f"imb{n}"] = (bq - aq) / (bq + aq)
    bq10 = b[b[:, 0] >= mid * 0.999, 1].sum()
    aq10 = a[a[:, 0] <= mid * 1.001, 1].sum()
    out["imb10bp"] = (bq10 - aq10) / max(bq10 + aq10, 1e-9)
    mp = (b[0, 0] * a[0, 1] + a[0, 0] * b[0, 1]) / (b[0, 1] + a[0, 1])
    out["micro_bps"] = (mp / mid - 1) * 1e4
    return {k: round(float(v), 4) for k, v in out.items()}


def flow_snapshot(bn):
    """نسبة الشراء بالهجوم (ناقص 0.5) خلال آخر 5/15/60 دقيقة."""
    out = {}
    if bn is None or bn.empty:
        return out
    for n in (5, 15, 60):
        x = bn.iloc[-n:]
        v = float(x["Volume"].sum())
        if v > 0:
            out[f"tb{n}"] = round(float(x["TakerBuy"].sum()) / v - 0.5, 4)
    return out


def _cum_q(center, sigma):
    # كوانتايلات تراكمية طبيعية: (q90 - q10) / 2.5631 = sigma تمامًا كما يقرؤها forecast.py
    return np.stack([center - Z10 * sigma, center, center + Z10 * sigma], axis=1)


# ---------------------------------------------------------------- 1) GARCH(1,1)
def _garch_fit(r):
    from scipy.optimize import minimize
    from scipy.signal import lfilter
    v = float(np.var(r)) + 1e-9
    r2 = r * r
    lag = np.concatenate([[v], r2[:-1]])

    def s2_path(a, b):
        w = v * (1 - a - b)                                   # استهداف التباين طويل المدى
        return lfilter([1.0], [1.0, -b], w + a * lag, zi=[b * v])[0]

    def nll(p):
        a, b = p
        if a + b >= 0.9995:
            return 1e12
        s2 = np.maximum(s2_path(a, b), 1e-8)
        return 0.5 * float(np.sum(np.log(s2) + r2 / s2))

    res = minimize(nll, x0=[0.08, 0.90], bounds=[(1e-4, 0.6), (0.2, 0.999)], method="L-BFGS-B")
    a, b = res.x
    s2 = s2_path(a, b)
    return a, b, v, float(v * (1 - a - b) + a * r2[-1] + b * s2[-1])   # a, b, تباين طويل المدى، تباين الخطوة التالية


def load_garch():
    def predict(y_nan, y_fill, tk):
        H = DATA["H"]
        r = np.asarray(y_fill, dtype=np.float64)
        a, b, V, s2_next = _garch_fit(r)
        h = np.arange(H)
        var_h = V + (a + b) ** h * (s2_next - V)             # توقع تحليلي للتباين لكل خطوة
        return _cum_q(np.zeros(H), np.sqrt(np.cumsum(np.maximum(var_h, 1e-8))))
    predict.cumulative = True
    return predict


# ---------------------------------------------------------------- 2) GBM-Q: كوانتايلات بتعزيز التدرج
def _features(d, bn=None, dvol=None):
    c = np.log(d["Close"])
    lr = c.diff() * SCALE
    f = pd.DataFrame(index=d.index)
    for k in (1, 3, 5, 15, 30, 60, 120, 240, 720, 1440):
        f[f"r{k}"] = (c - c.shift(k)) * SCALE
    for k in (5, 15, 60, 240):
        f[f"vol{k}"] = lr.rolling(k).std()
    hl = np.log(d["High"] / d["Low"]) * SCALE
    for k in (5, 15, 60):
        f[f"rng{k}"] = hl.rolling(k).mean()
    v = d["Volume"].astype(float)
    f["vr5_60"] = np.log((v.rolling(5).mean() + 1) / (v.rolling(60).mean() + 1))
    f["vr60_1440"] = np.log((v.rolling(60).mean() + 1) / (v.rolling(1440).mean() + 1))
    for k in (60, 240):
        f[f"dev{k}"] = (c - np.log(d["Close"].ewm(span=k).mean())) * SCALE
    tod = (d.index.hour.values * 60 + d.index.minute.values) / 1440
    dow = d.index.dayofweek.values
    f["tod_s"], f["tod_c"] = np.sin(2 * np.pi * tod), np.cos(2 * np.pi * tod)
    f["dow_s"], f["dow_c"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    if bn is not None:                                   # تدفق الأوامر: من يضغط الآن، مشترٍ بالهجوم أم بائع؟
        b = bn.reindex(d.index)
        tb, vv, tr = b["TakerBuy"], b["Volume"], b["Trades"]
        for k in (5, 15, 60, 240):
            mp = max(1, int(k * 0.8))
            f[f"fr{k}"] = tb.rolling(k, min_periods=mp).sum() / vv.rolling(k, min_periods=mp).sum() - 0.5
        f["tr5_240"] = np.log((tr.rolling(5, min_periods=3).mean() + 1) / (tr.rolling(240, min_periods=100).mean() + 1))
    if dvol is not None:                                 # التقلب الضمني من الخيارات مقابل التقلب المحقَّق
        s = dvol.reindex(d.index.union(dvol.index)).ffill().reindex(d.index)
        f["dv_ratio"] = np.log(s * DVOL_BPS / f["vol60"].clip(lower=0.5))
        f["dv_chg6h"] = np.log(s / s.shift(360))
    return f


def load_gbm():
    from sklearn.ensemble import HistGradientBoostingRegressor as HGB

    def predict(y_nan, y_fill, tk):
        H, HZ = DATA["H"], list(DATA["HORIZONS"])
        d = DATA.get("long")
        if d is None or len(d) < 4000:
            d = DATA["raw"]
        d = d.copy()
        d[["Open", "High", "Low", "Close"]] = d[["Open", "High", "Low", "Close"]].ffill()
        d["Volume"] = d["Volume"].fillna(0.0)
        d = d.dropna(subset=["Close"])
        f = _features(d, DATA.get("bn"), DATA.get("dvol"))
        if not f.iloc[-1].notna().all():                 # ميزات التدفق/DVOL ناقصة عند آخر شمعة: نكتفي بالميزات الأساسية
            f = _features(d)
        sig = f["vol60"].clip(lower=0.5)
        c = np.log(d["Close"])
        xl = f.iloc[[-1]]
        assert xl.notna().all(axis=None), "ميزات آخر شمعة غير مكتملة"
        sig_last = float(sig.iloc[-1])
        vals = np.zeros((len(HZ), 3))
        for i, h in enumerate(HZ):
            # الهدف: العائد التراكمي بعد h دقيقة مقسومًا على (التقلب الحالي × √h) فيتعلم النموذج الشكل لا الحجم
            z = ((c.shift(-h) - c) * SCALE) / (sig * np.sqrt(h))
            ok = f.notna().all(axis=1) & np.isfinite(z)
            idx = np.flatnonzero(ok.values)[::3]
            X, zz = f.iloc[idx], z.iloc[idx]
            qz = []
            for q in (0.1, 0.5, 0.9):
                # تنظيم شديد عمدًا: البيانات ضجيجية، وعلى ضجيج خالص يعطي هذا الضبط أقل انحراف زائف للوسيط
                m = HGB(loss="quantile", quantile=q, max_iter=40, learning_rate=0.03, max_leaf_nodes=3,
                        min_samples_leaf=3000, l2_regularization=10.0, early_stopping=False, random_state=0)
                m.fit(X, zz)
                qz.append(float(m.predict(xl)[0]))
            vals[i] = np.sort(qz) * sig_last * np.sqrt(h)
        steps = np.arange(1, H + 1)
        hs = [0] + HZ
        Q = np.stack([np.interp(steps, hs, [0.0] + list(vals[:, j])) for j in range(3)], axis=1)
        return np.sort(Q, axis=1)
    predict.cumulative = True
    return predict


# ---------------------------------------------------------------- 3) TiRex (xLSTM)
_CACHE = {}
def get_chronos2():
    if "chronos2" not in _CACHE:
        from chronos import Chronos2Pipeline
        _CACHE["chronos2"] = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
    return _CACHE["chronos2"]

def get_tirex():
    if "tirex" not in _CACHE:
        from tirex import load_model
        _CACHE["tirex"] = load_model("NX-AI/TiRex")
    return _CACHE["tirex"]

def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def load_tirex():
    model = get_tirex()

    def predict(y_nan, y_fill, tk):
        import torch
        H = DATA["H"]
        x = torch.tensor(np.asarray(y_fill, dtype=np.float32))[None, :]
        q, _ = model.forecast(context=x, prediction_length=H)       # (1, H, 9) كوانتايلات 0.1 ... 0.9
        Q = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
        return np.asarray(Q[0][:, [0, 4, 8]], dtype=np.float64)
    return predict


# ---------------------------------------------------------------- 4) Kronos (شموع OHLCV)
def load_kronos():
    import torch
    sys.path.insert(0, os.path.abspath("Kronos"))               # يُستنسخ في سير العمل: git clone shiyu-coder/Kronos
    from model import Kronos, KronosTokenizer, KronosPredictor
    tok_id, mdl_id, ctx = (("NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-mini", 2048) if KRONOS_VARIANT == "mini"
                           else ("NeoQuasar/Kronos-Tokenizer-base", "NeoQuasar/Kronos-small", 512))
    tok = KronosTokenizer.from_pretrained(tok_id)
    mdl = Kronos.from_pretrained(mdl_id)
    pred = KronosPredictor(mdl, tok, device="cpu", max_context=ctx)

    def predict(y_nan, y_fill, tk):
        H, P0, t0 = DATA["H"], DATA["P0"], DATA["t0"]
        d = DATA["raw"].iloc[-min(KRONOS_CTX, ctx):].copy()
        d[["Open", "High", "Low", "Close"]] = d[["Open", "High", "Low", "Close"]].ffill().bfill()
        d["Volume"] = d["Volume"].fillna(0.0)
        x = d[["Open", "High", "Low", "Close", "Volume"]].rename(columns=str.lower).astype(float)
        x["amount"] = x["volume"] * x["close"]
        x_ts = pd.Series(d.index.tz_convert(None))
        y_ts = pd.Series(pd.date_range(t0, periods=H, freq="1min").tz_convert(None))
        n = KRONOS_PATHS
        torch.manual_seed(0)
        kw = dict(pred_len=H, T=1.0, top_p=0.9, sample_count=1)
        try:
            outs = pred.predict_batch(df_list=[x] * n, x_timestamp_list=[x_ts] * n, y_timestamp_list=[y_ts] * n,
                                      verbose=False, **kw)
        except (AttributeError, TypeError):
            outs = [pred.predict(df=x, x_timestamp=x_ts, y_timestamp=y_ts, **kw) for _ in range(n)]
        paths = np.stack([np.asarray(o["close"], dtype=np.float64) for o in outs])      # (n, H) أسعار
        cr = np.log(paths / P0) * SCALE                                                 # عوائد تراكمية bps
        return np.quantile(cr, [0.1, 0.5, 0.9], axis=0).T
    predict.cumulative = True
    return predict


# ---------------------------------------------------------------- 5) DVOL-RW: نطاق من التقلب الضمني
def load_dvol_rw():
    def predict(y_nan, y_fill, tk):
        H, v = DATA["H"], DATA.get("dvol_last")
        assert v is not None and np.isfinite(v), "لا توجد قيمة DVOL"
        return _cum_q(np.zeros(H), float(v) * DVOL_BPS * np.sqrt(np.arange(1, H + 1)))
    predict.cumulative = True
    return predict


# ---------------------------------------------------------------- 6) نماذج على شموع 5 دقائق
def _series_5m():
    """عوائد 5 دقائق (bps) تنتهي بالضبط عند آخر شمعة مغلقة، فتطابق خطوة k نهايةَ الأفق 5k دقيقة."""
    d = DATA.get("long")
    if d is None or len(d) < 2000:
        d = DATA["raw"]
    c = d["Close"].ffill().dropna()
    c5 = c.iloc[::-1].iloc[::5].iloc[::-1]
    return (np.log(c5).diff().dropna() * SCALE).to_numpy(np.float32)[-FIVE_CTX:]


def _from_5m(Q5):
    """كوانتايلات عائد كل خطوة 5د -> كوانتايلات تراكمية لكل دقيقة (تقاطُع خطي بين عقد الأفق)."""
    H, HZ = DATA["H"], list(DATA["HORIZONS"])
    Q5 = np.sort(np.asarray(Q5, dtype=np.float64), axis=1)
    assert Q5.shape == (HZ[-1] // 5, 3) and np.all(np.isfinite(Q5)), Q5.shape
    sig = np.maximum((Q5[:, 2] - Q5[:, 0]) / 2.5631, 1e-6)
    cen, csd = np.cumsum(Q5[:, 1]), np.sqrt(np.cumsum(sig ** 2))
    steps = np.arange(1, H + 1)
    nodes = [5 * (i + 1) for i in range(Q5.shape[0])]
    return _cum_q(np.interp(steps, [0] + nodes, [0.0] + list(cen)),
                  np.maximum(np.interp(steps, [0] + nodes, [0.0] + list(csd)), 1e-6))


def load_chronos2_5m():
    pipe = get_chronos2()
    def predict(y_nan, y_fill, tk):
        import torch
        n5 = DATA["HORIZONS"][-1] // 5
        x = torch.tensor(_series_5m(), dtype=torch.float32)[None, None, :]
        q, _ = pipe.predict_quantiles(x, prediction_length=n5, quantile_levels=[0.1, 0.5, 0.9])
        return _from_5m(_np(q[0])[0])
    predict.cumulative = True
    return predict


def load_tirex_5m():
    model = get_tirex()
    def predict(y_nan, y_fill, tk):
        import torch
        n5 = DATA["HORIZONS"][-1] // 5
        x = torch.tensor(_series_5m(), dtype=torch.float32)[None, :]
        q, _ = model.forecast(context=x, prediction_length=n5)
        return _from_5m(_np(q)[0][:, [0, 4, 8]])
    predict.cumulative = True
    return predict


LOADERS_EXTRA = {"GARCH": load_garch, "GBM-Q": load_gbm, "TiRex": load_tirex, "Kronos": load_kronos,
                 "DVOL-RW": load_dvol_rw, "Chronos-2@5m": load_chronos2_5m, "TiRex@5m": load_tirex_5m}
CTX_EXTRA = {"GARCH": 10080, "GBM-Q": 1440, "TiRex": 2048, "Kronos": 512, "DVOL-RW": 1, "Chronos-2@5m": 1, "TiRex@5m": 1}
