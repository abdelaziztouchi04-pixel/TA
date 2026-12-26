# مصدر البيانات المطابق للتسوية: متوسط 60 ثانية (TWAP) للبيتكوين
# 1) شموع الثانية من Binance Spot تُجمَّع إلى دقائق: Close = متوسط أسعار الدقيقة (TWAP60)
# 2) يُعاير المستوى على قيم Chainlink الرسمية التي ينشرها Polymarket كل 5 دقائق (priceToBeat / finalPrice)
import json, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

BN = "https://data-api.binance.vision/api/v3/klines"
GAMMA = "https://gamma-api.polymarket.com/events?slug="

def _json(url, tries=5):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read().decode())
        except Exception as e:
            last = e
            time.sleep(1.5 * (k + 1))
    raise last

def seconds(start, end, symbol="BTCUSDT"):
    """شموع الثانية في [start, end) بالثواني"""
    def one(s):
        return _json(f"{BN}?symbol={symbol}&interval=1s&startTime={s*1000}&endTime={min(s+1000, end)*1000-1}&limit=1000")
    with ThreadPoolExecutor(6) as ex:
        rows = [r for part in ex.map(one, range(start, end, 1000)) for r in part]
    a = pd.DataFrame(rows).iloc[:, [0, 1, 2, 3, 4, 5, 8, 9]]
    a.columns = ["t", "Open", "High", "Low", "Close", "Volume", "Trades", "TakerBuy"]
    a = a.astype(float)
    a.index = pd.to_datetime(a.pop("t").astype("int64"), unit="ms", utc=True)
    return a[~a.index.duplicated()].sort_index()

def minutes(sec):
    g = sec.groupby(sec.index.floor("1min"))
    return g.agg({"Open": "first", "High": "max", "Low": "min", "Close": "mean",
                  "Volume": "sum", "Trades": "sum", "TakerBuy": "sum"})

def official(ts, coin="btc"):
    """قيمة Chainlink TWAP60 الرسمية عند حدّ 5 دقائق ts (ثوانٍ)، أو None"""
    for slug_ts, key in ((ts, "priceToBeat"), (ts - 300, "finalPrice")):
        try:
            ev = _json(f"{GAMMA}{coin}-updown-5m-{slug_ts}", tries=2)
            v = (ev[0].get("eventMetadata") or {}).get(key)
            if v:
                return float(v)
        except Exception:
            pass
    return None

def calibration(mins, n=12, coin="btc"):
    """نسبة Chainlink / Binance من آخر n حدود متاحة"""
    last = int((mins.index[-1] + pd.Timedelta(minutes=1)).timestamp()) // 300 * 300
    ratios = []
    for i in range(4 * n):
        ts = last - 300 * i
        bar = pd.Timestamp(ts - 60, unit="s", tz="UTC")
        v = official(ts, coin) if bar in mins.index else None
        if v:
            ratios.append(v / mins.at[bar, "Close"])
        if len(ratios) >= n:
            break
    return (float(np.median(ratios)) if ratios else 1.0), len(ratios)

def scale(df, k):
    df = df.copy()
    df[["Open", "High", "Low", "Close"]] *= k
    return df

def market_quotes(minutes_len, t0, coin="btc", cutoff=60):
    """أسعار سوق حقيقية (Polymarket) لفريم 5 أو 15 دقيقة: (أسعار الصاعد، أسعار الهابط) أو None"""
    if minutes_len not in (5, 15) or t0 % (minutes_len * 60):
        return None
    try:
        ev = _json(f"{GAMMA}{coin}-updown-{minutes_len}m-{t0}", tries=2)
        m = ev[0]["markets"][0]
        side = dict(zip(map(str, json.loads(m["clobTokenIds"])), json.loads(m["outcomes"])))
        q, cursor = {"Up": [], "Down": []}, None
        for _ in range(60):
            url = f"https://data-api.polymarket.com/v2/trades?condition={m['conditionId']}&limit=1000"
            j = _json(url + (f"&cursor={cursor}" if cursor else ""), tries=3)
            for t in j.get("data") or []:
                if not 0 <= int(t["timestamp"]) - t0 < minutes_len * 60 - cutoff:
                    continue
                d, p = side.get(str(t["token_id"])), float(t["price"])
                if d is None:
                    continue
                if t["side"].upper() == "SELL":          # بيع طرف = سعر شراء الطرف الآخر
                    d, p = ("Down" if d == "Up" else "Up"), 1 - p
                q[d].append(p)
            cursor = (j.get("pagination") or {}).get("next_cursor")
            if not cursor:
                break
        return (q["Up"], q["Down"]) if q["Up"] and q["Down"] else None
    except Exception:
        return None
