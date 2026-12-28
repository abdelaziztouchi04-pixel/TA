# تقييم تراكمي لكل التوقعات المحفوظة (وليس آخر توقع فقط): من الأفضل فعلًا؟ وهل تتشابه النماذج؟
# ثم يكتب data/weights.json: أوزان النماذج + معاير عرض النطاق لكل أفق + معامل التقليص، ليستخدمها forecast.py في التوقع التالي.
import json, os, time
import numpy as np, pandas as pd
import models_extra as mx
import data_feed as feed
import frames as fr
import calib

TICKER = "BTC-USD"
HIST = "data/forecast_history_twap.jsonl"
OUT = "data/weights_twap.json"
MIN_N = 30            # أقل عدد توقعات مقيَّمة لنموذج قبل أن يدخل في حساب الأوزان
RAMP_N = 100          # عدد التوقعات الذي عنده نثق بالمعايرة كاملةً (قبله نمزجها مع القيم الافتراضية)
FLOOR_W = 0.03        # حد أدنى لوزن أي نموذج مؤهَّل (قبل إعادة التطبيع)
DEFAULT_SHRINK = 0.5
CORR_H = 10           # الأفق (بالدقائق) لجدول ارتباط النماذج

out_md = []
def say(s=""):
    print(s, flush=True)
    out_md.append(s)

def write_summary():
    p = os.environ.get("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.write("\n".join(out_md) + "\n")

def md_table(df):
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in zip(df.index, df.astype(object).values):
        lines.append("| " + " | ".join([str(i)] + [f"{v:,.3f}" if isinstance(v, (float, np.floating)) else str(v) for v in r]) + " |")
    return "\n".join(lines)

# ---------- السجل
if not os.path.exists(HIST):
    say("لا يوجد سجل توقعات بعد."); write_summary(); raise SystemExit(0)
recs = {}
for line in open(HIST, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r.get("ticker", TICKER) == TICKER:
            recs[r["last_candle"]] = r
recs = [recs[k] for k in sorted(recs)]
say(f"## تقييم تراكمي — {len(recs)} توقعًا في السجل\n")

# ---------- الأسعار الفعلية: TWAP60 معاير على Chainlink (آخر 10 أيام)
end = int(time.time()) // 60 * 60
first = int(pd.Timestamp(recs[0]["t0"]).timestamp()) - 60
SEC = feed.seconds(max(first, end - 10 * 86400), end)
bars = feed.minutes(SEC)
KCAL = feed.calibration(bars)[0]
bars = feed.scale(bars, KCAL)
close = bars["Close"]

# ---------- جدول التقييم: صف لكل (توقع، أفق، نموذج)
rows = []
for i, r in enumerate(recs):
    P0, sm = r["p0"], r["step_min"]
    t0 = pd.Timestamp(r["last_candle"]) + pd.Timedelta(minutes=sm)
    specs = {"FINAL": r, **(r.get("models") or {})}
    for j, h in enumerate(r["horizons"]):
        s = h // sm
        tb = t0 + (s - 1) * pd.Timedelta(minutes=sm)        # شمعة نهاية الفترة (نفس تعريف verify.py)
        if tb not in close.index:
            continue
        y = float(np.log(close.loc[tb] / P0) * 1e4)
        for name, sp in specs.items():
            if not sp.get("mid") or s > len(sp["mid"]):
                continue
            c = float(np.log(sp["mid"][s - 1] / P0) * 1e4)
            lo = float(np.log(sp["lo"][s - 1] / P0) * 1e4)
            hi = float(np.log(sp["hi"][s - 1] / P0) * 1e4)
            if abs(c) < 0.01:                       # مركز صفري فعليًا (الفرق من تقريب الأسعار المحفوظة فقط)
                c = 0.0
            used_scale = (r.get("sigma_scale") or [1.0] * len(r["horizons"]))[j] if name == "FINAL" else 1.0
            used_shrink = r.get("shrink", DEFAULT_SHRINK) if name == "FINAL" else 1.0
            wis = (hi - lo) + 20 * max(lo - y, 0) + 20 * max(y - hi, 0)      # Winkler لنطاق 90%
            rows.append(dict(rec=i, h=h, model=name, y=y, c=c, ae=abs(y - c), cover=float(lo <= y <= hi),
                             wis_n=wis / np.sqrt(h), hit=float(np.sign(c) == np.sign(y)) if (c != 0 and y != 0) else np.nan,
                             z0=abs(y - c) / max((hi - lo) / 2 / used_scale, 1e-9),
                             craw=(float(r["center_raw"][s - 1]) if name == "FINAL" and r.get("center_raw")
                                   else c / max(used_shrink, 1e-9))))
df = pd.DataFrame(rows)
OBS = {i: r.get("ob") or {} for i, r in enumerate(recs)}      # لقطة تدفق الأوامر/دفتر الأوامر لكل توقع
if df.empty:
    say("لا توجد فترات مكتملة قابلة للتقييم بعد (انتظر اكتمال أفق على الأقل لبضعة توقعات)."); write_summary(); raise SystemExit(0)

nrec = df.groupby("model")["rec"].nunique()
say(f"التوقعات المقيَّمة (فيها فترة مكتملة واحدة على الأقل): {df['rec'].nunique()} من {len(recs)}\n")

# ---------- ملخص لكل نموذج
mae0 = df.groupby("model").apply(lambda g: g["y"].abs().mean(), include_groups=False)      # خطأ انجراف صفري على نفس الصفوف
summ = pd.DataFrame({
    "توقعات": nrec,
    "MAE (bps)": df.groupby("model")["ae"].mean(),
    "مهارة MAE": 1 - df.groupby("model")["ae"].mean() / mae0,
    "إصابة الاتجاه": df.groupby("model")["hit"].mean(),
    "تغطية 90%": df.groupby("model")["cover"].mean(),
    "WIS/√h": df.groupby("model")["wis_n"].mean(),
})
bench = "GARCH" if "GARCH" in summ.index else None
if bench:
    b = df[df.model == bench].set_index(["rec", "h"])["wis_n"]
    def rel(g):
        gg = g.set_index(["rec", "h"])["wis_n"]
        k = gg.index.intersection(b.index)
        return gg.loc[k].mean() / b.loc[k].mean() if len(k) else np.nan
    summ["WIS نسبة إلى GARCH"] = df.groupby("model").apply(rel, include_groups=False)
summ = summ.sort_values("WIS/√h")
summ.index.name = "النموذج"
say("### أداء كل نموذج (الأفضل أعلى)\n")
say(md_table(summ))
say("\nمهارة MAE > 0 تعني أن النموذج يتفوق على «لن يتغير السعر». تغطية 90% المثالية ≈ 0.90. WIS أقل = أفضل (يجمع دقة المركز وجودة النطاق). "
    "إصابة الاتجاه ≈ 0.50 = لا مهارة اتجاهية.\n")

# ---------- هل تتشابه النماذج؟ ارتباط المراكز المتوقعة عند أفق واحد
pv = df[(df.h == CORR_H) & (df.model != "FINAL")].pivot_table(index="rec", columns="model", values="c")
if pv.shape[0] >= 10 and pv.shape[1] >= 2:
    cm = pv.corr()
    cm.index.name = f"ارتباط المراكز عند +{CORR_H}د"
    say(f"### تشابه النماذج: ارتباط المركز المتوقع عند +{CORR_H} دقيقة (1 = نفس الاتجاه دائمًا، 0 = مستقلة)\n")
    say(md_table(cm))
    say("\nالمتوسط الموزون لنماذج شديدة الارتباط لا يضيف معلومات جديدة؛ المطلوب نماذج قليلة الارتباط ومهارتها ≥ الباقين.\n")

# ---------- الأوزان (Bates–Granger: وزن ∝ 1 / خسارة²) للنماذج المؤهَّلة فقط
ok_models = [m for m in summ.index if m != "FINAL" and nrec.get(m, 0) >= MIN_N]
weights = {}
if len(ok_models) >= 2:
    L = np.array([summ.loc[m, "WIS/√h"] for m in ok_models])
    w = 1 / np.maximum(L, 1e-9) ** 2
    w = w / w.sum()
    w = np.maximum(w, FLOOR_W)
    w = w / w.sum()
    weights = {m: round(float(x), 4) for m, x in zip(ok_models, w)}
    say("### الأوزان الجديدة\n\n" + " ، ".join(f"{m} {x:.2f}" for m, x in sorted(weights.items(), key=lambda t: -t[1])))
else:
    say(f"⚠️ لا يوجد بعد نموذجان على الأقل بـ{MIN_N} توقعًا مقيَّمًا لكل منهما، فلن تُكتب أوزان (يبقى الدمج بالتساوي).")

# ---------- أوزان لكل أفق: قد يتفوق نموذج على 5 دقائق ولا يتفوق على 60 (تُمزج مع الأوزان العامة تدريجيًا)
weights_h = {}
HZ_ALL = sorted(df["h"].unique())
n_fin_all = df[df.model == "FINAL"]["rec"].nunique()
if weights and len(HZ_ALL) >= 10:
    kh = min(1.0, n_fin_all / 200)
    ok_h = {}
    for h in HZ_ALL:
        g = df[(df.h == h) & df.model.isin(ok_models)]
        cnt = g.groupby("model")["rec"].nunique()
        ok_h[h] = {m: float(g[g.model == m]["wis_n"].mean()) for m in ok_models if cnt.get(m, 0) >= MIN_N}
    if all(len(v) == len(ok_models) for v in ok_h.values()):
        for m in ok_models:
            weights_h[m] = []
        for h in HZ_ALL:
            L = np.array([ok_h[h][m] for m in ok_models])
            wv = 1 / np.maximum(L, 1e-9) ** 2
            wv = np.maximum(wv / wv.sum(), FLOOR_W)
            wv = wv / wv.sum()
            for m, x in zip(ok_models, wv):
                weights_h[m].append(round(float(kh * x + (1 - kh) * weights[m]), 4))
        say(f"\nأوزان لكل أفق: مفعّلة (مزج {kh:.0%} من أوزان الأفق و{1 - kh:.0%} من الأوزان العامة)")
    else:
        say("\nأوزان لكل أفق: غير مفعّلة بعد (عينات غير كافية لبعض النماذج عند بعض الآفاق).")

# ---------- هل تنفع إشارات تدفق الأوامر ودفتر الأوامر؟ (ارتباط رتبي مع العائد الفعلي بعد 15 و30 دقيقة)
sig_rows = []
for key in ("tb5", "tb15", "tb60", "imb5", "imb20", "imb100", "imb10bp", "micro_bps"):
    for h in (10, 20):
        g = df[(df.model == "FINAL") & (df.h == h)]
        x = pd.Series({i: OBS[i].get(key) for i in g["rec"]}, dtype=float)
        yv = pd.Series(g["y"].values, index=g["rec"].values)
        ok = x.notna()
        if ok.sum() >= 30:
            cr = float(x[ok].corr(yv[x[ok].index], method="spearman"))
            sig_rows.append({"الإشارة": key, "الأفق": f"+{h}د", "عينات": int(ok.sum()), "ارتباط رتبي": cr,
                             "حد الدلالة ≈": 2 / np.sqrt(ok.sum())})
if sig_rows:
    sg = pd.DataFrame(sig_rows).set_index(["الإشارة"])
    say("\n### قيمة إشارات السوق المحفوظة مع كل توقع\n")
    say(md_table(sg))
    say("\nارتباط موجب = الإشارة الأعلى تسبق ارتفاعًا. الارتباط ذو معنى فقط إذا تجاوز قيمته المطلقة «حد الدلالة»؛ وإلا فهو على الأرجح ضجيج.\n")
else:
    say("\nلقطات السوق (تدفق/دفتر) لم تتراكم بعد بما يكفي لاختبارها (تحتاج 30 توقعًا مقيَّمًا فيها لقطات).")

# ---------- معايرة نطاق 90% ومعامل التقليص (من توقع «الجدول الجامع» FINAL)
fin = df[df.model == "FINAL"]
n_fin = fin["rec"].nunique()
k_ramp = min(1.0, n_fin / RAMP_N)
HZ = sorted(df["h"].unique())
scale = []
for h in HZ:
    g = fin[fin.h == h]
    raw_s = float(np.quantile(g["z0"], 0.9)) if len(g) >= 10 else 1.0
    scale.append(float(np.clip(1 + (raw_s - 1) * k_ramp, 0.6, 2.5)))
beta = float((fin["y"] * fin["craw"]).sum() / max((fin["craw"] ** 2).sum(), 1e-9)) if len(fin) >= 30 else DEFAULT_SHRINK
shrink = float(np.clip(DEFAULT_SHRINK + (np.clip(beta, 0, 1) - DEFAULT_SHRINK) * k_ramp, 0, 1))
say(f"\n### المعايرة (من {n_fin} توقعًا للجدول الجامع، ثقة {k_ramp:.0%})\n")
say(f"- معاير عرض النطاق لكل أفق ({', '.join(f'+{h}د' for h in HZ)}): " + " ، ".join(f"×{s:.2f}" for s in scale))
say(f"- معامل الانحدار الخام للمركز على الفعلي = {beta:.2f} → التقليص الجديد = {shrink:.2f} (الصفر يعني أن المركز بلا قيمة اتجاهية)")

# ---------- دقة الفائز (دراسة الفريمات) بقيم Chainlink الرسمية
acc, cache, dsamp = {}, {}, {}
def off(ts):
    if ts not in cache:
        cache[ts] = feed.official(ts)
    return cache[ts]
for r in recs[-600:]:
    t = int(pd.Timestamp(r["t0"]).timestamp())
    for b in r.get("study_b", []):
        if not fr.comparable(b):              # سجلات بالتعريف القديم: لا تُخلط بالجديد
            continue
        end_ts = t + 60 * b["m"]
        if end_ts > time.time() - 120 or off(t) is None or off(end_ts) is None:
            continue
        begin = off(t + 60 * b.get("a", 0))
        if begin is None:
            continue
        up = off(end_ts) >= begin
        dsamp.setdefault(b["m"], []).append((t, calib.features(b, r.get("ob")), bool(up)))
        for name, p in {"FINAL": b["p_up"], **b["models"]}.items():
            if abs(p - 0.5) > 0.005:
                acc.setdefault((name, b["m"]), []).append((p > 0.5) == up)
if acc:
    tab = pd.DataFrame([(n, f"{m - 5}–{m}د", f"{np.mean(v):.1%} ({len(v)})") for (n, m), v in sorted(acc.items(), key=lambda x: (x[0][0], x[0][1]))],
                       columns=["النموذج", "الفترة", "إصابة الفائز"]).set_index("النموذج")
    say("\n### دقة توقع الفائز (50% = صدفة)\n")
    say(md_table(tab))

# ---------- ظهور ×3 وأعلى مضاعف: متوسط المتوقع أمام الفعلي (آخر 300 توقع)
data = {}
for r in recs[-600:]:
    if not r.get("study_b"):
        continue
    real = fr.actual_record(r, SEC["Close"], KCAL)
    for b in r["study_b"]:
        if b["m"] in real and fr.comparable(b):
            data.setdefault(b["m"], []).append((b, real[b["m"]]))
if data:
    rows_x, rows_x2 = [], []
    for m in sorted(data):
        v = data[m]
        pc = lambda k: f"{np.mean([b[k] for b, _ in v]):.0%} / {np.mean([a[k] for _, a in v]):.0%}"
        rows_x.append({"الفترة": f"{m - fr.PERIOD}–{m}د", "عدد": len(v), f"×{fr.TARGET_X:g} صاعد (متوقع / فعلي)": pc("x_up"),
                       f"×{fr.TARGET_X:g} هابط (متوقع / فعلي)": pc("x_dn"), "الاثنان (متوقع / فعلي)": pc("x_both")})
        row = {"الفترة": f"{m - fr.PERIOD}–{m}د"}
        for key, nm in (("max_up", "أعلى × صاعد"), ("max_dn", "أعلى × هابط")):
            row[f"{nm} (وسيط متوقع / فعلي)"] = f"×{np.median([b[key][1] for b, _ in v]):.1f} / ×{np.median([a[key] for _, a in v]):.1f}"
            row[f"{nm}: داخل المجال (المثالي 50%)"] = f"{np.mean([b[key][0] - 0.05 <= a[key] <= b[key][2] + 0.05 for b, a in v]):.0%}"
            row[f"{nm}: أقل من المجال"] = f"{np.mean([a[key] < b[key][0] - 0.05 for b, a in v]):.0%}"
            row[f"{nm}: أعلى من المجال"] = f"{np.mean([a[key] > b[key][2] + 0.05 for b, a in v]):.0%}"
        rows_x2.append(row)
    hits = []                      # "سيظهر" إذا كان الاحتمال 50% فأكثر، ثم يُقارن بما حدث فعلًا
    for m in sorted(data):
        v = data[m]
        row = {"الفترة": f"{m - fr.PERIOD}–{m}د"}
        for k, nm in (("x_up", "صاعد"), ("x_dn", "هابط"), ("x_both", "الاثنان")):
            ok = sum((b[k] >= 0.5) == bool(a[k]) for b, a in v)
            yes = sum(b[k] >= 0.5 for b, _ in v)
            row[f"{nm}: أصاب"] = f"{ok} من {len(v)} ({ok / len(v):.0%})"
            row[f"{nm}: قال سيظهر"] = f"{yes} من {len(v)}"
        hits.append(row)
    say(f"\n### ×{fr.TARGET_X:g}: كم مرة أصاب التوقع النهائي\n")
    say(md_table(pd.DataFrame(hits).set_index("الفترة")))
    pool = [pair for m in sorted(data) for pair in data[m]]          # كل الفترات معًا
    bins = []
    for lo, hi, nm in ((0, .5, "أقل من 50%"), (.5, .6, "50–60%"), (.6, .7, "60–70%"), (.7, 1.01, "70% فأكثر")):
        row = {"توقع النموذج": nm}
        for k, side in (("x_up", "صاعد"), ("x_dn", "هابط"), ("x_both", "الاثنان")):
            v = [(b[k], bool(a[k])) for b, a in pool if lo <= b[k] < hi]
            n, seen = len(v), sum(x for _, x in v)
            row[f"{side} (متوسط المتوقع ◄ ما ظهر)"] = f"{np.mean([p for p, _ in v]):.0%} ◄ {seen} من {n} ({seen / n:.0%})" if n else "—"
        bins.append(row)
    say(f"\n### ×{fr.TARGET_X:g} حسب نسبة التوقع (كل الفترات معًا)\n")
    say(md_table(pd.DataFrame(bins).set_index("توقع النموذج")))
    say("\n> التقدير صادق إذا تقارب الرقمان في كل سطر. الفئة قليلة العدد لا يُعتمد عليها.")
    short = []                     # الحالات التي نزل فيها أعلى مضاعف فعلي تحت الرقم الأدنى المتوقع
    for m in sorted(data):
        for key, side in (("max_up", "صاعد"), ("max_dn", "هابط")):
            miss = [(b[key][0], a[key]) for b, a in data[m] if a[key] < b[key][0] - 0.05]
            row = {"الفترة": f"{m - fr.PERIOD}–{m}د", "الاتجاه": side, "حالات أدنى": f"{len(miss)} من {len(data[m])}"}
            if miss:
                gap = [p - q for p, q in miss]
                p, q = max(miss, key=lambda x: x[0] - x[1])
                row["نصفها: النقص لا يتجاوز"] = f"{np.median(gap):.2f}"
                row["ثلاثة أرباعها: لا يتجاوز"] = f"{np.quantile(gap, 0.75):.2f}"
                row["أقصى نقص"] = f"{p - q:.2f}"
                row["أسوأ حالة (متوقع ◄ فعلي)"] = f"×{p:.2f} ◄ ×{q:.2f}"
            short.append(row)
    say("\n### حين يأتي الفعلي أدنى من المتوقع: بكم؟\n")
    say(md_table(pd.DataFrame(short).fillna("—").set_index("الفترة")))
    say("\n### ظهور ×3: المتوقع أمام الفعلي\n")
    say(md_table(pd.DataFrame(rows_x).set_index("الفترة")))
    say("\n### أعلى مضاعف: المتوقع أمام الفعلي\n")
    say(md_table(pd.DataFrame(rows_x2).set_index("الفترة")))
    say("\n> الفعلي محسوب من حركة السعر الحقيقية بمعادلة السعر العادل، لا من أسعار MEXC.")

dir_w, dir_rep = calib.fit_direction(dsamp)
sim_cal = calib.fit_sim(data)
if dir_rep:
    say("\n### نموذج الاتجاه المتعلَّم (اختبار على توقعات لاحقة لم يرها)\n")
    say(md_table(pd.DataFrame([{"الفترة": f"{m - 5}–{m}د", "اختبارات": n, "الإصابة": f"{a:.1%}",
                                "الحالة": "مفعّل" if on else "غير مفعّل"} for m, n, a, on in dir_rep]).set_index("الفترة")))
say(f"\nمعايرة ×3 ومجال المضاعف: مفعّلة لـ {len(sim_cal)} من {len(fr.FRAMES)} فترات")

out = {"direction": dir_w, "sim_cal": sim_cal, "updated": pd.Timestamp.now(tz="UTC").isoformat(), "n_records": int(n_fin), "min_n": MIN_N,
       "weights": weights, "weights_h": weights_h, "sigma_scale": scale if len(HZ) >= 10 else None, "shrink": shrink}
if not out["weights"]:
    out.pop("weights")
if not out["weights_h"]:
    out.pop("weights_h")
os.makedirs("data", exist_ok=True)
with open(OUT, "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
say(f"\nتم حفظ {OUT}")
say(f"\n> تحذير: توقعات متتالية متقاربة زمنيًا ومتداخلة الأهداف، فعدد العينات المستقلة الفعلي أقل بكثير من العدد المعروض. لا تعتمد على فرق صغير بين نموذجين قبل مئات التوقعات. ليست نصيحة مالية.")
write_summary()
