# التحقق من آخر توقع محفوظ: مقارنته بالأسعار الفعلية (لا ينشئ توقعًا جديدًا)
# يعرض جدول تحقق مستقلًا لكل نموذج، ثم الجدول الجامع (المتوسط النهائي).
import json, os, time
import numpy as np, pandas as pd
import data_feed as feed
import frames as fr

TICKER = "BTC-USD"
LABEL = "بيتكوين TWAP 60 ثانية"
HIST = "data/forecast_history_twap.jsonl"
PICK = None                                    # رقم توقع محدد من السجل (0 = الأقدم) بدل الأحدث
VERIFY_HORIZONS = [2 * k for k in range(1, 11)]   # 2، 4، ... 20 دقيقة (مطابقة لفترات التوقع)
GROUPS = ["متوسط السعر", "آخر سعر", "أدنى محتمل 90%", "أعلى محتمل 90%", "أدنى سعر", "أعلى سعر"]

out_md = []
def say(s=""):
    print(s, flush=True)

def write_summary():
    p = os.environ.get("GITHUB_STEP_SUMMARY")
    if p:
        with open(p, "a", encoding="utf-8") as f:
            f.write("\n".join(out_md) + "\n")

def fmt(v):
    return f"{v:,.2f}" if isinstance(v, (int, float, np.floating)) else str(v)

def html_table(rows):
    # كل خانة رئيسية تتفرع إلى خانتين: متوقع وفعلي
    h1 = ('<tr><th rowspan="2">الأفق</th>' + "".join(f'<th colspan="2">{g}</th>' for g in GROUPS)
          + '<th rowspan="2">داخل نطاق 90%؟</th><th rowspan="2">خطأ آخر سعر</th><th rowspan="2">الاتجاه</th></tr>')
    h2 = "<tr>" + "<th>متوقع</th><th>فعلي</th>" * len(GROUPS) + "</tr>"
    body = ""
    for r in rows:
        cells = [r["h"]] + [fmt(v) for pair in r["pairs"] for v in pair] + [r["inrange"], r.get("err", "—"), r.get("dir", "—")]
        body += "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    return f'<table dir="rtl"><thead>{h1}{h2}</thead><tbody>{body}</tbody></table>'

def get_actual_1m(t0):
    try:
        end = min(int(time.time()) // 60 * 60, t0 + 1800)
        bars = feed.minutes(feed.seconds(t0 - 3600, end))
        return feed.scale(bars, feed.calibration(bars)[0])
    except Exception as e:
        say(f"تعذر جلب البيانات الفعلية: {e}")
        return None

if not os.path.exists(HIST):
    msg = "لا يوجد سجل توقعات بعد. شغّل forecast أولًا."
    say(msg); out_md.append(msg); write_summary(); raise SystemExit(0)

all_recs = {}
for line in open(HIST, encoding="utf-8"):
    if line.strip():
        r = json.loads(line)
        if r.get("ticker", TICKER) == TICKER:
            all_recs[r["last_candle"]] = r
recs = [all_recs[k] for k in sorted(all_recs)]
if not recs:
    msg = "السجل لا يحوي أي توقع للبيتكوين."
    say(msg); out_md.append(msg); write_summary(); raise SystemExit(0)

out_md.append(f"## التحقق من التوقع — {LABEL}\n")

pick = PICK if PICK is not None else len(recs) - 1
rec = recs[pick]
new1 = get_actual_1m(int(pd.Timestamp(rec["t0"]).timestamp()))
if new1 is None:
    say("⚠️ تعذر جلب بيانات الدقيقة من البيانات؛ ستظهر الأعمدة الفعلية فارغة.")
step = pd.Timedelta(minutes=rec["step_min"])
t0 = pd.Timestamp(rec["last_candle"]) + step
P0 = rec["p0"]
head = f"توقع [{pick}] من {len(recs)} | السعر المبدئي: {P0:,.2f} | t0 = {t0:%Y-%m-%d %H:%M:%S} UTC"
say(head)
out_md.append(f"**{head}**\n")

# ---------- الأسعار الفعلية لكل أفق (تُحسب مرة واحدة وتُقارن بكل جدول) ----------
H_STATUS = {}      # m -> ("ok", avg, last, min, max) أو ("wait",) أو ("none",)
gaps = []
for m in VERIFY_HORIZONS:
    s = m // rec["step_min"]
    w0, w1 = t0, t0 + s * step
    if new1 is None:
        H_STATUS[m] = ("none",)
    elif new1.empty or new1.index.max() + step < w1:
        H_STATUS[m] = ("wait",)
    else:
        win = new1.loc[(new1.index >= w0) & (new1.index < w1)]
        if win.empty:
            H_STATUS[m] = ("none",)
        else:
            act = win["Close"]
            H_STATUS[m] = ("ok", float(act.mean()), float(act.iloc[-1]), float(win["Low"].min()), float(win["High"].max()))
            if len(act) < s or act.index[-1] != w1 - step:
                gaps.append(f"+{m}د ({len(act)} من {s} شمعة)")

def arr(d, key):
    return np.array(d[key]) if d.get(key) else None

def verify_table(spec):
    mid, lo, hi, emin, emax = (arr(spec, k) for k in ("mid", "lo", "hi", "emin", "emax"))
    rows, inside, checked = [], 0, 0
    for m in VERIFY_HORIZONS:
        s = m // rec["step_min"]
        if mid is None or s > len(mid):
            continue
        exp = [float(mid[:s].mean()), float(mid[s - 1]),
               float(lo[s - 1]) if lo is not None else "—",
               float(hi[s - 1]) if hi is not None else "—",
               float(emin[s - 1]) if emin is not None else "—",
               float(emax[s - 1]) if emax is not None else "—"]
        st = H_STATUS[m]
        if st[0] == "ok":
            act = [st[1], st[2], st[3], st[4], st[3], st[4]]
            err = fmt(float(mid[s - 1]) - st[2])
            move_p, move_a = float(mid[s - 1]) - P0, st[2] - P0
            dr = "—" if abs(move_p) < 0.01 else ("✅" if (move_p > 0) == (move_a >= 0) else "❌")
            inrange = "—"
            if lo is not None and hi is not None:
                ok = lo[s - 1] <= st[2] <= hi[s - 1]
                inrange = "✅" if ok else "❌"
                checked += 1
                inside += int(ok)
        else:
            txt = "لم تكتمل بعد" if st[0] == "wait" else "—"
            act, inrange = [txt] * 6, txt
            err, dr = txt, txt
        rows.append({"h": f"+{m}د", "pairs": list(zip(exp, act)), "inrange": inrange, "err": err, "dir": dr})
    return html_table(rows), inside, checked

# ---------- الجداول: كل نموذج على حدة ثم الجدول الجامع ----------
specs = []
models = rec.get("models") or {}
for name in (rec.get("models_used") or list(models.keys())):
    if name in models:
        specs.append((f"نموذج {name}", models[name]))
specs.append(("الجدول الجامع: المتوسط النهائي" if models else "التوقع", rec))

for title, spec in specs:
    html, inside, checked = verify_table(spec)
    out_md.append(f"\n### {title}\n")
    out_md.append(html)
    if checked:
        out_md.append(f"\nداخل النطاق: {inside} من {checked} فترة.")
    say(f"{title}: داخل النطاق {inside} من {checked}")

# ---------- دراسة الفريمات: كل مخرج مقابل الفعلي ----------
t = int(pd.Timestamp(rec["t0"]).timestamp())
nm = lambda p: "محايد" if abs(p - 0.5) < 0.005 else ("صاعد" if p > 0.5 else "هابط")
ok = lambda pred, real: "—" if real is None or pred == "محايد" else ("✅" if pred == real else "❌")
yn = lambda b: "ظهر" if b else "لم يظهر"
def table_md(title, head, rows):
    lines = [f"\n### {title}\n", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    out_md.extend(lines); say("\n".join(lines))

win_rows, model_rows, x_rows, mult_rows, eth_rows = [], [], [], [], []
study = [b for b in rec.get("study_b", []) if fr.comparable(b)]
try:
    end_all = min(int(time.time()) // 60 * 60, t + 1800)
    sec = feed.seconds(t - 600, end_all)
    base = sec["Close"][(sec.index >= pd.Timestamp(rec["t0"]) - pd.Timedelta(seconds=60)) & (sec.index < pd.Timestamp(rec["t0"]))].mean()
    xs = np.log(sec["Close"] / base) * 1e4
    xs = xs.reindex(pd.date_range(rec["t0"], periods=1800, freq="1s")).ffill(limit=30)
except Exception as e:
    say(f"تعذر جلب المسار الفعلي: {e}"); xs = None

def plabel(b):
    return f"{b['a']}–{b['m']}د" if "a" in b else f"{b['m']}د"

def winner(c, b, done):
    """صاعد إذا أغلقت الفترة عند سعر بدايتها أو فوقه"""
    s = feed.official(t + 60 * b.get("a", 0), c) if done else None
    e = feed.official(t + 60 * b["m"], c) if done else None
    return None if (s is None or e is None) else ("صاعد" if e >= s else "هابط")

def fair(b):
    part = None if xs is None else fr.period_path(xs, b)
    return None if part is None else fr.actual_fair(len(part) // 60, part, *fr.c_sd(rec, b))

def quotes(b, done):
    a = b.get("a", 0)
    return feed.market_quotes(b["m"] - a, t + 60 * a) if done else None

for b in study:
    m, label = b["m"], plabel(b)
    done = t + 60 * m <= time.time() - 60
    real = {c: winner(c, b, done) for c in ("btc", "eth")}
    r, na = real["btc"], "غير متاح"
    win_rows.append([label, nm(b["p_up"]), f"{b['p_up']:.1%}", r or na, ok(nm(b["p_up"]), r)])
    for name, p in b["models"].items():
        ep = b.get("eth_models", {}).get(name)
        model_rows.append([label, name, nm(p), f"{p:.1%}", ok(nm(p), r),
                           "—" if ep is None else nm(ep), "—" if ep is None else f"{ep:.1%}",
                           "—" if ep is None else ok(nm(ep), real["eth"])])
    if "p_agree" in b:
        pred = "يوافق" if b["p_agree"] >= 0.5 else "يخالف"
        act = None if (r is None or real["eth"] is None) else ("يوافق" if r == real["eth"] else "يخالف")
        eth_rows.append([label, nm(b["eth_p_up"]), real["eth"] or na, pred, f"{b['p_agree']:.1%}", act or na, ok(pred, act)])
    # المضاعفات: سوق حقيقي لفريمي 5 و15، وسعر عادل على المسار الفعلي لكل الفترات
    sources = []
    q = quotes(b, done)
    if q:
        sources.append(("سوق Polymarket", fr.mults(*q)))
    if done and fair(b) is not None:
        sources.append(("سعر عادل (مسار فعلي)", fair(b)))
    for src, a in sources or [(na, None)]:
        up_seen = None if a is None else a["max_up"] >= fr.TARGET_X
        dn_seen = None if a is None else a["max_dn"] >= fr.TARGET_X
        for side, key, seen in (("صاعد", "x_up", up_seen), ("هابط", "x_dn", dn_seen),
                                ("الاثنان", "x_both", None if a is None else up_seen and dn_seen)):
            x_rows.append([label, src, side, f"{b[key]:.0%}", na if seen is None else yn(seen),
                           "—" if seen is None else ("✅" if (b[key] >= 0.5) == seen else "❌")])
        for side, sk in (("صاعد", "up"), ("هابط", "dn")):
            for kind, kk in (("أدنى ×", "min_"), ("أعلى ×", "max_")):
                qt = b.get(kk + sk)
                if not qt:
                    continue
                v = None if a is None else a[kk + sk]
                mult_rows.append([label, src, side, kind, f"{qt[1]:.2f}", f"{qt[0]:.2f}–{qt[2]:.2f}",
                                  na if v is None else f"{v:.2f}",
                                  "—" if v is None else ("✅" if qt[0] - 0.005 <= v <= qt[2] + 0.005 else "❌")])

# ---------- الجدول المقابل لجدول التوقع: متوقع | فعلي ----------
def side_by_side():
    heads = [f"ظهور ×{fr.TARGET_X:g} صاعد", f"ظهور ×{fr.TARGET_X:g} هابط", "الاثنان معًا", "أعلى × صاعد", "أعلى × هابط"]
    h1 = '<tr><th rowspan="2">الفترة</th><th rowspan="2">المصدر</th>' + "".join(f'<th colspan="2">{h}</th>' for h in heads) + "</tr>"
    h2 = "<tr>" + "<th>متوقع</th><th>فعلي</th>" * len(heads) + "</tr>"
    body = ""
    for b in study:
        m = b["m"]
        done = t + 60 * m <= time.time() - 60
        src = []
        if done and fair(b) is not None:
            src.append(("مسار فعلي", fair(b)))
        q = quotes(b, done)
        if q:
            src.append(("Polymarket", fr.mults(*q)))
        for name, a in src or [("—", None)]:
            cells = [plabel(b), name]
            up = None if a is None else a["max_up"] >= fr.TARGET_X
            dn = None if a is None else a["max_dn"] >= fr.TARGET_X
            for key, seen in (("x_up", up), ("x_dn", dn), ("x_both", None if a is None else up and dn)):
                cells += [f"{b[key]:.0%}", "لم تكتمل" if seen is None else ("✅ ظهر" if seen else "❌ لم يظهر")]
            for key in ("max_up", "max_dn"):
                v = b[key]
                cells += [f"×{v[1]:.1f} [{v[0]:.1f}–{v[2]:.1f}]", "لم تكتمل" if a is None else f"×{a[key]:.1f}"]
            body += "<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
            say(" | ".join(cells))
    out_md.append("\n### ظهور ×3 وأعلى مضاعف: المتوقع أمام الفعلي\n")
    out_md.append(f'<table dir="rtl"><thead>{h1}{h2}</thead><tbody>{body}</tbody></table>')

if study:
    side_by_side()

table_md("الفائز (Chainlink الرسمي)", ["الفترة", "المتوقع", "احتمال الصاعد", "الفعلي", "النتيجة"], win_rows)
table_md("تصويت كل نموذج", ["الفترة", "النموذج", "BTC المتوقع", "احتمال", "نتيجة", "ETH المتوقع", "احتمال", "نتيجة"], model_rows)
table_md("توافق الإيثيريوم مع البيتكوين", ["الفترة", "ETH المتوقع", "ETH الفعلي", "التوقع", "احتمال التوافق", "الفعلي", "النتيجة"], eth_rows)
table_md("ظهور ×3", ["الفترة", "المصدر", "الاتجاه", "الاحتمال المتوقع", "الفعلي", "النتيجة"], x_rows)
table_md("مجال المضاعف", ["الفترة", "المصدر", "الاتجاه", "النوع", "الوسيط المتوقع", "نصف الحالات", "الفعلي", "داخل المجال؟"], mult_rows)
out_md.append("\nالأوزان المستعملة: " + " ، ".join(f"{k} {v}" for k, v in rec.get("weights", {}).items())
              + " | لم تشارك: " + ("، ".join(rec.get("models_failed", [])) or "لا شيء")
              + f" | DVOL: {rec.get('dvol')} | دفتر الأوامر عند التوقع: {rec.get('ob')}")

out_md.append("\n(المتوقع أن يقع نحو 90% من الفترات داخل النطاق على المدى الطويل، وتوقع واحد لا يكفي للحكم.)")
if gaps:
    g = "⚠️ نقص في شموع البيانات داخل هذه الفترات، فالأرقام الفعلية لها تقريبية: " + " ، ".join(gaps)
    say(g); out_md.append("\n" + g)
out_md.append("\n> جداول الآفاق تُحسب من لحظة t0 حتى نهاية الأفق. فترات الفائز متتالية، وكل منها يُقاس من سعره الفعلي عند بدايتها. المتوسط وآخر سعر من إغلاقات شموع الدقيقة، والأدنى والأعلى من أدنى وأعلى قيمة لشموع الفترة. نماذج الجداول الأربعة تُقارن بقيمها كما هي قبل التقليص. ليست نصيحة مالية.")

# ---------- الجدول الختامي: المتوقع ← الفعلي ----------
def summary_table():
    rows = []
    for b in study:
        m = b["m"]
        done = t + 60 * m <= time.time() - 60
        a = None
        if done:
            a = fair(b)
        real = {c: winner(c, b, done) for c in ("btc", "eth")}
        pred = nm(b["p_up"])
        wait = "⏳"
        def side(sk):
            lo, hi = b.get("min_" + sk), b.get("max_" + sk)
            p = f"×{lo[1]:.2f}→×{hi[1]:.1f}" if lo else f"أعلى ×{hi[1]:.1f}"
            r = wait if a is None else f"×{a['min_' + sk]:.2f}→×{a['max_' + sk]:.1f}"
            return f"{p} ◄ {r}"
        both = wait if a is None else ("ظهر" if a["max_up"] >= fr.TARGET_X and a["max_dn"] >= fr.TARGET_X else "لم يظهر")
        agree = "—"
        if "p_agree" in b:
            r = wait if (real["btc"] is None or real["eth"] is None) else ("وافق" if real["btc"] == real["eth"] else "خالف")
            agree = f"{b['p_agree']:.0%} ◄ {r}"
        rows.append([plabel(b), f"{pred} ({b['p_up']:.0%} / {1 - b['p_up']:.0%}) ◄ {real['btc'] or wait} {ok(pred, real['btc'])}",
                     side("up"), side("dn"), f"{b['x_both']:.0%} ◄ {both}", agree])
    table_md("الخلاصة (المتوقع ◄ الفعلي)",
             ["الفترة", "الاتجاه (صاعد / هابط)", "× الصاعد (أقل→أعلى)", "× الهابط (أقل→أعلى)", f"×{fr.TARGET_X:g} للاتجاهين", "توافق الإيثيريوم"], rows)

if study:
    summary_table()
write_summary()
