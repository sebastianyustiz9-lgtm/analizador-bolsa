"""Examen Buffett y prueba histórica con los balances oficiales que las empresas entregan a la SEC.
Corre una vez por semana. Crea historia.json. No usa datos del futuro: en cada fecha solo cuenta lo que ya estaba publicado."""
import io, json, os, sys, time, datetime as dt, re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, pandas as pd
from analizador import diez, LISTA_EEUU, REPETIDAS, SECTOR, PESOS, pct, prom, limpio, num, valor

AQUI = Path(__file__).parent
np.seterr(all="ignore")   # dividir por cero da infinito o vacío, no detiene la prueba
# La SEC pide que cada robot diga quién es y cómo contactarlo. El correo va en el secreto SEC_CORREO, nunca en el código
UA = {"User-Agent": "analizador-bolsa " + os.environ.get("SEC_CORREO", "")}
FLUJO = {"gan": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
 "ope": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
 "inv": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets", "PaymentsToAcquireOtherPropertyPlantAndEquipment"],
 "ven": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
 "bru": ["GrossProfit"], "cos": ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"], "ebit": ["OperatingIncomeLoss", "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"],
 "inte": ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"], "div": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"], "acc": ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]}
SALDO = {"pat": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "act": ["Assets"], "ac": ["AssetsCurrent"], "pc": ["LiabilitiesCurrent"], "fijo": ["PropertyPlantAndEquipmentNet"], "efe": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"], "dc": ["LongTermDebtCurrent", "DebtCurrent"],
 "deu": ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"]}
DIAS = dt.date.fromisoformat


def leer(hechos):
    """Tabla con cada dato anual: qué, fin del año, cuándo se publicó y valor."""
    g = hechos.get("facts", {}).get("us-gaap", {}); filas = []
    for grupo, flujo in ((FLUJO, True), (SALDO, False)):
        for k, nombres in grupo.items():
            for orden, n in enumerate(nombres):
                for u, xs in g.get(n, {}).get("units", {}).items():
                    if u not in ("USD", "shares"): continue
                    for x in xs:
                        if not x.get("form", "").startswith("10-K"): continue
                        if flujo and not ("start" in x and 340 <= (DIAS(x["end"]) - DIAS(x["start"])).days <= 385): continue
                        filas.append((k, x["end"], x["filed"], orden, float(x["val"])))
    return pd.DataFrame(filas, columns=["k", "fin", "pub", "orden", "v"])

def hasta(t, fecha):
    """Serie anual de cada dato con lo publicado hasta esa fecha: {dato: Serie por fin de año}."""
    t = t[t["pub"] <= fecha].sort_values(["orden", "pub"], ascending=[False, True]).drop_duplicates(["k", "fin"], keep="last")
    s = {k: x.set_index("fin")["v"].sort_index() for k, x in t.groupby("k")}
    if "gan" not in s or "act" not in s: return {}
    fines = set(s["gan"].index)      # los saldos de trimestres sueltos no cuentan
    return {k: v[[i for i in v.index if i in fines]] for k, v in s.items()}

def u(s, k, i=-1):
    """Valor del año i contando desde el último año con ganancias, no desde el último dato que exista."""
    g = s.get("gan"); x = s.get(k)
    return np.float64(x.get(g.index[i], np.nan)) if g is not None and x is not None and len(g) >= abs(i) else np.nan


# ---------- examen Buffett ----------
def buffett(s, precio, factor, sector):
    if not s or len(s["gan"]) < 8: return None
    g = s["gan"].iloc[-10:]; n = len(g); fin = sector == "Finanzas"
    if (pd.Timestamp(g.index[-1]) < pd.Timestamp.today() - pd.Timedelta(days=560)): return None
    vac = pd.Series(dtype=float); pat = s.get("pat", vac).reindex(g.index); roe = (g / pat.where(pat > 0)).dropna()
    ini, ult = g.iloc[:3].mean(), g.iloc[-3:].mean(); crec = (ult / ini) ** (1 / (n - 3)) - 1 if ini > 0 and ult > 0 else np.nan
    inv = s.get("inv", vac).reindex(g.index).fillna(0); fcf = (s.get("ope", vac).reindex(g.index) - inv).dropna()
    acc = u(s, "acc") * factor; deu = u(s, "deu"); r = {"años": n, "roe": roe.mean() if len(roe) >= 6 else np.nan, "crec": crec}
    c = [("Ganó dinero todos los años, al menos 8", bool((g > 0).all())),
      ("Rentabilidad promedio de 15% o más, casi sin años malos", bool(len(roe) >= 6 and roe.mean() >= .15 and (roe < .10).sum() <= 2)),
      ("Sus ganancias crecieron 3% o más al año", bool(crec >= .03))]
    if not fin:
        c += [("Podría pagar su deuda con 4 años de ganancias", bool(g.iloc[-1] > 0 and (np.isnan(deu) or deu <= 4 * g.iloc[-1]))),
          ("Sus ganancias llegan en efectivo", bool(len(fcf) >= 6 and g.sum() > 0 and fcf.sum() >= .7 * g[fcf.index].sum()))]
        base = fcf.iloc[-3:].mean() if len(fcf) >= 3 else np.nan
        if base > 0 and acc > 0 and precio > 0:
            k = float(np.clip(crec if crec == crec else 0, 0, .08))
            r["bajo"], r["alto"] = valor(base, k / 2, .11) / acc, valor(base, k, .09) / acc
            c.append(("Margen de seguridad: cuesta menos que un cálculo prudente de su valor", bool(precio <= r["bajo"])))
        else: c.append(("Margen de seguridad: cuesta menos que un cálculo prudente de su valor", False))
    return {**r, "c": [[a, b] for a, b in c], "n": sum(b for _, b in c), "de": len(c)}


# ---------- maestros en el pasado ----------
def maestros(s, cap, sec, precio, fac):
    """Lo que cada maestro habría visto ese día. g_, b_, l_, s_ cuentan criterios cumplidos."""
    z = lambda k, i=-1: u(s, k, i); g = s["gan"].iloc[-10:]; n = len(g); fin, bas = sec == "Finanzas", sec == "Servicios básicos"
    vac = pd.Series(dtype=float); pat, act = z("pat"), z("act"); ult = np.float64(g.iloc[-1]); cap = np.float64(cap); p3 = cap / g.iloc[-3:].mean() if n >= 3 and g.iloc[-3:].mean() > 0 else np.nan
    pe = cap / ult if ult > 0 else np.nan; pb = cap / pat if pat > 0 else np.nan; td = np.nan_to_num(z("deu")) + np.nan_to_num(z("dc")); efe = np.nan_to_num(z("efe"))
    cr = (g.iloc[-1] / g.iloc[-4]) ** (1/3) - 1 if n >= 4 and g.iloc[-4] > 0 and ult > 0 else np.nan; div = np.nan_to_num(z("div")); dy = div / cap * 100
    roe = (g / s.get("pat", vac).reindex(g.index).where(lambda x: x > 0)).dropna(); f = (s.get("ope", vac).reindex(g.index) - s.get("inv", vac).reindex(g.index).fillna(0)).dropna()
    eb, bru = z("ebit"), z("bru") if z("bru") == z("bru") else z("ven") - z("cos"); ev = cap + td - efe; o = {}
    o["g_"] = sum(map(bool, [fin or z("ac") >= 2 * z("pc"), n >= 5 and (g > 0).all(), div > 0, n >= 5 and ult > g.iloc[0], p3 <= 15, pe * pb <= 22.5]))
    cb = (g.iloc[-3:].mean() / g.iloc[:3].mean()) ** (1 / max(n - 3, 1)) - 1 if n >= 5 and g.iloc[:3].mean() > 0 and g.iloc[-3:].mean() > 0 else np.nan
    base = f.iloc[-3:].mean() if len(f) >= 3 else np.nan; mar = base > 0 and cap > 0 and cap <= valor(base, float(np.clip(cb if cb == cb else 0, 0, .08)) / 2, .11)
    o["b_"] = np.nan if fin or n < 5 else sum(map(bool, [(g > 0).all(), len(roe) >= 5 and roe.mean() >= .15 and (roe < .10).sum() <= 2, cb >= .03, ult > 0 and td <= 4 * ult, len(f) >= 5 and f.sum() >= .7 * g.sum() > 0, mar]))
    o["l_"] = sum(map(bool, [.15 <= cr <= .30, cr > 0 and pe / (cr * 100 + dy) <= 1, not fin and pat > 0 and td <= .25 * pat, pe < 30]))
    fc = f.iloc[-1] if len(f) else np.nan; it = z("inte")
    o["s_"] = np.nan if fin else sum(map(bool, [act > z("pc") and eb / (act - z("pc")) >= .2, bru / z("ven") >= .4, eb / z("ven") >= .15, ult > 0 and fc >= .8 * ult, eb >= 10 * abs(it) if it == it else eb > td, fc / cap >= .033]))
    ne = z("ac") - z("pc") + z("fijo") - efe
    o["ey"] = np.nan if fin or not ev > 0 else eb / ev; o["roc"] = np.nan if fin or bas or not ne == ne else (9.0 if ne <= 0 and eb > 0 else min(eb / ne, 9.0) if ne > 0 else np.nan)
    q = lambda a, b, i: z(a, i) / z(b, i) if z(b, i) else np.nan
    sen = [ult / act > 0, z("ope") > 0, q("gan", "act", -1) > q("gan", "act", -2), z("ope") > ult, np.nan_to_num(q("deu", "act", -1)) <= np.nan_to_num(q("deu", "act", -2)), q("ac", "pc", -1) > q("ac", "pc", -2),
      z("acc") <= z("acc", -2) * 1.005, q("bru", "ven", -1) > q("bru", "ven", -2), q("ven", "act", -1) > q("ven", "act", -2)]
    o["fs"] = np.nan if fin else sum(map(bool, sen)); o["o_"] = sum(map(bool, [cr >= .25, pat > 0 and ult / pat >= .17])); return o

NOMBRES = {"graham": "Benjamin Graham", "buffett": "Warren Buffett", "lynch": "Peter Lynch", "greenblatt": "Joel Greenblatt", "oneil": "William O'Neil", "smith": "Terry Smith", "carlisle": "Tobias Carlisle", "piotroski": "Joseph Piotroski"}
def elegir(f, n=20):
    """Las 20 empresas que cada maestro habría preferido ese día. Los empates se resuelven por la más barata."""
    b = pct(f.nor).fillna(0) / 1000; k = {}
    k["graham"], k["buffett"], k["lynch"], k["smith"] = f.g_ + b, f.b_ + b, f.l_ + b, f.s_ + b
    k["greenblatt"] = pct(f.ey) + pct(f.roc); k["carlisle"] = f.ey
    k["oneil"] = f.o_ + (f.rs.rank(pct=True) >= .8) + (f.mx >= -.15) + f.rs.rank(pct=True) / 10
    k["piotroski"] = f.fs.where((f.pb > 0) & (f.pb.rank(pct=True) >= .8)) + b
    return {m: list(f.loc[v.dropna().sort_values(ascending=False).index[:n], "t"]) for m, v in k.items()}


def votos(f):
    """Cuántos maestros aprueban de verdad (todas sus reglas), igual que en la app. Sin O'Neil: pide datos trimestrales."""
    ey, pb = f.ey.rank(pct=True), f.pb.where(f.pb > 0).rank(pct=True)
    v = [f.g_ >= 6, f.b_ >= 6, f.l_ >= 4, f.s_ >= 6, (f.roc >= .25) & (ey >= .8), (ey >= .9), (pb >= .8) & (f.fs >= 7)]
    return sum(x.fillna(False).astype(int) for x in v)


# ---------- prueba histórica ----------
def foto(tablas, meta, cierre, ajus, cortes, T):
    """Mide a todas las empresas en la fecha T con lo que se sabía ese día."""
    f = []
    for t, tb in tablas.items():
        if meta[t][1] > T or t not in cierre: continue          # solo si ya estaba en el índice
        p, a = cierre[t].loc[:T].dropna(), ajus[t].loc[:T].dropna()
        if len(a) < 260 or (pd.Timestamp(T) - a.index[-1]).days > 7: continue
        s = hasta(tb, T)
        if not s or len(s["gan"]) < 2 or pd.Timestamp(s["gan"].index[-1]) < pd.Timestamp(T) - pd.Timedelta(days=560): continue
        pub = tb[(tb.k == "acc") & (tb["pub"] <= T)]["pub"].max(); cor = cortes.get(t, pd.Series(dtype=float))
        fac = float(cor[cor.index > pd.Timestamp(pub)].prod()) if len(cor) and isinstance(pub, str) else 1.0
        cap = p.iloc[-1] * u(s, "acc") * fac; ac, g = u(s, "act"), u(s, "gan"); pa = u(s, "pat"); cr = lambda k: u(s, k) / abs(u(s, k, -2)) - np.sign(u(s, k, -2)) if u(s, k, -2) else np.nan
        cap = cap if cap > 1e9 else np.nan                       # un valor de mercado absurdo delata un dato malo
        ma = maestros(s, cap, meta[t][0], p.iloc[-1], fac)
        f.append(dict(**ma, rs=a.iloc[-1]/a.iloc[-253]-1, mx=a.iloc[-1]/a.iloc[-252:].max()-1, t=t, sec=meta[t][0], pe=g/cap, pb=pa/cap, fcf=(u(s, "ope") - np.nan_to_num(u(s, "inv")))/cap, nor=s["gan"].iloc[-4:].mean()/cap,
          roe=g/pa if pa > 0 else np.nan, roa=g/ac, bru=u(s, "bru")/ac, deu=u(s, "deu")/ac, dv=cr("ven"), dg=np.clip(cr("gan"), -1, 1),
          droa=g/ac - u(s, "gan", -2)/u(s, "act", -2), pap=(g - u(s, "ope"))/ac, dac=cr("act"), mom=a.iloc[-22]/a.iloc[-253]-1,
          s200=a.iloc[-1]/a.iloc[-200:].mean()-1, vol=a.pct_change().iloc[-252:].std(), cai=(a.iloc[-504:]/a.iloc[-504:].cummax()-1).min()))
    f = pd.DataFrame(f)
    if len(f) < 100: return f
    F = f.sec.eq("Finanzas")
    X = pd.DataFrame({"valor": prom(pct(f.pe), pct(f.nor), pct(f.pb), pct(f.fcf.where(~F))),
      "calidad": prom(pct(f.roe), pct(f.roa), pct(f.bru.where(~F)), pct(f.deu.where(~F), False)),
      "solidez": prom(pct(f.droa), pct(f.pap, False), pct(f.dac, False)).where(~F), "crecimiento": prom(pct(f.dv), pct(f.dg)),
      "tendencia": prom(pct(f.mom), pct(f.s200)), "estabilidad": prom(pct(f.vol, False), pct(f.cai))})
    w = pd.Series({k: PESOS[k] for k in X}); cob = X.notna().mul(w).sum(axis=1)
    f["x"] = (X.mul(w).sum(axis=1) / cob).where(cob >= .6 * w.sum())
    return f

REP = {}
def reparto():
    o = {}
    for k, l in REP.items():
        x = pd.concat(l); c = (1 + x).cumprod(); a = [float((1 + y).prod() - 1) for y in l]; h = len(l) // 2; g = lambda z: float(np.prod([1 + y for y in z]) ** (1 / len(z)) - 1)
        o[k] = {"an": g(a), "ca": float((c / c.cummax() - 1).min()), "vol": float(x.std() * 252 ** .5), "peor": min(a), "neg": sum(y < 0 for y in a), "m1": g(a[:h]), "m2": g(a[h:]), "gana": None}
        o[k]["gana"] = sum(y > float((1 + z).prod() - 1) for y, z in zip(a, REP["fondo"])) if "fondo" in REP else None
        print("reparto", k, {i: round(j, 4) for i, j in o[k].items() if j is not None})
    return o

def prueba(tablas, meta, cierre, ajus, cortes, spy, hoy, n=20, costo=.001):
    fin_mes = lambda y: spy.loc[:f"{y}-06-30"].index[-1]
    años, antes, r, prev = range(2012, hoy.year + (hoy.month > 6)), set(), [], {}
    for y in años:
        T0 = fin_mes(y)
        if pd.Timestamp(f"{y+1}-06-30") > spy.index[-1]: break
        T1 = fin_mes(y + 1); f = foto(tablas, meta, cierre, ajus, cortes, str(T0.date()))
        if len(f) < 100: continue
        def ren(t):
            s = ajus[t].loc[T0:T1].dropna(); return s.iloc[-1] / s.iloc[0] - 1 if len(s) > 5 else np.nan
        f["r"] = [ren(t) for t in f.t]; f = f[f.r.notna() & f.x.notna()].sort_values("x", ascending=False)
        top, sec = [], {}
        for z in f.itertuples():
            if sec.get(z.sec, 0) < 5: top.append(z.t); sec[z.sec] = sec.get(z.sec, 0) + 1
            if len(top) == n: break
        cam = len(set(top) - antes) / n; antes = set(top); q = f[f.t.isin(top)]
        ms = {}
        for m, l in elegir(f, n).items():
            if len(l) < 10: continue
            ms[m] = f[f.t.isin(l)].r.mean() - 2 * costo * len(set(l) - prev.get(m, set())) / len(l); prev[m] = set(l)
        # Reglas fijadas antes de ver el resultado: 2 o más y 3 o más maestros, con y sin precio en alza
        vo = votos(f); co = {}
        for k, c in {"dos": vo >= 2, "tres": vo >= 3, "dos_alza": (vo >= 2) & (f.s200 > 0), "tres_alza": (vo >= 3) & (f.s200 > 0)}.items():
            q2 = f[c]; nuevas = len(set(q2.t) - prev.get(k, set())) / max(len(q2), 1); prev[k] = set(q2.t)
            co[k] = {"n": len(q2), "r": q2.r.mean() - 2 * costo * nuevas if len(q2) else None, "mal": (q2.r < -.2).mean() if len(q2) else None, "pie": (q2.r < 0).mean() if len(q2) else None}
        l = diez(f.t, vo, f.nor, f.sec); q3 = f[f.t.isin(l)]; nu = len(set(l) - prev.get("diez", set())) / max(len(l), 1); prev["diez"] = set(l)
        az = np.random.default_rng(y); dd = f[vo >= 2].r.values
        co["diez"] = {"n": len(l), "r": q3.r.mean() - 2 * costo * nu, "mal": (q3.r < -.2).mean(), "pie": (q3.r < 0).mean(), "l": l,
          "azar": sorted(float(az.choice(dd, min(10, len(dd)), replace=False).mean()) for _ in range(400))[::20]}
        # Lo peor que cayeron juntas dentro del año, con dinero repartido por igual
        w = pd.DataFrame({t: ajus[t].loc[T0:T1] for t in l}).ffill(); w = (w / w.iloc[0]).mean(axis=1); co["diez"]["cur"] = [round(float(x), 4) for x in w.resample("ME").last()]; co["diez"]["cae"] = float((w / w.cummax() - 1).min())
        # ¿Mejora mezclar maestros y seguridad? Fijado antes de ver el resultado. Seguridad = poca inestabilidad y poca caída hasta ese día
        es = prom(pct(f.vol, False), pct(f.cai)).fillna(0)
        for k, ok_, vt_ in (("mezcla", (vo >= 2) & (es >= 50), vo), ("calma", (f.pe >= 1 / 35), 2 + es), ("verdecalma", vo >= 2, 2 + es)):
            l2 = diez(f.t[ok_], vt_[ok_], f.nor[ok_], f.sec[ok_]); q5 = f[f.t.isin(l2)]; nv = len(set(l2) - prev.get(k, set())) / max(len(l2), 1); prev[k] = set(l2)
            w = pd.DataFrame({t: ajus[t].loc[T0:T1] for t in l2}).ffill(); w = (w / w.iloc[0]).mean(axis=1)
            co[k] = {"n": len(l2), "r": q5.r.mean() - 2 * costo * nv if len(l2) else None, "mal": (q5.r < -.2).mean() if len(l2) else None, "pie": (q5.r < 0).mean() if len(l2) else None, "cae": float((w / w.cummax() - 1).min()) if len(l2) else None}
            print("otra", k, y + 1, len(l2), co[k])
        print("diez", y + 1, len(l), round(co["diez"]["r"], 3), l)
        # Formas de repartir entre las 10, fijadas antes de ver el resultado. El riesgo se mide con el año anterior a la compra.
        X = pd.DataFrame({t: ajus[t].loc[T0:T1] for t in l}).ffill(); X = X / X.iloc[0]; vv = pd.Series({t: ajus[t].loc[:T0].iloc[-253:].pct_change().std() for t in l}); vt = pd.Series(dict(zip(f.t, vo)))[l]
        fo = spy.loc[T0:T1]; fo = fo / fo.iloc[0]
        for k, w in {"igual": vv * 0 + 1, "riesgo": 1 / vv, "maestros": vt.astype(float)}.items():
            q4 = (X * (w / w.sum())).sum(axis=1).reindex(fo.index).ffill()
            for a in ((1.,) if k == "maestros" else (.2, .4, .6, .8, 1.)): REP.setdefault(f"{k}_{int(a*100)}", []).append((a * q4 + (1 - a) * fo).pct_change().dropna())
        REP.setdefault("fondo", []).append(fo.pct_change().dropna())
        r.append({"co": co, "malu": (f.r < -.2).mean(), "pieu": (f.r < 0).mean(), "ma": ms, "y": y + 1, "m": q.r.mean() - 2 * costo * cam, "u": f.r.mean(), "s": spy[T1] / spy[T0] - 1, "peor": f.tail(n).r.mean(), "emp": len(f)})
        print(y + 1, {k: round(v, 3) for k, v in r[-1].items() if k not in ("ma", "co")}, {k: round(v, 3) for k, v in ms.items()})
    return r


GRANDES = {"1067983": "Berkshire Hathaway", "1336528": "Bill Ackman", "1536411": "Stanley Druckenmiller", "1656456": "David Tepper", "1061768": "Seth Klarman", "1647251": "Chris Hohn", "1709323": "Li Lu", "1569205": "Terry Smith", "1040273": "Daniel Loeb", "1112520": "Chuck Akre"}
def norm(n):
    n = re.sub(r"[^A-Z0-9 ]", "", n.upper().replace("&", " ").replace("-", " ").replace("/", " "))
    return " ".join(w for w in n.split() if w not in {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "COS", "LTD", "PLC", "THE", "SA", "NV", "AG", "LLC", "LP", "HLDGS", "HLDG", "HOLDINGS", "HOLDING", "GROUP", "GRP", "NEW", "DEL", "DE", "CL", "A", "B", "C", "COM", "CLASS", "INTL", "INTERNATIONAL", "ADR", "SPONSORED", "LIMITED", "MD", "OHIO"})
def grandes():
    """Lo que declararon tener al cierre del último trimestre. Sin opciones, ventas en corto ni bolsas de otros países."""
    import requests
    pide = lambda x: (time.sleep(.2), requests.get(x, headers=UA, timeout=40))[1]; o = []
    tick = {}
    for v in pide("https://www.sec.gov/files/company_tickers.json").json().values(): tick.setdefault(norm(v["title"]), v["ticker"])
    for cik, quien in GRANDES.items():
        try:
            j = pide(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json").json(); b = j["filings"]["recent"]
            i = next(i for i, x in enumerate(b["form"]) if x == "13F-HR"); base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{b['accessionNumber'][i].replace('-', '')}"
            a = [x["name"] for x in pide(base + "/index.json").json()["directory"]["item"] if x["name"].lower().endswith(".xml") and "primary" not in x["name"].lower()]
            x = ET.fromstring(re.sub(rb'\sxmlns(:\w+)?="[^"]+"|(?<=<)\w+:|(?<=</)\w+:|\s\w+:schemaLocation="[^"]+"', b"", pide(f"{base}/{a[0]}").content)); s = {}
            for z in x.iter("infoTable"):
                if z.findtext("putCall"): continue
                n = z.findtext("nameOfIssuer").strip(); s[n] = s.get(n, 0) + float(z.findtext("value"))
            tot = sum(s.values()); o.append({"q": quien, "firma": j["name"], "f": b["reportDate"][i], "n": len(s), "top": [[k.title(), v / tot, tick.get(norm(k))] for k, v in sorted(s.items(), key=lambda q: -q[1])[:25]]})
            print("13F", quien, "|", j["name"], b["reportDate"][i], len(s), [(k[2], round(k[1], 3)) for k in o[-1]["top"][:5]])
        except Exception as e: print("sin 13F", quien, type(e).__name__, str(e)[:100])
    return o


def main():
    import requests, yfinance as yf
    if "@" not in UA["User-Agent"]: sys.exit("Falta guardar el secreto SEC_CORREO.")
    t = pd.read_csv(io.StringIO(requests.get(LISTA_EEUU, timeout=30).text)); t = t[~t.Symbol.isin(REPETIDAS)]
    t["s"] = t.Symbol.str.replace(".", "-"); meta = {s: (SECTOR.get(g, "Otro"), d if isinstance(d, str) else "1900-01-01") for s, g, d in zip(t.s, t["GICS Sector"], t["Date added"])}
    tablas = {}
    for s, c in zip(t.s, t.CIK):
        for k in range(3):
            try:
                q = requests.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(c):010d}.json", headers=UA, timeout=60)
                if q.status_code == 404: break
                q.raise_for_status(); tablas[s] = leer(q.json()); break
            except Exception as e:
                print("reintento", s, type(e).__name__, str(e)[:120]); time.sleep(3 * (k + 1))
        if len(tablas) == 0 and s == t.s.iloc[4]: sys.exit("La SEC no responde a este robot: se detiene.")
        if len(tablas) % 100 == 0: print("van", len(tablas), time.strftime("%H:%M:%S"))
        time.sleep(.15)
    print("con balances oficiales:", len(tablas))
    cie, aju, cor = {}, {}, {}
    for i in range(0, len(t), 60):
        d = yf.download(list(t.s[i:i+60]), start="2010-06-01", auto_adjust=False, actions=True, progress=False, threads=True)
        for s in t.s[i:i+60]:
            try: a, b, c = d["Close"][s].dropna(), d["Adj Close"][s].dropna(), d["Stock Splits"][s]
            except KeyError: continue
            if len(b): cie[s], aju[s], cor[s] = a, b, c[c > 0]
        time.sleep(2)
    spy = yf.download("SPY", start="2010-06-01", auto_adjust=False, progress=False)["Adj Close"]["SPY"].dropna()
    hoy = dt.date.today(); ex = {}
    for s, tb in tablas.items():
        if s not in cie or tb.empty: continue
        pub = tb[tb.k == "acc"]["pub"].max(); c = cor[s]; fac = float(c[c.index > pd.Timestamp(pub)].prod()) if len(c) and isinstance(pub, str) else 1.0
        try: b = buffett(hasta(tb, str(hoy)), float(cie[s].iloc[-1]), fac, meta[s][0])
        except Exception as e: print("examen", s, type(e).__name__, e); continue
        if b: ex[s] = b
    r = prueba(tablas, meta, cie, aju, cor, spy, hoy)
    try: gr = grandes()
    except Exception as e: print("sin grandes", type(e).__name__, e); gr = []
    print("exámenes", len(ex), "grandes", len(gr))
    if len(ex) < 200 or len(r) < 8: sys.exit("Muy pocos datos: queda la versión anterior.")
    (AQUI / "historia.json").write_text(json.dumps(limpio({"fecha": str(hoy), "ex": ex, "pru": r, "rep": reparto(), "gr": gr}), ensure_ascii=False))

if __name__ == "__main__": main()
