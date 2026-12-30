"""Examen Buffett y prueba histórica con los balances oficiales que las empresas entregan a la SEC.
Corre una vez por semana. Crea historia.json. No usa datos del futuro: en cada fecha solo cuenta lo que ya estaba publicado."""
import io, json, os, sys, time, datetime as dt, re
import xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, pandas as pd
from analizador import LISTA_EEUU, REPETIDAS, SECTOR, PESOS, pct, prom, limpio, num, valor

AQUI = Path(__file__).parent
# La SEC pide que cada robot se identifique con un correo de contacto real: va en el secreto SEC_CORREO, nunca en el código
UA = {"User-Agent": "analizador-bolsa " + os.environ.get("SEC_CORREO", "")}
FLUJO = {"gan": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
 "ope": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
 "inv": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets", "PaymentsToAcquireOtherPropertyPlantAndEquipment"],
 "ven": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet", "RevenueFromContractWithCustomerIncludingAssessedTax"],
 "bru": ["GrossProfit"], "acc": ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]}
SALDO = {"pat": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "act": ["Assets"],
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
    return float(x.get(g.index[i], np.nan)) if g is not None and x is not None and len(g) >= abs(i) else np.nan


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
        f.append(dict(t=t, sec=meta[t][0], pe=g/cap, pb=pa/cap, fcf=(u(s, "ope") - np.nan_to_num(u(s, "inv")))/cap, nor=s["gan"].iloc[-4:].mean()/cap,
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

def prueba(tablas, meta, cierre, ajus, cortes, spy, hoy, n=20, costo=.001):
    fin_mes = lambda y: spy.loc[:f"{y}-06-30"].index[-1]
    años, antes, r = range(2012, hoy.year + (hoy.month > 6) ), set(), []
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
        r.append({"y": y + 1, "m": q.r.mean() - 2 * costo * cam, "u": f.r.mean(), "s": spy[T1] / spy[T0] - 1, "peor": f.tail(n).r.mean(), "emp": len(f)})
        print(y + 1, {k: round(v, 3) for k, v in r[-1].items()})
    return r


def berkshire():
    import requests
    b = requests.get("https://data.sec.gov/submissions/CIK0001067983.json", headers=UA, timeout=30).json()["filings"]["recent"]
    i = next(i for i, x in enumerate(b["form"]) if x == "13F-HR"); dirr = f"https://www.sec.gov/Archives/edgar/data/1067983/{b['accessionNumber'][i].replace('-', '')}"
    arch = [x["name"] for x in requests.get(dirr + "/index.json", headers=UA, timeout=30).json()["directory"]["item"] if x["name"].endswith(".xml") and "primary" not in x["name"]]
    x = ET.fromstring(re.sub(rb'\sxmlns(:\w+)?="[^"]+"|(?<=<)\w+:|(?<=</)\w+:|\s\w+:schemaLocation="[^"]+"', b"", requests.get(f"{dirr}/{arch[0]}", headers=UA, timeout=30).content)); s = {}
    for z in x.iter("infoTable"): s[z.findtext("nameOfIssuer").strip().title()] = s.get(z.findtext("nameOfIssuer").strip().title(), 0) + float(z.findtext("value"))
    tot = sum(s.values()); return {"fecha": b["reportDate"][i], "n": len(s), "top": [[k, v / tot] for k, v in sorted(s.items(), key=lambda q: -q[1])[:10]]}


def main():
    import requests, yfinance as yf
    if not UA["User-Agent"].count("@"): sys.exit("Falta el correo de contacto que pide la SEC.")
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
    try: bk = berkshire()
    except Exception as e: print("sin Berkshire", type(e).__name__, e); bk = None
    print("exámenes", len(ex), "Berkshire", bk and bk["fecha"])
    if len(ex) < 200 or len(r) < 8: sys.exit("Muy pocos datos: queda la versión anterior.")
    (AQUI / "historia.json").write_text(json.dumps(limpio({"fecha": str(hoy), "ex": ex, "pru": r, "bk": bk}), ensure_ascii=False))

if __name__ == "__main__": main()
