"""Ocho métodos de maestros de los futuros, medidos con la misma vara en cada mercado.
Todos dan una posición: 1 compra, -1 apuesta a la baja, 0 fuera. Se decide al cierre y se ejecuta al cierre siguiente."""
import json, time
import numpy as np, pandas as pd

MET = {"dennis": "Richard Dennis", "donchian": "Richard Donchian", "seykota": "Ed Seykota", "tudor": "Paul Tudor Jones", "parker": "Jerry Parker", "doce": "Moskowitz, Ooi y Pedersen", "raschke": "Linda Raschke", "williams": "Larry Williams", "shapiro": "Jason Shapiro"}

def canal(d, ent, sal):
    c = d.Close.values; H, L = d.High, d.Low; a, b = H.rolling(ent).max().shift(1).values, L.rolling(ent).min().shift(1).values; x, y = L.rolling(sal).min().shift(1).values, H.rolling(sal).max().shift(1).values; p, o = 0, np.zeros(len(c))
    for i in range(len(c)):
        if p == 1 and c[i] < x[i] or p == -1 and c[i] > y[i]: p = 0
        if c[i] > a[i]: p = 1
        elif c[i] < b[i]: p = -1
        o[i] = p
    return o

def sopa(d, dias=5):
    """Turtle Soup: nuevo mínimo de 20 días que falla y cierra de vuelta sobre el mínimo anterior, con 4 días o más de antigüedad. Se sale a los 5 días o si cierra bajo el mínimo de ese día."""
    c, h, l = d.Close.values, d.High.values, d.Low.values; o = np.zeros(len(c)); p = n = 0; s = 0.
    for i in range(20, len(c)):
        if p:
            n += 1
            if n >= dias or p * (c[i] - s) < 0: p = 0
        if not p:
            w, m = l[i-20:i], h[i-20:i]; j, k = int(np.argmin(w)), int(np.argmax(m))
            if l[i] < w[j] and 20 - j >= 4 and c[i] > w[j]: p, n, s = 1, 0, l[i]
            elif h[i] > m[k] and 20 - k >= 4 and c[i] < m[k]: p, n, s = -1, 0, h[i]
        o[i] = p
    return o

def contra(d, esp):
    """Contra la multitud: los especuladores están en un extremo de 3 años y el precio se da vuelta (rompe 20 días al revés). Sale cuando la multitud vuelve al medio o el precio rompe 20 días en contra.
    Shapiro además espera que una noticia falle; eso no se puede medir aquí."""
    c = d.Close.values; a, b = d.High.rolling(20).max().shift(1).values, d.Low.rolling(20).min().shift(1).values; e = esp.reindex(d.index.union(esp.index)).ffill().reindex(d.index).values; ex = pd.Series(e); hi, lo = ex.rolling(20).max().values, ex.rolling(20).min().values
    p, o = 0, np.full(len(c), np.nan)
    for i in range(len(c)):
        if e[i] != e[i]: continue
        if p == -1 and (e[i] <= .5 or c[i] > a[i]) or p == 1 and (e[i] >= .5 or c[i] < b[i]): p = 0
        if not p: p = -1 if hi[i] >= .9 and e[i] > .5 and c[i] < b[i] else 1 if lo[i] <= .1 and e[i] < .5 and c[i] > a[i] else 0
        o[i] = p
    return o

def rapido(E, claves, n=20000):
    """Arriesgar fuerte: muchas personas ficticias toman al azar 40 señales reales de un mismo año, en orden. Se mira cómo terminan según cuánto arriesgan en cada una."""
    T = sorted((E[k][0].index[o[1]], o[4]) for k in claves for o in E[k][1]); f = np.array([t.value for t, _ in T]); R = np.array([x for _, x in T]); g = np.random.default_rng(7); o = {}
    ini = [t for t in pd.date_range("2008-01-01", T[-1][0] - pd.Timedelta(days=365), freq="MS")]; V = [np.flatnonzero((f >= t.value) & (f < (t + pd.Timedelta(days=365)).value)) for t in ini]; V = [v for v in V if len(v) >= 45]
    X = np.array([R[np.sort(g.choice(V[g.integers(len(V))], 40, replace=False))] for _ in range(n)])
    for q in (.01, .05, .1, .2, .3):
        c = np.cumprod(np.clip(1 + q * X, 0, None), axis=1); fin = c[:, -1]; mn = c.min(axis=1)
        o[str(q)] = {"x3": float((fin >= 3.5).mean()), "x10": float((fin >= 10).mean()), "casi": float((mn <= .2).mean()), "med": float(np.median(fin)), "gana": float((fin > 1).mean())}
    return o

def historia_cftc(M):
    """Posición de los comerciales (los que producen o usan la mercancía) desde 2003. Se usa desde el lunes siguiente: el informe es del martes y sale el viernes."""
    import requests
    o = {}
    for k, x in M.items():
        if not x[4]: continue
        try:
            f = requests.get("https://publicreporting.cftc.gov/resource/6dca-aqww.json", timeout=60, params={"$select": "report_date_as_yyyy_mm_dd,noncomm_positions_long_all,noncomm_positions_short_all,comm_positions_long_all,comm_positions_short_all,open_interest_all", "$where": f"cftc_contract_market_code='{x[4]}' and report_date_as_yyyy_mm_dd > '2001-01-01'", "$order": "report_date_as_yyyy_mm_dd", "$limit": 3000}).json()
            s = pd.Series([(float(z["comm_positions_long_all"]) - float(z["comm_positions_short_all"])) for z in f], pd.to_datetime([z["report_date_as_yyyy_mm_dd"][:10] for z in f])); s = s[~s.index.duplicated()]
            a, b = s.rolling(156).min(), s.rolling(156).max(); q = ((s - a) / (b - a)).dropna(); q.index = q.index + pd.Timedelta(days=6)
            e = pd.Series([(float(z["noncomm_positions_long_all"]) - float(z["noncomm_positions_short_all"])) / max(float(z["open_interest_all"]), 1) for z in f], pd.to_datetime([z["report_date_as_yyyy_mm_dd"][:10] for z in f])); e = e[~e.index.duplicated()]; e = e.rolling(156).rank(pct=True).dropna(); e.index = e.index + pd.Timedelta(days=6)
            if len(q) > 50: o[k] = pd.DataFrame({"com": q, "esp": e})
        except Exception as e: print("cftc historia falla", k, type(e).__name__)
        time.sleep(.4)
    return o

def posiciones(d, S, cot):
    c = d.Close; e = lambda n: c.ewm(span=n, min_periods=n).mean()
    o = pd.DataFrame({"dennis": S.tortuga, "donchian": canal(d, 20, 20), "seykota": np.sign(e(80) - e(140)), "tudor": np.sign(c - c.rolling(200).mean()), "parker": canal(d, 150, 100), "doce": S.doce, "raschke": sopa(d)}, index=d.index)
    if cot is not None:
        q = cot.com; q = q.reindex(d.index.union(q.index)).ffill().reindex(d.index); o["shapiro"] = contra(d, cot.esp.dropna()); o["williams"] = np.where(q.isna(), np.nan, np.where(q >= .8, 1., np.where(q <= .2, -1., 0.)))
    else: o["williams"] = o["shapiro"] = np.nan
    o[c.shift(252).isna()] = np.nan; return o

def rend(d, pos, rf, costo=.0003):
    """Ganancia diaria de cada método con el mismo riesgo: 10% de vaivén anual, hasta 4 veces."""
    r = d.Close.pct_change(); v = (r.ewm(span=60, min_periods=60).std() * 252 ** .5); w = pos.mul((.1 / v).clip(upper=4), axis=0).shift(2); f = rf.reindex(d.index).ffill().fillna(0) / 100 / 252
    return w.mul(r - f, axis=0) - w.diff().abs() * costo

sh = lambda x: float(x.mean() / x.std() * 252 ** .5) if x.notna().sum() > 250 and x.std() > 0 else None

def comparar(F, S, C, rf, prueba, est):
    Q = {k: posiciones(F[k], S[k], C.get(k)) for k in F}; R = {k: rend(F[k], Q[k], rf) for k in F}; idx = F["SP"].index
    mer = {k: {m: sh(R[k][m]) for m in MET} for k in F}
    cart = lambda D: pd.DataFrame(D).reindex(idx).mean(axis=1) * 2   # todos los mercados con el mismo riesgo
    ini = "2010-01-01"; base = rf.reindex(idx).ffill().fillna(0) / 100 / 252; o = {m: est((cart({k: R[k][m] for k in prueba}).fillna(0) + base)[ini:]) for m in MET}
    # todos por igual, y el mejor de cada mercado elegido cada enero solo con lo que ya se sabía
    todos = {k: rend(F[k], Q[k].mean(axis=1).to_frame("x"), rf)["x"] for k in prueba}; mejor, eleg = {}, {}
    for k in prueba:
        p = []; r = R[k]
        for y in range(2010, idx[-1].year + 1):
            if not (r.index.year == y).any(): continue
            h = r[:f"{y-1}-12-31"]; s = {m: sh(h[m]) for m in MET}; s = {m: v for m, v in s.items() if v is not None}; t = r.loc[str(y)]
            if len(h.dropna(how="all")) < 750 or not s: p.append(todos[k].loc[str(y)]); continue
            b = max(s, key=s.get); p.append(t[b].fillna(0) if s[b] > 0 else t[b] * 0)
        mejor[k] = pd.concat(p)
    # Acuerdo fuerte: solo se entra si 6 de cada 10 maestros o más van al mismo lado (fijado antes de ver el resultado)
    voto = {k: Q[k].mean(axis=1) for k in F}; ac = {k: rend(F[k], np.sign(voto[k]).where(voto[k].abs() >= .6, 0).where(voto[k].notna()).to_frame("x"), rf)["x"] for k in prueba}
    o["acuerdo"] = est((cart(ac).fillna(0) + base)[ini:]); o["todos"] = est((cart(todos).fillna(0) + base)[ini:]); o["mejor"] = est((cart(mejor).fillna(0) + base)[ini:])
    # ¿el ganador de la primera mitad siguió siendo bueno en la segunda?
    n = g = u = 0
    for k in prueba:
        r = R[k].dropna(how="all"); h = len(r) // 2; a = {m: sh(r[m][:h]) for m in MET}; b = {m: sh(r[m][h:]) for m in MET}; c = [m for m in MET if a[m] is not None and b[m] is not None]
        if len(c) >= 6: w = max(c, key=lambda m: a[m]); q = sorted(c, key=lambda m: -b[m]).index(w); n += 1; g += q == 0; u += q < len(c) / 2
    return {"port": o, "mer": mer, "sigue": [n, g, u]}, Q
