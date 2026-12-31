"""Futuros: tendencia de 19 mercados con tres reglas públicas, posición de los grandes especuladores (CFTC) y prueba histórica.
Las reglas se miden sobre fondos que siguen a cada futuro, porque su precio ya incluye el costo de cambiar de contrato.
La serie continua de un futuro no lo incluye y mostraría ganancias que nadie obtuvo. Crea futuros.json."""
import json, os, sys, time, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
from analizador import limpio, linea, noticias
AQUI = Path(__file__).parent
# clave: nombre, grupo, futuro, fondo que lo sigue, código CFTC, contrato chico, dólares por punto de precio
M = {"SP": ("S&P 500", "Bolsa", "ES=F", "SPY", "13874A", "NES", .5), "NQ": ("Nasdaq 100", "Bolsa", "NQ=F", "QQQ", "209742", "NNQ", .2),
 "RU": ("Russell 2000", "Bolsa", "RTY=F", "IWM", "239742", "N2K", .5), "DJ": ("Dow Jones", "Bolsa", "YM=F", "DIA", "124603", "NDOW", .05),
 "OR": ("Oro", "Metales", "GC=F", "GLD", "088691", "1OZ", 1), "PL": ("Plata", "Metales", "SI=F", "SLV", "084691", "SIL", 1000), "CO": ("Cobre", "Metales", "HG=F", "CPER", "085692", "MHG", 2500),
 "PE": ("Petróleo", "Energía", "CL=F", "USO", "067651", "MCL", 100), "GN": ("Gas natural", "Energía", "NG=F", "UNG", "023651", "MNG", 1000),
 "MA": ("Maíz", "Granos", "ZC=F", "CORN", "002602", "MZC", 5), "SO": ("Soya", "Granos", "ZS=F", "SOYB", "005602", "MZS", 5), "TR": ("Trigo", "Granos", "ZW=F", "WEAT", "001602", "MZW", 5),
 "EU": ("Euro", "Monedas", "6E=F", "FXE", "099741", "M6E", 12500), "YE": ("Yen", "Monedas", "6J=F", "FXY", "097741", "MJY", 1250000),
 "LI": ("Libra", "Monedas", "6B=F", "FXB", "096742", "M6B", 6250), "AU": ("Dólar australiano", "Monedas", "6A=F", "FXA", "232741", "M6A", 10000),
 "B1": ("Bono de EE. UU. a 10 años", "Bonos", "ZN=F", "IEF", "043602", "ZN", 1000), "B3": ("Bono de EE. UU. a 30 años", "Bonos", "ZB=F", "TLT", "020601", "ZB", 1000),
 "BT": ("Bitcoin", "Cripto", "BTC-USD", "BTC-USD", "133741", "nano", .01), "ET": ("Ether", "Cripto", "ETH-USD", "ETH-USD", "146021", "MET", .1),
 "SL": ("Solana", "Cripto", "SOL-USD", "SOL-USD", "177741", "MSL", 25), "XR": ("XRP", "Cripto", "XRP-USD", "XRP-USD", "176740", "MXP", 2500),
 "PT": ("Platino", "Metales", "PL=F", "PPLT", "076651", "PL", 50), "PD": ("Paladio", "Metales", "PA=F", "PALL", "075651", "PA", 100),
 "BR": ("Petróleo Brent", "Energía", "BZ=F", "BNO", None, "BZ", 1000), "GA": ("Gasolina", "Energía", "RB=F", "UGA", "111659", "RB", 42000), "DI": ("Diésel", "Energía", "HO=F", "HO=F", "022651", "HO", 42000),
 "AZ": ("Azúcar", "Alimentos", "SB=F", "CANE", "080732", "SB", 1120), "CA": ("Café", "Alimentos", "KC=F", "KC=F", "083731", "KC", 375), "CC": ("Cacao", "Alimentos", "CC=F", "CC=F", "073732", "CC", 10),
 "AL": ("Algodón", "Alimentos", "CT=F", "CT=F", "033661", "CT", 500), "GV": ("Ganado vacuno", "Alimentos", "LE=F", "LE=F", "057642", "LE", 400), "CE": ("Cerdo", "Alimentos", "HE=F", "HE=F", "054642", "HE", 400),
 "FS": ("Franco suizo", "Monedas", "6S=F", "FXF", "092741", "MSF", 12500), "DC": ("Dólar canadiense", "Monedas", "6C=F", "FXC", "090741", "MCD", 10000), "PM": ("Peso mexicano", "Monedas", "6M=F", "6M=F", "095741", "6M", 500000),
 "NK": ("Nikkei de Japón", "Bolsa", "NKD=F", "NKD=F", "240741", "NKD", 5), "B2": ("Bono de EE. UU. a 2 años", "Bonos", "ZT=F", "SHY", "042601", "ZT", 2000), "B5": ("Bono de EE. UU. a 5 años", "Bonos", "ZF=F", "IEI", "044601", "ZF", 1000)}
BUSCA = {"NQ": "Nasdaq", "RU": "Russell 2000", "NK": "Nikkei", "OR": "oro", "PL": "plata", "B1": "bonos del Tesoro", "B2": "bonos del Tesoro", "B3": "bonos del Tesoro", "B5": "bonos del Tesoro", "PE": "petróleo WTI", "BR": "petróleo Brent", "ET": "Ethereum", "LI": "libra esterlina", "GV": "ganado", "CE": "carne de cerdo"}
CRIPTO = [k for k, x in M.items() if x[1] == "Cripto"]
SUELTOS = [k for k, x in M.items() if x[3].endswith("=F")]   # sin fondo que los siga: el cambio de contrato puede ensuciar la señal; no entran en la prueba

def liquidado(d, dias=30, veces=(2, 5, 10, 20, 50)):
    """De cada compra hecha al cierre de un día, qué parte habría sido liquidada en los días siguientes. Sin contar comisiones ni el margen mínimo, que la adelantan."""
    c = d.Close.values; L = d.Low.values; m = np.array([L[i+1:i+1+dias].min() / c[i] - 1 for i in range(len(c) - dias)]); return {str(v): float((m <= -1 / v).mean()) for v in veces}

def tortuga(h, l, c, ent=55, sal=20):
    """Sistema 2 de las Tortugas: entra al romper 55 días, sale al romper 20 en contra o a 2N de la entrada. Una sola unidad, al cierre."""
    pc = np.r_[c[0], c[:-1]]; tr = np.maximum(h - l, np.maximum(abs(h - pc), abs(l - pc))); N = pd.Series(tr).ewm(alpha=1/20, min_periods=20).mean().values
    H, L = pd.Series(h), pd.Series(l); a, b = H.rolling(ent).max().shift(1).values, L.rolling(ent).min().shift(1).values; x, y = L.rolling(sal).min().shift(1).values, H.rolling(sal).max().shift(1).values
    p, e, n, o = 0, 0., 0., np.zeros(len(c))
    for i in range(len(c)):
        if p == 1 and (c[i] < x[i] or c[i] < e - 2*n): p = 0
        elif p == -1 and (c[i] > y[i] or c[i] > e + 2*n): p = 0
        if p == 0:
            if c[i] > a[i]: p, e, n = 1, c[i], N[i]
            elif c[i] < b[i]: p, e, n = -1, c[i], N[i]
        o[i] = p
    return o, N

def reglas(d):
    c = d.Close; o, N = tortuga(d.High.values, d.Low.values, c.values)
    s = pd.DataFrame({"doce": np.sign(c / c.shift(252) - 1), "tortuga": o, "medias": np.sign(c.rolling(50).mean() - c.rolling(200).mean())}, index=d.index)
    s[c.shift(252).isna()] = np.nan; return s, pd.Series(N, d.index)

def est(r):
    c = (1 + r).cumprod(); a = r.groupby(r.index.year).apply(lambda x: (1 + x).prod() - 1); a = a[r.groupby(r.index.year).size() > 200]
    return {"an": c.iloc[-1] ** (252 / len(r)) - 1, "ca": (c / c.cummax() - 1).min(), "vol": r.std() * 252 ** .5, "peor": a.min(), "peory": int(a.idxmin()), "neg": int((a < 0).sum()), "n": len(a), "y": {int(k): round(float(v), 4) for k, v in a.items()}}

def prueba(P, S, rf, costo=.0005):
    """Cada mercado con el mismo riesgo (40% de vaivén anual, como en Moskowitz y otros), ajuste semanal, posición desde el día siguiente."""
    idx = P["SP"].index; R = pd.DataFrame({k: P[k].Close.pct_change() for k in P}).reindex(idx); rf = rf.reindex(idx).ffill().fillna(0) / 100 / 252
    vol = R.ewm(span=60, min_periods=60).std() * 252 ** .5; sem = pd.Series(idx, idx).groupby([idx.isocalendar().year.values, idx.isocalendar().week.values]).transform("last") == pd.Series(idx, idx)
    def corre(sig, largo=False):
        sig = sig.reindex(idx); v = sig.notna() & vol.notna(); n = v.sum(axis=1).clip(lower=1)
        w = ((sig > .99).astype(float) if largo else sig.fillna(0) * (.4 / vol)).where(v, 0).div(n, axis=0); w = w[sem].reindex(idx).ffill().shift(1).fillna(0)
        t = w.diff().abs().sum(axis=1); ex = R.fillna(0).sub(rf, axis=0); return (w * ex).sum(axis=1) + rf - t * costo, v.sum(axis=1), w
    T = {k: pd.DataFrame({m: S[m][k] for m in P}) for k in ("doce", "tortuga", "medias")}; j = sum(T.values()) / 3; res = {}; ini = None
    for k, s in {**T, "junta": j}.items():
        r, n, w = corre(s); ini = ini or n[n >= 10].index[0]; res[k] = r[ini:]
        if k == "junta": pal = w[ini:].abs().sum(axis=1).mean()
    res["sindeuda"] = corre(j, True)[0][ini:]; sp = R.SP.fillna(0)[ini:]; res["sp"] = sp; o = {k: est(r) for k, r in res.items()}; q = res["junta"]; m = q.index[len(q)//2]
    return {"desde": str(ini.date()), "r": o, "cor": float(q.resample("ME").sum().corr(sp.resample("ME").sum())), "pal": float(pal), "mit": [est(q[:m])["an"], est(q[m:])["an"]], "mk": len(P)}

def senal(d, S):
    """Señal con precio: entra al romper 55 días si el año y los dos promedios van al mismo lado; sale al romper 20 días en contra o a 2N de la entrada.
    Se decide al cierre y se ejecuta al cierre del día siguiente. Devuelve la posición decidida cada día, las operaciones y el estado de hoy."""
    c, H, L = d.Close, d.High, d.Low; _, N = tortuga(H.values, L.values, c.values); a, b = H.rolling(55).max().values, L.rolling(55).min().values; x, y = L.rolling(20).min().values, H.rolling(20).max().values
    v, f = c.values, (S.doce + S.medias).values; p, i0, e, n = 0, 0, 0., 0.; o, w, ops = np.zeros(len(v)), np.zeros(len(v)), []
    for i in range(1, len(v)):
        if p and (p * (v[i] - (x if p == 1 else y)[i-1]) < 0 or p * (v[i] - e) < -2 * n):
            j = min(i + 1, len(v) - 1); ops.append((i0, j, p, p * (v[j] / v[min(i0 + 1, len(v) - 1)] - 1), p * (v[j] - v[min(i0 + 1, len(v) - 1)]) / (2 * n))); p = 0
        elif not p and N[i] == N[i]:
            if v[i] > a[i-1] and f[i] == 2: p = 1
            elif v[i] < b[i-1] and f[i] == -2: p = -1
            if p: i0, e, n = i, v[i], N[i]
        o[i] = p; w[i] = .01 * e / n if p else 0
    z = {"p": int(p), "f": int(f[-1]) if f[-1] == f[-1] else 0, "sube": a[-1] / v[-1], "baja": b[-1] / v[-1]}
    if p: z.update(d=str(d.index[i0].date()), e=e / v[-1], sal=(max(x[-1], e - 2*n) if p == 1 else min(y[-1], e + 2*n)) / v[-1], g=p * (v[-1] / e - 1), hoy=i0 == len(v) - 1)
    elif ops and ops[-1][1] == len(v) - 1 and o[-2]: z["cerro"] = True
    return pd.DataFrame({"p": o, "w": w}, d.index), ops, z

def aprende(ops, n=8):
    """Aprender de los errores: con 8 o más señales cerradas en un mercado, solo se sigue si las anteriores ganaron en promedio. Usa solo lo que ya se sabía ese día."""
    return [len(q := [z[4] for z in ops if z[1] < o[0]]) < n or np.mean(q) > 0 for o in ops]

def filtra(E):
    o = {}
    for k, (d, ops, z) in E.items():
        d = d.copy(); m = np.ones(len(d), bool); si = aprende(ops)
        for a, b in zip(ops, si):
            if not b: m[a[0]:a[1]] = False
        d["p"] = d.p.where(m, 0); o[k] = (d, [a for a, b in zip(ops, si) if b], z)
    return o

def registro(O, E, F, ruta, hoy):
    """Memoria: cada señal queda anotada el día que se dio, con su precio y su salida. Después solo se le agrega el resultado; nunca se borra ni se corrige."""
    g = json.loads(ruta.read_text()) if ruta.exists() else {"ini": hoy, "s": []}; ya = {(x["k"], x["d"]) for x in g["s"]}
    for x in O:
        z = x["se"]
        if z["p"] and z["d"] >= g["ini"] and (x["k"], z["d"]) not in ya:
            g["s"].append({"k": x["k"], "n": x["n"], "d": z["d"], "an": hoy, "p": z["p"], "e": x["p"], "sal": z["sal"], "ap": x["ap"], "est": "abierta"})
    for y in g["s"]:
        if y["est"] != "abierta" or y["k"] not in F: continue
        c = F[y["k"]].Close; ix = c.index; i = ix.searchsorted(pd.Timestamp(y["d"])); en = min(i + 1, len(c) - 1); op = [q for q in E[y["k"]][1] if str(ix[q[0]].date()) == y["d"] and q[1] < len(c) - 1 or (str(ix[q[0]].date()) == y["d"] and E[y["k"]][0].p.iloc[-2] == 0)]
        if op: y.update(est="cerrada", g=float(op[0][3]), R=float(op[0][4]), h=str(ix[op[0][1]].date()))
        else: y["g"] = float(y["p"] * (c.iloc[-1] / c.iloc[en] - 1))
    ruta.write_text(json.dumps(limpio(g), ensure_ascii=False)); return g

def precio(v): return f"{v:,.{6 if v < .1 else 4 if v < 10 else 2}f}".replace(",", "_").replace(".", ",").replace("_", ".")

def avisos(O, ruta, hoy):
    """Avisos de compra, venta, baja y «cerca». Cada uno se da una sola vez. Devuelve los de hoy; compra y venta además se mandan por correo."""
    g = json.loads(ruta.read_text()) if ruta.exists() else []; nu = []; ya = {(a["t"], a["k"], a["s"]) for a in g}
    def da(t, x, s, **o):
        if (t, x["k"], s) not in ya: nu.append({"t": t, "k": x["k"], "n": x["n"], "s": s, "f": hoy, "p": x["p"], **o})
    for x in O:
        z = x["se"]
        for a in g:
            if a["t"] == "compra" and a["k"] == x["k"] and not a.get("fin") and z["p"] != 1: a["fin"] = hoy; da("venta", x, a["s"], e=a["p"])
        if x["ap"] is False or x["su"]: continue
        if z["p"] and (pd.Timestamp(hoy) - pd.Timestamp(z["d"])).days <= 4: da("compra" if z["p"] == 1 else "baja", x, z["d"], sal=z["sal"], tope=min(100., .01 * 100 / (x["dia"] / x["val"])), hi=x["hi"])
        elif not z["p"] and z["f"] == 2 and 0 <= z["sube"] / x["p"] - 1 <= x["dia"] / x["val"]:
            if not any(a["t"] == "cerca" and a["k"] == x["k"] and (pd.Timestamp(hoy) - pd.Timestamp(a["f"])).days < 14 for a in g): da("cerca", x, hoy, en=z["sube"])
    ruta.write_text(json.dumps(limpio(g + nu)[-300:], ensure_ascii=False)); return nu

def carta(nu, dueño):
    """Texto del correo. Solo se manda si hay compra o venta."""
    c, v, ce = ([a for a in nu if a["t"] == t] for t in ("compra", "venta", "cerca"))
    if not c and not v: return None
    li = []
    for a in c: li.append(f"### Zona de compra: {a['n']}\n- Precio de hoy: **{precio(a['p'])}**\n- Vende si cierra bajo: **{precio(a['sal'])}**\n- Por cada 100 dólares que tengas, pon como máximo **{precio(a['tope'])}**\n" + (f"- Historial: de cada 100 señales aquí, acertó {a['hi'][1]*100:.0f}\n" if a.get("hi") else ""))
    for a in v: li.append(f"### Hora de vender: {a['n']}\n- Precio de hoy: **{precio(a['p'])}**\n- El aviso de compra fue en {precio(a['e'])}\n")
    if ce: li.append("Cerca de la zona de compra: " + ", ".join(a["n"] for a in ce) + ".\n")
    t = " y ".join(([("Zona de compra: " + ", ".join(a["n"] for a in c))] if c else []) + ([("Hora de vender: " + ", ".join(a["n"] for a in v))] if v else []))
    return {"t": t, "b": f"@{dueño}\n\n" + "\n".join(li) + "\n[Abrir la app](https://sebastianyustiz9-lgtm.github.io/analizador-bolsa/#futuros)\n\nEs una regla igual para todos, no una garantía: la mayoría de las señales pierde poco y unas pocas ganan más. No multipliques tu dinero."}

def prueba_senal(P, E, rf, ini, costo=.0003, riesgo=1.):
    idx = P["SP"].index; R = pd.DataFrame({k: P[k].Close.pct_change() for k in P}).reindex(idx).fillna(0); rf = rf.reindex(idx).ffill().fillna(0) / 100 / 252
    W = riesgo * pd.DataFrame({k: E[k][0].p * E[k][0].w for k in P}).reindex(idx).ffill().fillna(0).shift(2).fillna(0); q = ((W * R.sub(rf, axis=0)).sum(axis=1) + rf - W.diff().abs().sum(axis=1) * costo)[ini:]
    t = [z for k in P for z in E[k][1] if str(P[k].index[z[0]].date()) >= ini]; g = [z[4] for z in t]; ra = m = 0
    for z in sorted(t, key=lambda z: z[1]): ra = 0 if z[4] > 0 else ra + 1; m = max(m, ra)
    return {**est(q), "ops": len(g), "gan": float(np.mean([x > 0 for x in g])), "mg": float(np.mean([x for x in g if x > 0])), "mp": float(np.mean([x for x in g if x <= 0])), "racha": m, "mit": [est(q[:len(q)//2])["an"], est(q[len(q)//2:])["an"]]}

def cftc():
    import requests
    o = {}; desde = (dt.date.today() - dt.timedelta(days=1130)).isoformat()
    for k, x in M.items():
        if not x[4]: continue
        try:
            q = requests.get("https://publicreporting.cftc.gov/resource/6dca-aqww.json", timeout=40, params={"$where": f"cftc_contract_market_code='{x[4]}' and report_date_as_yyyy_mm_dd > '{desde}'", "$order": "report_date_as_yyyy_mm_dd", "$limit": 400})
            f = q.json(); n = [(float(z["noncomm_positions_long_all"]) - float(z["noncomm_positions_short_all"])) / float(z["open_interest_all"]) for z in f]
            print("cftc", k, x[0], "|", f[-1]["market_and_exchange_names"], f[-1]["report_date_as_yyyy_mm_dd"][:10], len(f), round(n[-1], 3))
            if len(n) > 100: o[k] = {"net": n[-1], "pct": float((np.array(n) <= n[-1]).mean()), "f": f[-1]["report_date_as_yyyy_mm_dd"][:10]}
        except Exception as e: print("cftc falla", k, type(e).__name__, str(e)[:80])
        time.sleep(.4)
    return o

def main():
    import yfinance as yf
    from zoneinfo import ZoneInfo
    hoy = dt.datetime.now(ZoneInfo("America/New_York")); D, LQ = {}, {}
    for k, x in M.items():
        for t, aj in dict([(x[2], False), (x[3], True)]).items():
            for _ in range(3):
                d = yf.download(t, start="2004-01-01", auto_adjust=aj, progress=False, multi_level_index=False)
                if len(d): break
                time.sleep(5)
            d = d[["High", "Low", "Close"]].dropna(); d = d[d.Close > 0]
            if len(d) and d.index[-1].date() == hoy.date() and hoy.hour * 60 + hoy.minute < 975: d = d.iloc[:-1]
            if t.endswith("-USD"):   # las criptos no cierran: se usa el día UTC completo, y solo lunes a viernes para que 252 días sean un año
                d = d[d.index.date < dt.datetime.now(dt.timezone.utc).date()]
                if k in ("BT", "ET"): LQ[k] = liquidado(d[d.index >= "2018-01-01"])
                d = d[d.index.dayofweek < 5]
            if x[3] == t and t.endswith("=F"):   # Yahoo trae máximos y mínimos errados en varios de estos: se usan solo los cierres
                q = d.Close.shift(1).fillna(d.Close); d["High"], d["Low"] = np.maximum(d.Close, q), np.minimum(d.Close, q)
            D[t] = d
    if (AQUI / "futuros.json").exists():
        ya = max((x["f"] for x in json.loads((AQUI / "futuros.json").read_text())["m"] if x["k"] == "SP"), default=""); sp = str(D[M["SP"][3]].index[-1].date())
        if sp < ya: print("datos más viejos que los publicados:", sp, "<", ya); return
    S, F, O = {}, {}, []; C = cftc()
    for k, x in M.items():
        d, f = D[x[3]], D[x[2]]
        if len(d) < 300 or len(f) < 30: print("sin datos", k, len(d), len(f)); continue
        F[k] = d; S[k], N = reglas(d); s = S[k].iloc[-1]; c = d.Close; pf = float(f.Close.iloc[-1]); val = pf * x[6]; v = int(s.sum()); nota = None
        O.append({"k": k, "n": x[0], "g": x[1], "p": pf, "fd": x[3], "ct": x[5], "val": val, "dia": float(N.iloc[-1] / c.iloc[-1]) * val, "peor": float(c.pct_change().iloc[-504:].min()) * val, "sube": float(c.pct_change().iloc[-504:].max()) * val,
          "a": float(c.iloc[-1] / c.iloc[-253] - 1), "pf": float(c.iloc[-1]), "s": [int(s.doce), int(s.tortuga), int(s.medias)], "z": "v" if v == 3 else "r" if v == -3 else "a", "cf": C.get(k), "f": str(d.index[-1].date()), "m1": float(c.iloc[-1] / c.iloc[-22] - 1), "m3": float(c.iloc[-1] / c.iloc[-64] - 1), "gr": linea(c * (pf / float(c.iloc[-1]))), "h": [round(float(z), 4) for z in c.iloc[-252::5]]})
        print(k, x[0], "precio", round(pf, 4), "contrato", round(val), "día", round(O[-1]["dia"], 1), "12m", round(O[-1]["a"], 3), O[-1]["s"], O[-1]["f"])
    for x in O: x["nt"] = noticias(x["n"], f'"{BUSCA.get(x["k"], x["n"])}" precio when:7d'); time.sleep(.6)
    rf = yf.download("^IRX", start="2004-01-01", auto_adjust=False, progress=False, multi_level_index=False)["Close"]
    P = {k: v for k, v in F.items() if k not in CRIPTO + SUELTOS}; pr = prueba(P, S, rf); print(json.dumps(limpio({k: v for k, v in pr.items() if k != "r"}))); [print(k, {a: b for a, b in v.items()}) for k, v in pr["r"].items()]
    E = {k: senal(F[k], S[k]) for k in F}; pr["senal"] = prueba_senal(P, E, rf, pr["desde"]); pr["chica"] = prueba_senal(P, E, rf, pr["desde"], riesgo=.25)
    for q, w in (("señal 1%", pr["senal"]), ("señal 0,25%", pr["chica"]), ("señal 1% costo alto", prueba_senal(P, E, rf, pr["desde"], .001)), ("señal 0,25% costo alto", prueba_senal(P, E, rf, pr["desde"], .001, .25)), ("señal 1% sin costo", prueba_senal(P, E, rf, pr["desde"], 0))): print(q, {k: round(v, 3) for k, v in w.items() if k not in ("y", "mit")}, w["mit"])
    A = filtra(E); pr["aprende"] = prueba_senal(P, A, rf, pr["desde"], riesgo=.25); print("con aprendizaje 0,25%", {k: round(v, 3) for k, v in pr["aprende"].items() if k not in ("y", "mit")}, pr["aprende"]["mit"])
    a1 = prueba_senal(P, A, rf, pr["desde"]); print("con aprendizaje 1%", {k: round(v, 3) for k, v in a1.items() if k not in ("y", "mit")})
    for x in O:
        z = E[x["k"]][2]; x["se"] = {**z, **{c: z[c] * x["p"] for c in ("sube", "baja", "e", "sal") if c in z}}; g = [w[4] for w in E[x["k"]][1]]; x["su"] = x["k"] in SUELTOS; x["ap"] = bool(len(g) < 8 or np.mean(g) > 0)
        x["hi"] = None if x["su"] or len(g) < 10 else [len(g), float(np.mean([w > 0 for w in g])), float(np.mean(g)), int(F[x["k"]].index[252].year)]; print("hoy", x["n"], x["se"]["p"], x["se"]["f"], "historial", x["hi"])
    reg = registro(O, E, F, AQUI / "registro_futuros.json", max(x["f"] for x in O if x["k"] not in CRIPTO)); print("registro", len(reg["s"]), reg["s"][:3])
    import maestros_fut as MF
    met, Q = MF.comparar(F, S, MF.historia_cftc(M), rf, list(P), est); pr["met"] = met
    for k, v in met["port"].items(): print("maestro", k, {a: round(b, 3) for a, b in v.items() if a != "y"})
    print("sigue", met["sigue"])
    for x in O:
        q = Q[x["k"]].iloc[-1]; x["mt"] = {m: None if q[m] != q[m] else int(q[m]) for m in MF.MET}; b = {m: v for m, v in met["mer"][x["k"]].items() if v is not None}; x["mj"] = sorted(([m, round(v, 2)] for m, v in b.items()), key=lambda z: -z[1]) if not x["su"] else None
        print("mercado", x["n"], (x["mj"] or [])[:3], (x["mj"] or [])[-1:], x["mt"])
    av = avisos(O, AQUI / "avisos.json", next(x["f"] for x in O if x["k"] == "SP")); print("avisos", [(a["t"], a["n"]) for a in av]); m = carta(av, os.environ.get("DUENO", ""))
    if m: (AQUI / "correo.json").write_text(json.dumps(m, ensure_ascii=False))
    pr["rap"] = MF.rapido(E, [k for k in F if k not in SUELTOS]); [print("rapido", k, v) for k, v in pr["rap"].items()]
    met.pop("mer"); pr["liq"] = LQ; print("liquidado", LQ)
    if len(O) < 25: sys.exit("Pocos mercados")
    (AQUI / "futuros.json").write_text(json.dumps(limpio({"f": next((x["f"] for x in O if x["k"] == "SP"), max(x["f"] for x in O)), "m": O, "pr": pr, "reg": reg, "av": json.loads((AQUI / "avisos.json").read_text())[-40:]}), ensure_ascii=False))
if __name__ == "__main__": main()
