"""Prueba con historia las reglas que dependen solo del precio (no necesita balances). Corre una vez al mes y crea reglas.json.
Cada fin de mes mira qué empresas cumplían cada regla ese día y cómo les fue en los 12 meses siguientes frente al promedio de todas."""
import io, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from analizador import LISTA_EEUU, REPETIDAS, limpio
AQUI = Path(__file__).parent

def medir(P, spy, alta):
    """P: precios ajustados por día. alta: fecha en que cada empresa entró al índice (antes no cuenta)."""
    fechas = P.index; fines = [g.index[-1] for _, g in pd.Series(1, fechas).groupby([fechas.year, fechas.month])][:-1]
    m200, max252 = P.rolling(200).mean(), P.rolling(252).max(); vol = P.pct_change(fill_method=None).rolling(252).std()
    sm = spy.reindex(fechas).ffill(); filas = []
    for t in fines:
        i = fechas.get_loc(t)
        if i < 260 or i + 252 >= len(fechas): continue
        ok = P.columns[(alta <= t).values & P.iloc[i].notna().values & P.iloc[i-252].notna().values & P.iloc[i+252].notna().values]
        if len(ok) < 100: continue
        p, a = P.iloc[i][ok], P.iloc[i-252][ok]; f = P.iloc[i+252][ok] / p - 1; r12 = p / a - 1; r121 = P.iloc[i-21][ok] / a - 1
        s = p / m200.iloc[i][ok] - 1; dd = p / max252.iloc[i][ok] - 1; v = vol.iloc[i][ok]; u = f.mean()
        R = {"alza": s > 0, "baja": s <= 0, "sana": (s > 0) & (s <= .15) & (r12 < .6), "disparada": (s > .15) | (r12 >= .6), "impulso": r121.rank(pct=True) >= .8,
             "calma": v.rank(pct=True) <= .2, "agitada": v.rank(pct=True) >= .8, "maximo": dd >= -.05, "hundida": dd <= -.4}
        for k, c in R.items():
            if c.sum() >= 5: filas.append((t, k, f[c].mean() - u, (f[c] < -.2).mean(), (f < -.2).mean(), f[c].mean(), u, int(c.sum())))
    return pd.DataFrame(filas, columns=["t", "k", "ex", "mal", "malu", "r", "u", "n"])

def termometro(spy, caja=0.0):
    """Estar en el S&P 500 solo si cerró el mes sobre su promedio de 10 meses; si no, en efectivo sin interés."""
    m = spy.resample("ME").last(); d = (m > m.rolling(10).mean()).shift(1); r = m.pct_change()
    r, d = r[m.index >= m.index[10]], d[m.index >= m.index[10]].fillna(False).astype(bool)
    cam = d.astype(int).diff().abs().fillna(0); e = (r.where(d, caja) - cam * .001)
    def res(x): c = (1 + x).cumprod(); return {"an": c.iloc[-1] ** (12 / len(x)) - 1, "ca": (c / c.cummax() - 1).min()}
    return {"desde": m.index[10].year, "si": res(e), "no": res(r), "dentro": d.mean(), "cambios": int(cam.sum())}

def resumen(F):
    o = {}
    for k, g in F.groupby("k"):
        a = g.groupby(g.t.dt.year).ex.mean()      # por año: los meses vecinos se pisan y no son pruebas separadas
        o[k] = {"ex": g.ex.mean(), "gana": int((a > 0).sum()), "años": len(a), "mal": g.mal.mean(), "malu": g.malu.mean(), "n": g.n.mean()}
    return o

def main():
    import requests, yfinance as yf
    t = pd.read_csv(io.StringIO(requests.get(LISTA_EEUU, timeout=30).text)); t = t[~t.Symbol.isin(REPETIDAS)]; t["s"] = t.Symbol.str.replace(".", "-")
    L, tr = list(t.s), []
    for i in range(0, len(L), 60):
        tr.append(yf.download(L[i:i+60], start="1999-01-01", auto_adjust=True, progress=False, threads=True)["Close"]); time.sleep(2)
    P = pd.concat(tr, axis=1).sort_index(); P = P.loc[:, P.notna().sum() > 300]
    spy = yf.download("SPY", start="1993-01-01", auto_adjust=True, progress=False)["Close"]["SPY"].dropna(); P = P.reindex(spy.index[spy.index >= P.index[0]]).ffill(limit=3)
    alta = pd.to_datetime(t.set_index("s")["Date added"], errors="coerce").fillna(pd.Timestamp("1990-01-01")).reindex(P.columns)
    F = medir(P, spy, alta); o = resumen(F); ter = termometro(spy)
    for k, v in o.items(): print(k, {a: round(b, 4) for a, b in v.items()})
    mitad = F.t.quantile(.5); print("primera mitad", {k: round(v["ex"], 4) for k, v in resumen(F[F.t <= mitad]).items()}); print("segunda mitad", {k: round(v["ex"], 4) for k, v in resumen(F[F.t > mitad]).items()})
    print("termometro", ter)
    if len(o) < 8: sys.exit("Pocos datos")
    (AQUI / "reglas.json").write_text(json.dumps(limpio({"desde": F.t.min().year, "hasta": F.t.max().year, "r": o, "ter": ter}), ensure_ascii=False))
if __name__ == "__main__": main()
