"""Examen de la IA: su plan contra toda la historia de la bolsa de Estados Unidos (datos de Kenneth French, desde 1926; incluyen las empresas que quebraron).
Las pruebas y sus reglas se fijaron antes de ver los resultados. Escribe examen.json."""
import io, json, re, urllib.request, zipfile, pathlib
import numpy as np, pandas as pd
AQUI = pathlib.Path(__file__).parent
U = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
def baja(n):
    q = urllib.request.Request(U + n, headers={"User-Agent": "Mozilla/5.0"})
    z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(q, timeout=90).read())); return z.read(z.namelist()[0]).decode("latin1").splitlines()
def tabla(l, i=0):
    """Primera tabla mensual desde la línea i: cabecera con comas y filas AAAAMM."""
    while not re.match(r"^\s*\d{6}\s*,", l[i]): i += 1
    c = [x.strip() for x in l[i-1].split(",")][1:]; f = {}
    while i < len(l) and re.match(r"^\s*\d{6}\s*,", l[i]):
        v = [x.strip() for x in l[i].split(",")]; f[pd.Period(v[0][:4] + "-" + v[0][4:], "M")] = [float(x) for x in v[1:]]; i += 1
    d = pd.DataFrame.from_dict(f, orient="index", columns=c); return d.where(d > -99) / 100
an = lambda r: float((1 + r).prod() ** (12 / len(r)) - 1)
def ca(r): v = np.r_[1, (1 + r).cumprod()]; return float((v / np.maximum.accumulate(v) - 1).min())
def aporta(r, n, rf=None, sale=0, ini=2.0):
    """Cada comienzo posible: pone 2 al inicio y 1 al mes durante n meses. Devuelve lo final dividido por lo puesto. sale: meses finales en que pasa de a poco a letras del Tesoro."""
    r = np.asarray(r); rf = np.asarray(rf) if rf is not None else r; o = []
    for a in range(len(r) - n + 1):
        v = ini
        for k in range(n):
            w = 1 - max(0, (k + 1 - (n - sale)) / sale) if sale else 1
            v = (v + 1) * (1 + w * r[a+k] + (1 - w) * rf[a+k])
        o.append(v / (ini + n))
    return np.array(o)
def res(o): return {"n": len(o), "gana": float((o > 1).mean()), "peor": float(o.min()), "p10": float(np.quantile(o, .1)), "med": float(np.median(o)), "mejor": float(o.max())}
def espera(r, rf, n, q):
    """Guarda el aporte en letras del Tesoro y solo compra cuando el mercado está q bajo su máximo."""
    r, rf = np.asarray(r), np.asarray(rf); p = np.cumprod(1 + r); dd = p / np.maximum.accumulate(p) - 1; o = []
    for a in range(1, len(r) - n + 1):
        v, c = 0., 2.
        for k in range(a, a + n):
            c += 1
            if dd[k-1] <= -q: v, c = v + c, 0.
            v, c = v * (1 + r[k]), c * (1 + rf[k])
        o.append((v + c) / (2 + n))
    return np.array(o)
def main():
    F = tabla(baja("F-F_Research_Data_Factors_CSV.zip")); rf = F["RF"]; m = F["Mkt-RF"] + rf
    l = baja("32_Portfolios_ME_BEME_OP_2x4x4_CSV.zip"); B = tabla(l); print(list(B.columns))
    # Grandes, en la mitad más barata y en la mitad más rentable: lo que buscan los maestros
    g = [c for c in B.columns[16:]]; assert len(B.columns) == 32 and all(c.upper().startswith(("BIG", "ME2")) for c in g), g
    e = B[[g[4*b + o] for b in (2, 3) for o in (2, 3)]].mean(axis=1).dropna(); print([g[4*b + o] for b in (2, 3) for o in (2, 3)])
    i = e.index.intersection(m.index); e, m2, rf2 = e[i], m[i], rf[i]; p = .8 * m2 + .2 * e
    S = {"desde": str(m.index[0]), "desde2": str(i[0]), "hasta": str(i[-1])}
    S["base"] = {k: {"an": an(x), "ca": ca(x)} for k, x in (("merc", m), ("merc2", m2), ("eleg2", e), ("plan2", p), ("letras2", rf2))}
    dec = {}
    for a in range(1965, 2025, 10):
        q = slice(pd.Period(f"{a}-01", "M"), pd.Period(f"{a+9}-12", "M")); dec[a] = [an(m2[q]), an(e[q]), an(p[q])]
    S["dec"] = dec
    S["plazo"] = {n: {"merc": res(aporta(m, n * 12)), "merc2": res(aporta(m2, n * 12)), "plan2": res(aporta(p, n * 12)), "sale": res(aporta(m, n * 12, rf, 24)), "plansale2": res(aporta(p, n * 12, rf2, 24)),
      "caida10": res(espera(m, rf, n * 12, .1)), "caida20": res(espera(m, rf, n * 12, .2)), "letras": res(aporta(rf, n * 12))} for n in (3, 5, 10)}
    # Conductas: vender por miedo, seguir la tendencia y pedir prestado
    P = np.cumprod(1 + m.values); dd = P / np.maximum.accumulate(P) - 1; d = []; fuera = 0
    for k in range(len(m)):
        if fuera: d.append(rf.iloc[k]); fuera -= 1
        else:
            d.append(m.iloc[k])
            if dd[k] <= -.2 and (k == 0 or dd[k-1] > -.2): fuera = 12
    s = pd.Series(P, m.index); t = (s > s.rolling(10).mean()).shift(1, fill_value=True); t.iloc[:10] = True
    S["cond"] = {k: {"an": an(x), "ca": ca(x)} for k, x in (("quieto", m), ("miedo", pd.Series(d, m.index)), ("tend", m.where(t, rf)), ("deuda2", (2 * m - rf).clip(lower=-1)), ("deuda3", (3 * m - 2 * rf).clip(lower=-1)))}
    S["cond2"] = {"quieto": {"an": an(m["1975":]), "ca": ca(m["1975":])}, "tend": {"an": an(m.where(t, rf)["1975":]), "ca": ca(m.where(t, rf)["1975":])}}
    cr = []
    for n, a, b in (("1929", "1929-01", "1946-12"), ("1973", "1972-06", "1977-12"), ("2000", "2000-01", "2007-12"), ("2008", "2007-06", "2013-12"), ("2020", "2019-12", "2021-06"), ("2022", "2021-10", "2024-12")):
        x = {"n": n}
        for k, r in (("merc", m), ("eleg", e), ("plan", p)):
            r = r[a:b]
            if not len(r) or r.index[0] > pd.Period(a, "M"): continue
            v = (1 + r).cumprod(); mn = v.idxmin() if n not in ("1929",) else v.idxmin(); pk = v[:mn].idxmax(); re_ = v[mn:][v[mn:] >= v[pk]]
            x[k] = {"ca": float(v[mn] / v[pk] - 1), "pico": str(pk), "fondo": str(mn), "meses": int((re_.index[0] - pk).n) if len(re_) else None}
        cr.append(x)
    S["crisis"] = cr
    (AQUI / "examen.json").write_text(json.dumps(S)); print(json.dumps(S, indent=1))
if __name__ == "__main__": main()
