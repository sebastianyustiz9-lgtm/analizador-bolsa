"""El mismo examen para todo: cada empresa, fondo y mercado de futuros, en los mismos años (desde junio de 2007, con la crisis de 2008).
Lo que no existía entonces no recibe nota. Escribe seguro.json."""
import json, pathlib, time
import numpy as np, pandas as pd
from analizador import limpio
from examen import aporta, an, ca
AQUI = pathlib.Path(__file__).parent
EXTRA = {"BIL": "Letras del Tesoro de EE. UU.", "AGG": "Bonos de EE. UU., muchos juntos"}
def nivel(g, x, vieja=0):
    """1 bajo, 2 medio, 3 alto, 4 muy alto. Una sola empresa nunca baja de alto: puede quebrar, y las que quebraron no están en la lista."""
    if x["ca"] > -.1 and x["peor"] >= .95: n = 1
    elif x["ca"] > -.25 and x["peor"] >= .85 or x["ca"] > -.6 and x["gana"] >= .85: n = 2
    else: n = 3 if x["ca"] > -.75 and x["gana"] >= .6 else 4
    if vieja < -.65: n = max(n, 3)                   # antes de 2007 cayó mucho más (el Nasdaq en 2000)
    return max(n, 3) if g == "e" else n
def main():
    import yfinance as yf
    h = (AQUI / "index.html").read_text(); D, _ = json.JSONDecoder().raw_decode(h[h.index("const D=") + 8:])
    T = [("f", k, n, k) for k, n in EXTRA.items()] + [("f", x["s"], x["n"], x["s"]) for x in D["fo"] if x["s"] not in EXTRA]
    T += [("u", x["k"], x["n"], x["fd"]) for x in D["fu"]["m"] if not x["fd"].endswith("=F")] + [("e", e["s"], e["n"], e["s"]) for e in D["emp"]]
    VI = {x["s"]: x["ca"] or 0 for x in D["fo"]}; L = sorted({t[3] for t in T}); P = []
    for i in range(0, len(L), 60):
        d = yf.download(L[i:i+60], start="2007-04-01", interval="1d", auto_adjust=True, progress=False, threads=True)["Close"]
        P.append(d.to_frame(L[i]) if isinstance(d, pd.Series) else d); time.sleep(1)
    P = pd.concat(P, axis=1); hoy = pd.Timestamp.now(); M = P.ffill(limit=7).resample("ME").last()
    if M.index[-1] > hoy: M = M.iloc[:-1]            # el mes en curso no está completo
    M = M["2007-06":]; R = M.pct_change(fill_method=None).iloc[1:]; ref = len(R); S, sin = [], []
    for g, k, n, s in T:
        if s not in R or M[s].isna().iloc[0] or R[s].isna().any(): sin.append([g, k, n]); continue
        r = R[s]; o = aporta(r.values, 60); o3 = aporta(r.values, 36); x = {"g": g, "k": k, "n": n, "an": an(r), "ca": ca(r.values), "gana": float((o > 1).mean()), "peor": float(o.min()), "med": float(np.median(o)), "p3": float(o3.min())}
        x["v"] = nivel(g, x, VI.get(s, 0)); S.append(x)
    # Orden: promedio de tres puestos (peor caída, peor resultado en 5 años y cuántas veces ganó), dentro de cada nivel
    d = pd.DataFrame(S); d["o"] = (d.ca.rank(pct=True) + d.peor.rank(pct=True) + d.gana.rank(pct=True)) / 3
    S = [{**{a: round(b, 4) if isinstance(b, float) else b for a, b in x.items()}, "o": round(float(o), 4)} for x, o in zip(S, d.o)]; S.sort(key=lambda x: (x["v"], -x["o"]))
    if len(S) < 200: raise SystemExit(f"solo {len(S)} con historia: no se publica")
    f = {"desde": str(R.index[0].date()), "hasta": str(R.index[-1].date()), "meses": ref, "l": S, "sin": sin}
    (AQUI / "seguro.json").write_text(json.dumps(limpio(f), ensure_ascii=False))
    print(len(S), "con nota;", len(sin), "sin historia"); print(pd.crosstab(d.g, d.v))
    for g, t in (("f", 15), ("u", 40), ("e", 25)): print(pd.DataFrame([x for x in S if x["g"] == g][:t])[["k", "n", "v", "an", "ca", "gana", "peor", "med"]].round(2).to_string())
    ver = {e["s"] for e in D["emp"] if e["z"] == "v"}; print(pd.DataFrame([x for x in S if x["g"] == "e" and x["k"] in ver])[["k", "v", "an", "ca", "gana", "peor", "med"]].round(2).to_string()); print([x for x in sin if x[0] != "e" or x[1] in ver])
if __name__ == "__main__": main()
