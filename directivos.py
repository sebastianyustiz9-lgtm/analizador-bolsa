"""Compras de acciones hechas por directivos, o por fondos que manejan (Formulario 4 de la SEC), últimos 90 días.
Guarda lo ya leído en directivos.json: la primera vez demora; luego solo lee lo nuevo."""
import io, json, os, sys, time, datetime as dt
import xml.etree.ElementTree as ET
from pathlib import Path
import pandas as pd, requests
from analizador import LISTA_EEUU, REPETIDAS
AQUI = Path(__file__).parent; UA = {"User-Agent": "analizador-bolsa " + os.environ.get("SEC_CORREO", "")}
S = requests.Session(); S.headers.update(UA)

def leer(xml, cik):
    """Compras en el mercado (código P). Se dejan fuera acciones recibidas como sueldo, opciones y ventas."""
    x = ET.fromstring(xml); v = lambda n, p: (n.findtext(p) or "").strip()
    if int(v(x, "issuer/issuerCik") or 0) != int(cik): return []
    d = x.find("reportingOwner"); si = lambda k: v(d, "reportingOwnerRelationship/" + k).lower() in ("1", "true")
    if not (si("isDirector") or si("isOfficer")): return []
    car = v(d, "reportingOwnerRelationship/officerTitle") if si("isOfficer") else ""; o = []
    for t in x.iterfind("nonDerivativeTable/nonDerivativeTransaction"):
        if v(t, "transactionCoding/transactionCode") != "P" or v(t, "transactionAmounts/transactionAcquiredDisposedCode/value") != "A": continue
        try: n, p = float(v(t, "transactionAmounts/transactionShares/value")), float(v(t, "transactionAmounts/transactionPricePerShare/value"))
        except ValueError: continue
        if n * p > 0: o.append([v(t, "transactionDate/value")[:10], v(d, "reportingOwnerId/rptOwnerName").title(), "jefe" if any(k in car.upper() for k in ("CEO", "CHIEF EXECUTIVE")) else "finanzas" if any(k in car.upper() for k in ("CFO", "CHIEF FINANCIAL")) else "directivo" if si("isOfficer") else "consejo", round(n * p), round(p, 2)])
    return o

def pide(u):
    for k in range(3):
        time.sleep(.17); q = S.get(u, timeout=40)
        if q.status_code == 200: return q
        if q.status_code == 404: return None
        time.sleep(4 * (k + 1))
    raise RuntimeError(f"la SEC respondió {q.status_code}")

def main():
    if "@" not in UA["User-Agent"]: sys.exit("Falta el secreto SEC_CORREO.")
    t = pd.read_csv(io.StringIO(requests.get(LISTA_EEUU, timeout=30).text)); t = t[~t.Symbol.isin(REPETIDAS)]
    ruta = AQUI / "directivos.json"; g = json.loads(ruta.read_text()) if ruta.exists() else {"leidos": {}, "c": {}}
    desde = str(dt.date.today() - dt.timedelta(days=90)); ini = time.time(); leidas = malas = 0
    for s, c in zip(t.Symbol.str.replace(".", "-"), t.CIK):
        if time.time() - ini > 60 * 60: print("se acabó el tiempo; sigue mañana"); break
        try:
            q = pide(f"https://data.sec.gov/submissions/CIK{int(c):010d}.json")
            if q is None: continue
            f = q.json()["filings"]["recent"]; ya = set(g["leidos"].get(s, [])); act = []
            for form, acc, fe, doc in zip(f["form"], f["accessionNumber"], f["filingDate"], f["primaryDocument"]):
                if fe < desde: break
                if form != "4": continue
                act.append(acc)
                if acc in ya: continue
                x = pide(f"https://www.sec.gov/Archives/edgar/data/{int(c)}/{acc.replace('-', '')}/{doc.split('/')[-1]}"); leidas += 1
                if x is not None:
                    n = leer(x.content, c)
                    if n: g["c"].setdefault(s, []).extend(n)
            g["leidos"][s] = act
        except Exception as e:
            malas += 1; print("falla", s, type(e).__name__, str(e)[:80])
            if malas > 15: print("demasiadas fallas: se detiene"); break
    g["c"] = {s: v for s, l in g["c"].items() if (v := sorted([x for x in l if x[0] >= desde], reverse=True))}
    g["fecha"] = str(dt.date.today()); ruta.write_text(json.dumps(g, ensure_ascii=False))
    print("informes leídos", leidas, "empresas con compras", len(g["c"]), "empresas revisadas", len(g["leidos"]), round((time.time() - ini) / 60, 1), "min")
if __name__ == "__main__": main()
