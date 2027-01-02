"""Analizador de la bolsa: puntúa empresas con reglas de inversionistas conocidos.
Uso:  python analizador.py            (datos reales)
      python analizador.py --ejemplo  (empresas inventadas, para probar)
No compra ni vende nada. La cartera es ficticia."""
import io, json, re, sys, time, datetime as dt, urllib.parse, xml.etree.ElementTree as ET
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np, pandas as pd

AQUI = Path(__file__).parent
LISTA_EEUU = "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
# Empresas grandes de otros países que se compran en dólares en la bolsa de Estados Unidos
MUNDO = {"Taiwán": {"TSM": "TSMC"}, "Países Bajos": {"ASML": "ASML", "ING": "ING"},
 "Reino Unido": {"AZN": "AstraZeneca", "SHEL": "Shell", "HSBC": "HSBC", "UL": "Unilever", "BP": "BP", "GSK": "GSK", "RIO": "Rio Tinto", "BTI": "British American Tobacco", "DEO": "Diageo", "RELX": "RELX", "NGG": "National Grid", "BCS": "Barclays"},
 "Suiza": {"NVS": "Novartis", "UBS": "UBS"}, "Dinamarca": {"NVO": "Novo Nordisk"}, "Alemania": {"SAP": "SAP", "DB": "Deutsche Bank"},
 "Francia": {"TTE": "TotalEnergies", "SNY": "Sanofi"}, "España": {"SAN": "Banco Santander", "BBVA": "BBVA", "TEF": "Telefónica"},
 "Italia": {"RACE": "Ferrari", "E": "Eni"}, "Bélgica": {"BUD": "AB InBev"}, "Suecia": {"SPOT": "Spotify"}, "Noruega": {"EQNR": "Equinor"},
 "Japón": {"TM": "Toyota", "SONY": "Sony", "MUFG": "Mitsubishi UFJ", "HMC": "Honda", "SMFG": "Sumitomo Mitsui", "MFG": "Mizuho", "TAK": "Takeda"},
 "Canadá": {"RY": "Royal Bank of Canada", "TD": "Toronto-Dominion", "SHOP": "Shopify", "ENB": "Enbridge", "CNQ": "Canadian Natural", "CNI": "Canadian National", "BN": "Brookfield", "AEM": "Agnico Eagle"},
 "Australia": {"BHP": "BHP"}, "Corea del Sur": {"KB": "KB Financial", "SKM": "SK Telecom"},
 "India": {"HDB": "HDFC Bank", "IBN": "ICICI Bank", "INFY": "Infosys"},
 "China": {"BABA": "Alibaba", "PDD": "PDD", "JD": "JD.com", "BIDU": "Baidu", "NTES": "NetEase", "TCOM": "Trip.com"},
 "Brasil": {"VALE": "Vale", "PBR": "Petrobras", "ITUB": "Itaú Unibanco", "NU": "Nubank"}, "Argentina": {"MELI": "Mercado Libre"},
 "México": {"AMX": "América Móvil", "FMX": "FEMSA"}}
MERCADOS = {"SPY": "Estados Unidos (500 grandes)", "EWZ": "Brasil", "EWW": "México", "VGK": "Europa",
 "EWJ": "Japón", "MCHI": "China", "INDA": "India", "XLK": "Tecnología", "XLV": "Salud", "XLF": "Finanzas",
 "XLE": "Energía", "XLY": "Consumo no esencial", "XLP": "Consumo básico", "XLI": "Industria", "XLU": "Servicios básicos",
 "XLB": "Materiales", "XLRE": "Inmobiliario", "XLC": "Comunicaciones", "GLD": "Oro", "COPX": "Mineras de cobre", "TLT": "Bonos largos de EE. UU."}
SECTOR = {"Technology": "Tecnología", "Information Technology": "Tecnología", "Healthcare": "Salud", "Health Care": "Salud",
 "Financial Services": "Finanzas", "Financials": "Finanzas", "Energy": "Energía", "Consumer Cyclical": "Consumo no esencial",
 "Consumer Discretionary": "Consumo no esencial", "Consumer Defensive": "Consumo básico", "Consumer Staples": "Consumo básico",
 "Industrials": "Industria", "Utilities": "Servicios básicos", "Basic Materials": "Materiales", "Materials": "Materiales",
 "Real Estate": "Inmobiliario", "Communication Services": "Comunicaciones"}
# Peso de cada método en el puntaje final (suman 1)
PESOS = {"valor": .20, "calidad": .24, "solidez": .14, "crecimiento": .12, "magica": .10, "tendencia": .14, "estabilidad": .06}
CAMPOS = ["trailingPE", "forwardPE", "priceToBook", "returnOnEquity", "returnOnAssets", "operatingMargins", "profitMargins",
 "debtToEquity", "revenueGrowth", "earningsGrowth", "enterpriseToEbitda", "freeCashflow", "operatingCashflow", "marketCap",
 "currentPrice", "exchange", "currency", "financialCurrency", "sector", "shortName"]
EXTRA = ["fscore", "bruta", "activos", "papel", "reparto", "normal", "ult", "anual", "det"]   # salen de los balances anuales
HISTORIA_REVISADA = True   # números comprobados el 30-12-2026
VERSION = 5   # si cambia lo que se saca de los balances, se bajan todos de nuevo
REPETIDAS = {"GOOG", "FOX", "NWS"}   # segunda clase de acción de la misma empresa
COMISION, INICIAL, N = .001, 10000.0, 10


def num(x):
    try:
        x = float(x); return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


# ---------- balances ----------
def balances(tk):
    """Solidez de Piotroski (0 a 9), ganancia bruta sobre activos (Novy-Marx) y crecimiento de activos (Cooper, Gulen y Schill)."""
    return medir(tk.income_stmt, tk.balance_sheet, tk.cashflow)

def medir(res, bal, caja):
    def f(t, *nombres):
        for n in nombres:
            if t is not None and n in t.index:
                v = t.loc[n].sort_index(ascending=False); v = v[v.notna()]
                if len(v): return {k.year: float(x) for k, x in v.items()}
        return {}
    gan, act, bru = f(res, "Net Income"), f(bal, "Total Assets"), f(res, "Gross Profit")
    ven, ope = f(res, "Total Revenue"), f(caja, "Operating Cash Flow", "Cash Flow From Continuing Operating Activities")
    deu, ac, pc = f(bal, "Long Term Debt"), f(bal, "Current Assets"), f(bal, "Current Liabilities")
    # Dinero devuelto a los accionistas: dividendos + recompras - acciones nuevas (Boudoukh y otros)
    div, rec, emi = f(caja, "Cash Dividends Paid", "Common Stock Dividend Paid"), f(caja, "Repurchase Of Capital Stock"), f(caja, "Issuance Of Capital Stock")
    acc = f(bal, "Ordinary Shares Number", "Share Issued")
    if len(act) < 2: return {}
    a = max(act); b = a - 1
    if b not in act: return {}
    q = lambda x, y, k: x[k] / y[k] if k in x and k in y and y[k] else np.nan
    par = lambda u, v, op: np.nan if np.isnan(u) or np.isnan(v) else float(op(u, v))
    ra, rb, ca = q(gan, act, a), q(gan, act, b), q(ope, act, a)
    mas, menos = (lambda u, v: u > v), (lambda u, v: u < v)
    sen = [par(ra, 0, mas), par(ca, 0, mas), par(ra, rb, mas), par(ca, ra, mas),
      par(q(deu, act, a), q(deu, act, b), lambda u, v: u <= v), par(q(ac, pc, a), q(ac, pc, b), mas),
      par(acc.get(a, np.nan), acc.get(b, np.nan), lambda u, v: u <= v * 1.005),
      par(q(bru, ven, a), q(bru, ven, b), mas), par(q(ven, act, a), q(ven, act, b), mas)]
    hay = [x for x in sen if not np.isnan(x)]
    return {"fscore": sum(hay) / len(hay) * 9 if len(hay) >= 6 else None, "bruta": num(q(bru, act, a)), "activos": act[a] / act[b] - 1,
      "papel": num(ra - ca),  # ganancia que no llegó en efectivo (Sloan): mientras más baja, mejor
      "anual": [[y, gan[y], f(bal, "Stockholders Equity", "Common Stock Equity").get(y), f(caja, "Free Cash Flow").get(y), deu.get(y)] for y in sorted(gan)],
      "det": {k: f(t, *n).get(a) for k, t, n in (("ebit", res, ("EBIT", "Operating Income")), ("inte", res, ("Interest Expense", "Interest Expense Non Operating")), ("bru", res, ("Gross Profit",)),
         ("ven", res, ("Total Revenue",)), ("ope", res, ("Operating Income",)), ("act", bal, ("Total Assets",)), ("ac", bal, ("Current Assets",)), ("pc", bal, ("Current Liabilities",)),
         ("fijo", bal, ("Net PPE",)), ("td", bal, ("Total Debt",)), ("efe", bal, ("Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents")), ("pat", bal, ("Stockholders Equity", "Common Stock Equity")),
         ("div", caja, ("Cash Dividends Paid", "Common Stock Dividend Paid")))},
      "ult": gan.get(max(gan)) if gan else None,
      "normal": sum(gan.values()) / len(gan) if len(gan) >= 3 else None,  # ganancia promedio de varios años (Graham)
      "reparto": -div.get(a, 0) - rec.get(a, 0) - emi.get(a, 0) if a in ope else None}

def con_balances(filas, yf, ruta):
    """Los balances cambian poco: la primera vez se bajan todos y luego cada día se renueva una quinta parte."""
    g = {k: v for k, v in (json.loads(ruta.read_text()) if ruta.exists() else {}).items() if v.get("ver") == VERSION}
    hoy = str(dt.date.today()); orden = sorted(filas, key=lambda x: g.get(x["simbolo"], {}).get("f", ""))
    faltan = [x for x in orden if x["simbolo"] not in g]
    for x in faltan + [x for x in orden if x["simbolo"] in g][:max(0, len(filas) // 5 - len(faltan))]:
        try:
            m = balances(yf.Ticker(x["simbolo"]))
            if m: g[x["simbolo"]] = limpio({"f": hoy, "ver": VERSION, **m})
        except Exception as e: print("sin balance", x["simbolo"], type(e).__name__)
        time.sleep(.3)
    ruta.write_text(json.dumps(g))
    return [{**x, **{k: g.get(x["simbolo"], {}).get(k) for k in EXTRA}} for x in filas]


# ---------- datos ----------
def datos_reales():
    import requests, yfinance as yf
    t = pd.read_csv(io.StringIO(requests.get(LISTA_EEUU, timeout=30).text))
    emp = {s.replace(".", "-"): (n, "Estados Unidos", g) for s, n, g in zip(t["Symbol"], t["Security"], t["GICS Sector"]) if s not in REPETIDAS}
    emp |= {s: (n, pais, None) for pais, g in MUNDO.items() for s, n in g.items() if s not in emp}
    todos = list(emp) + list(MERCADOS)
    trozos = []
    for i in range(0, len(todos), 100):
        d = yf.download(todos[i:i+100], period="2y", auto_adjust=True, progress=False, threads=True)["Close"]
        trozos.append(d); time.sleep(2)
    precios = pd.concat(trozos, axis=1).sort_index()
    ny = dt.datetime.now(ZoneInfo("America/New_York"))   # el día en curso solo cuenta cuando ya cerró la bolsa
    if (ny.hour, ny.minute) < (16, 15): precios = precios[precios.index.date < ny.date()]
    filas = []
    for s, (n, pais, sec) in emp.items():
        info = {}
        for intento in range(3):
            try:
                info = yf.Ticker(s).info or {}; break
            except Exception as e:
                print("reintento", s, type(e).__name__); time.sleep(5 * (intento + 1))
        filas.append({"simbolo": s, "nombre": n, "pais": pais, **{c: info.get(c) for c in CAMPOS}, "sector": info.get("sector") or sec})
        time.sleep(.25)
    t = pd.DataFrame(con_balances(filas, yf, AQUI / "balances.json"))
    otras = sorted({m for m in t.financialCurrency.dropna() if m != "USD"}); t["cambio"] = np.nan; t.loc[t.financialCurrency.eq("USD"), "cambio"] = 1.0
    if otras:   # dólares por cada unidad de la moneda en que informa la empresa
        fx = yf.download([m + "USD=X" for m in otras], period="1mo", progress=False)["Close"].ffill().iloc[-1]
        t["cambio"] = t["cambio"].fillna(t.financialCurrency.map({m: num(fx.get(m + "USD=X")) for m in otras}))
        print("monedas", {m: num(fx.get(m + "USD=X")) for m in otras})
    return t, precios


def datos_ejemplo():
    r = np.random.default_rng(7); fechas = pd.bdate_range(end=dt.date.today(), periods=504)
    a = ["Andes", "Boreal", "Cumbre", "Delta", "Estero", "Faro", "Glaciar", "Horizonte", "Isla", "Jade", "Lago", "Marea"]
    b = ["Salud", "Energía", "Digital", "Minera", "Bancaria"]
    sec = {"Salud": "Healthcare", "Energía": "Energy", "Digital": "Technology", "Minera": "Basic Materials", "Bancaria": "Financial Services"}
    filas, p = [], {}
    for i, (x, y) in enumerate((x, y) for x in a for y in b):
        s = f"EJ{i+1:02d}"; q = r.normal()
        p[s] = 50 * np.exp(np.cumsum(r.normal(.0003 + .0004*q, .012 + .008*r.random(), 504)))
        filas.append(dict(simbolo=s, nombre=f"{x} {y}", pais="Japón" if i % 4 == 0 else "Estados Unidos", sector=sec[y],
          trailingPE=max(5, r.normal(20, 8)), forwardPE=max(5, r.normal(18, 7)), priceToBook=abs(r.normal(3, 2)) + .3,
          returnOnEquity=.14 + .08*q, returnOnAssets=.07 + .03*q, operatingMargins=.16 + .07*q, profitMargins=.1 + .06*q,
          debtToEquity=abs(r.normal(80, 60)), revenueGrowth=r.normal(.07, .1), earningsGrowth=r.normal(.1, .2),
          enterpriseToEbitda=max(3, r.normal(13, 5)), freeCashflow=r.normal(5, 3)*1e9, operatingCashflow=6e9, marketCap=1e11,
          currentPrice=p[s][-1], currency="USD", financialCurrency="USD", shortName=x, exchange="NYQ",
          fscore=float(np.clip(round(5.5 + 1.5*q + r.normal()), 0, 9)), bruta=max(.02, .3 + .12*q), activos=r.normal(.07, .1), papel=r.normal(-.03, .04), reparto=r.normal(3, 2)*1e9, det=dict(ebit=7e9, inte=3e8, bru=2e10, ven=4e10, ope=7e9, act=5e10, ac=2e10, pc=9e9, fijo=1e10, td=8e9, efe=5e9, pat=2.5e10, div=-1e9), anual=[[2022+j, 5e9*(1.05+.05*q)**j, 2.5e10, 5e9, 8e9] for j in range(4)], ult=5e9, normal=max(.5, r.normal(5, 2))*1e9))
    for m in MERCADOS: p[m] = 100 * np.exp(np.cumsum(r.normal(.0003, .01, 504)))
    return pd.DataFrame(filas), pd.DataFrame(p, index=fechas)


# ---------- puntajes ----------
def pct(s, alto=True):
    """Lugar de cada empresa frente a las demás: 0 = peor, 100 = mejor."""
    return s.rank(pct=True, ascending=alto) * 100

def prom(*c, minimo=2):
    d = pd.concat(c, axis=1); return d.mean(axis=1).where(d.notna().sum(axis=1) >= minimo)

def cambio(s, meses):
    """Cambio por fecha de calendario: contar filas falla porque Chile y EE. UU. tienen feriados distintos."""
    s = s.dropna()
    if not len(s): return np.nan
    antes = s.index[-1] - pd.DateOffset(months=meses)
    return s.iloc[-1] / s.asof(antes) - 1 if s.index[0] <= antes else np.nan

def puntuar(f, precios):
    f = f.copy()
    for c in CAMPOS:
        if c not in ("exchange", "currency", "financialCurrency", "sector", "shortName"): f[c] = f[c].map(num)
    for c in EXTRA:
        if c not in ("anual", "det"): f[c] = f[c].map(num) if c in f else np.nan
    f["sector"] = f["sector"].map(lambda x: SECTOR.get(x, "Otro"))
    P = {s: precios[s].dropna() for s in precios}; fin_datos = precios.index[-1]
    vacia = pd.Series(dtype=float)
    col = lambda s: P[s] if s in P and len(P[s]) and (fin_datos - P[s].index[-1]).days <= 7 else vacia
    f["precio"] = [col(s).iloc[-1] if len(col(s)) else np.nan for s in f.simbolo]
    f["r3m"] = [cambio(col(s), 3) for s in f.simbolo]
    f["r12m"] = [cambio(col(s), 12) for s in f.simbolo]
    f["r12_1"] = [col(s).iloc[-22] / col(s).iloc[-253] - 1 if len(col(s)) > 252 else np.nan for s in f.simbolo]
    f["sobre200"] = [col(s).iloc[-1] / col(s).iloc[-200:].mean() - 1 if len(col(s)) >= 200 else np.nan for s in f.simbolo]
    f["vol"] = [col(s).pct_change().iloc[-252:].std() * 252**.5 if len(col(s)) > 252 else np.nan for s in f.simbolo]
    f["bajomax"] = [col(s).iloc[-1] / col(s).iloc[-252:].max() - 1 if len(col(s)) > 252 else np.nan for s in f.simbolo]
    f["caida"] = [(col(s) / col(s).cummax() - 1).min() if len(col(s)) > 252 else np.nan for s in f.simbolo]
    fin = f.sector.eq("Finanzas")
    # Si la empresa informa en una moneda y cotiza en otra, las razones que las mezclan no son confiables
    mezcla = f.financialCurrency.notna() & f.currency.notna() & (f.financialCurrency != f.currency)
    # Con moneda distinta se convierte al dólar y se usa la ganancia del último año informado
    fx = (f["cambio"].map(num) if "cambio" in f else pd.Series(1.0, index=f.index)).where(f.currency.eq("USD"))
    f["fxr"] = fx
    for c in ("normal", "ult", "reparto", "freeCashflow"): f[c] = f[c] * fx
    pe = f.trailingPE.where((f.trailingPE > 0) & ~mezcla).fillna((f.marketCap / f.ult).where(mezcla & (f.ult > 0))); pb = f.priceToBook.where((f.priceToBook > 0) & ~mezcla)
    ev = f.enterpriseToEbitda.where((f.enterpriseToEbitda > 0) & ~fin & ~mezcla)
    fcf = (f.freeCashflow / f.marketCap).where(~fin)
    crec = f.earningsGrowth.clip(-1, 1)          # evita que un rebote desde casi cero domine
    peg = (pe / (crec * 100)).where(crec > .02)
    roe = f.returnOnEquity.where(f.returnOnEquity.abs() < 1.5)  # patrimonio casi nulo distorsiona
    deuda = f.debtToEquity.where(~fin)
    normal = (f.normal / f.marketCap)
    f["valor"] = prom(pct(pe, False), pct(normal), pct(pb, False), pct(fcf), pct((f.reparto / f.marketCap)))
    f["calidad"] = prom(pct(roe), pct(f.returnOnAssets), pct(f.operatingMargins), pct(deuda, False), pct(f.bruta.where(~fin)))
    # Piotroski no se diseñó para bancos; crecer en activos demasiado rápido suele anticipar peores retornos
    partes = [(pct(f.fscore), .6), (pct(f.activos, False), .2), (pct(f.papel, False), .2)]
    f["solidez"] = (sum(x.fillna(0) * w for x, w in partes) / sum(x.notna() * w for x, w in partes)).where(~fin & f.fscore.notna())
    f["crecimiento"] = prom(pct(f.revenueGrowth), pct(crec), pct(peg, False))
    f["magica"] = prom(pct(ev, False), pct(f.returnOnAssets.where(~fin)))
    f["tendencia"] = prom(pct(f.r12_1), pct(f.sobre200))
    f["estabilidad"] = prom(pct(f.vol, False), pct(f.caida))
    k = list(PESOS); w = pd.Series(PESOS); X = f[k]
    f["cobertura"] = X.notna().mul(w).sum(axis=1)
    f["puntaje"] = (X.mul(w).sum(axis=1) / f.cobertura).where(f.cobertura >= .6).round(1)  # .6 deja entrar a las que informan en otra moneda, con aviso
    f["lugar"] = f.puntaje.rank(pct=True)
    f["pe"], f["fcf"], f["roe"], f["deuda"], f["crec"] = pe, fcf, roe, deuda, f.earningsGrowth
    f["mezcla"] = mezcla
    return f.sort_values("puntaje", ascending=False, na_position="last").reset_index(drop=True)

FRASE = {"valor": "Barata frente a sus ganancias y activos", "calidad": "Negocio muy rentable y con poca deuda",
 "solidez": "Sus cuentas mejoran año a año",
 "crecimiento": "Ventas y ganancias en aumento", "magica": "Buen negocio a precio razonable",
 "tendencia": "El precio viene subiendo con fuerza", "estabilidad": "Menos altibajos que el resto"}
def razones(r): return [FRASE[k] for k in sorted(PESOS, key=lambda k: -(r[k] if pd.notna(r[k]) else -1)) if pd.notna(r[k]) and r[k] >= 65][:3]
def riesgos(r):
    o = []
    if r.pe > 35: o.append(f"Cara: se paga {r.pe:.0f} veces lo que gana al año")
    if r.normal > 0 and r.pe > 0 and r.marketCap / r.pe > 2 * r.normal: o.append("Gana más del doble que su promedio de años recientes: puede ser un pico pasajero")
    if r.deuda > 150: o.append("Deuda alta")
    if r.fscore <= 3 and r.sector != "Finanzas": o.append(f"Cuentas débiles: {r.fscore:.0f} de 9 en la prueba de Piotroski")
    if r.papel > .05 and r.sector != "Finanzas": o.append("Parte de sus ganancias no llegó en efectivo")
    if r.crec < -.05: o.append(f"Sus ganancias cayeron {abs(r.crec)*100:.0f}%")
    if r.sobre200 < -.05: o.append("El precio está en tendencia de baja")
    if r.r12m > .8: o.append(f"Ya subió {r.r12m*100:.0f}% en un año: puede corregir")
    if r.vol > .4: o.append("Precio muy inestable")
    if r.caida < -.35: o.append(f"Llegó a caer {abs(r.caida)*100:.0f}% en los últimos dos años")
    if r.mezcla: o.append("Informa en otra moneda: su precio se mide con el último año informado")
    return o[:4] or ["Sin alertas en los datos, pero igual puede caer con el mercado"]


# ---------- examen Buffett ----------
def valor(caja, crec, tasa, final=.025):
    """Suma de la caja futura traída a hoy: 10 años creciendo y luego un ritmo lento para siempre."""
    v, f = 0.0, caja
    for a in range(1, 11): f *= 1 + crec; v += f / (1 + tasa) ** a
    return v + f * (1 + final) / (tasa - final) / (1 + tasa) ** 10

MAESTROS = [
 {"id": "graham", "n": "Benjamin Graham", "e": "Empresas sólidas y baratas", "q": "Maestro de Buffett. Son sus reglas para el inversionista prudente, adaptadas a 4 años de datos (él pedía 10 y 20).",
  "c": ["Empresa grande: vale 2.000 millones de dólares o más", "Tiene el doble de lo que debe a corto plazo", "Ganó dinero los 4 años", "Paga dividendos", "Sus ganancias crecieron en el período", "Cuesta hasta 15 veces su ganancia promedio de 3 años", "Precio por ganancias por precio sobre patrimonio: hasta 22,5"]},
 {"id": "buffett", "n": "Warren Buffett", "e": "Negocios excelentes a buen precio", "q": "Berkshire ganó 19,7% al año entre 1965 y 2025, contra 10,5% del S&P 500. Los límites exactos son nuestros.",
  "c": ["Ganó dinero los 4 años", "Rentabilidad de 15% o más en promedio, y nunca bajo 10%", "Sus ganancias crecieron 3% o más al año", "Podría pagar su deuda con 4 años de ganancias", "Sus ganancias llegan en efectivo", "Margen de seguridad: cuesta menos que un cálculo prudente de su valor"]},
 {"id": "lynch", "n": "Peter Lynch", "e": "Crecimiento sin pagar de más", "q": "Su fondo Magellan rindió 29,2% al año entre 1977 y 1990. Prefería empresas más pequeñas que las de esta lista.",
  "c": ["Ganancias creciendo entre 15% y 30% al año", "Precio por ganancias menor que su crecimiento más dividendo", "Deuda de hasta 25% de su patrimonio", "Cuesta menos de 30 veces sus ganancias"]},
 {"id": "greenblatt", "n": "Joel Greenblatt", "e": "Fórmula mágica: bueno y barato", "q": "Su fórmula ordena toda la bolsa y compra las 20 o 30 primeras. Deja fuera finanzas, servicios básicos y extranjeras.",
  "c": ["Gana 25% o más sobre el capital que usa", "Está en el 20% más barato según ganancia operativa y valor total"]},
 {"id": "oneil", "n": "William O'Neil", "e": "Líderes que ya están subiendo", "q": "Autor del método CAN SLIM. Compra fuerza, no gangas: suele chocar con Graham. Él también cortaba rápido las pérdidas.",
  "c": ["Ganancias del último trimestre: 25% o más", "Ventas del último trimestre: 20% o más", "Ganancias anuales creciendo 25% o más", "Rentabilidad de 17% o más", "Subió más que el 80% de las empresas en un año", "A menos de 15% de su máximo de un año", "El mercado general está en alza"]},
 {"id": "smith", "n": "Terry Smith", "e": "Comprar calidad y no hacer nada", "q": "Su fondo Fundsmith rindió 13,2% al año desde 2010, contra 12,2% de su índice, pero va atrás desde 2022. Los límites se basan en los promedios de su cartera y en filtros de terceros.",
  "c": ["Gana 20% o más sobre el capital empleado", "Margen bruto de 40% o más", "Margen operativo de 15% o más", "Convierte en caja el 80% o más de sus ganancias", "Su ganancia cubre 10 veces los intereses", "Deja en caja 3,3% o más de su precio al año"]},
 {"id": "carlisle", "n": "Tobias Carlisle", "e": "Lo más barato, aunque sea feo", "q": "Autor del múltiplo del comprador. Fue la fórmula con mayor ganancia bruta en el estudio de 1963 a 2022, y también sufrió caídas fuertes.",
  "c": ["Está en el 10% más barato según ganancia operativa y valor total", "Genera efectivo con su negocio"]},
 {"id": "piotroski", "n": "Joseph Piotroski", "e": "Barata y mejorando", "q": "Profesor, no gestor. Buscaba empresas baratas por patrimonio cuyas cuentas mejoran.",
  "c": ["Está en el 20% más barato según su patrimonio", "Cumple 7 o más de sus 9 señales"]}]

def consejo(f, ter):
    """Veredicto de cada maestro: 1 cumple, 0 no cumple o falta el dato, - no aplica. Aprueba solo con puros unos."""
    D = pd.DataFrame([x if isinstance(x, dict) else {} for x in f.det], index=f.index, columns=["ebit", "inte", "bru", "ven", "ope", "act", "ac", "pc", "fijo", "td", "efe", "pat", "div"]).astype(float)
    fin, bas, usa = f.sector.eq("Finanzas"), f.sector.eq("Servicios básicos"), f.pais.eq("Estados Unidos")
    ev = f.marketCap + (D.td.fillna(0) - D.efe.fillna(0)) * f.fxr; ey = (D.ebit * f.fxr / ev).where(ev > 0)
    ley, lpb = ey.where(~fin).rank(pct=True), (D["pat"] * f.fxr / f.marketCap).where(D["pat"] > 0).rank(pct=True); lr = f.r12m.rank(pct=True)
    sal, ext = {}, {}
    for i, r in f.iterrows():
        d, x = D.loc[i], r.anual if isinstance(r.anual, list) else []
        x = pd.DataFrame(x[-4:], columns=["y", "g", "p", "c", "d"]).astype(float); g = x.g; n4 = len(g) == 4; u = g.iloc[-1] if len(g) else np.nan
        cr = (g.iloc[-1] / g.iloc[0]) ** (1 / 3) - 1 if n4 and g.iloc[0] > 0 and g.iloc[-1] > 0 else np.nan
        roe = (g / x.p.where(x.p > 0)).dropna(); ca = x.c.dropna(); m = r.marketCap; p3 = m / (g.iloc[-3:].mean() * r.fxr) if len(g) >= 3 and g.iloc[-3:].mean() > 0 else np.nan
        pb = m / (d["pat"] * r.fxr) if d["pat"] > 0 else np.nan; pe = r.pe; dy = -d["div"] * r.fxr / m * 100 if d["div"] < 0 else 0; F = bool(fin[i]); v = {}
        N = None   # no aplica
        v["graham"] = [m >= 2e9, N if F else d.ac >= 2 * d.pc, n4 and (g > 0).all(), d["div"] < 0, n4 and g.iloc[-1] > g.iloc[0], p3 <= 15, pe * pb <= 22.5]
        base = ca.iloc[-3:].mean() * r.fxr if len(ca) >= 3 else np.nan; mar = False
        if not F and base > 0 and m > 0 and r.precio > 0:
            k = float(np.clip(cr if cr == cr else 0, 0, .08)); por = r.precio / m; ext[r.simbolo] = [valor(base, k / 2, .11) * por, valor(base, k, .09) * por]; mar = r.precio <= ext[r.simbolo][0]
        deu = x.d.iloc[-1] if len(x) else np.nan
        v["buffett"] = [n4 and (g > 0).all(), len(roe) == 4 and roe.mean() >= .15 and roe.min() >= .10, cr >= .03, N if F else u > 0 and (np.isnan(deu) or deu <= 4 * u), N if F else len(ca) == 4 and g.sum() > 0 and ca.sum() >= .7 * g.sum(), N if F else mar]
        v["lynch"] = [.15 <= cr <= .30, cr > 0 and pe / (cr * 100 + dy) <= 1, N if F else d["pat"] > 0 and (0 if np.isnan(d.td) else d.td) <= .25 * d["pat"], pe < 30]
        cap = d.ac - d.pc + d.fijo; neto = cap - max(0, (0 if np.isnan(d.efe) else d.efe))   # el efectivo sobrante no es capital que use el negocio
        roc = N if F or bas[i] or not usa[i] else (d.ebit > 0 and (neto <= 0 or d.ebit / neto >= .25) and not np.isnan(cap))
        v["greenblatt"] = [roc, N if roc is N else ley[i] >= .8]
        v["oneil"] = [r.earningsGrowth >= .25, r.revenueGrowth >= .20, cr >= .25, r.returnOnEquity >= .17, lr[i] >= .8, r.bajomax >= -.15, ter is not None and ter > 0]
        fcf = x.c.iloc[-1] if len(x) else np.nan
        cub = d.ebit >= 10 * abs(d.inte) if not np.isnan(d.inte) else d.ebit > 0 and (np.isnan(d.td) or d.td <= d.ebit)
        v["smith"] = [N] * 6 if F else [d.ebit / (d.act - d.pc) >= .20 if d.act > d.pc else False, d.bru / d.ven >= .40, d.ope / d.ven >= .15, u > 0 and fcf >= .8 * u, cub, fcf * r.fxr / m >= .033]
        v["carlisle"] = [N, N] if F else [ley[i] >= .9, r.operatingCashflow > 0]
        v["piotroski"] = [lpb[i] >= .8, N if F else r.fscore >= 7]
        sal[r.simbolo] = ["".join("-" if q is None else "1" if bool(q) else "0" for q in v[z["id"]]) for z in MAESTROS]
    return sal, ext


# ---------- semáforo ----------
def semaforo(r, ter):
    """Siete revisiones extra que se muestran en la ficha. No deciden el color: eso lo hace colorea()."""
    pico = r.normal > 0 and r.pe > 0 and r.marketCap / r.pe > 2 * r.normal
    c = [("Está en el 20% con mejor puntaje", r.lugar >= .8),
      ("No está cara: precio con 50 puntos o más y hasta 35 veces sus ganancias", r.valor >= 50 and not r.pe > 35),
      ("Sus cuentas son sólidas", r.solidez >= 50 or (r.sector == "Finanzas" and r.calidad >= 50)),
      ("Sus ganancias no parecen un pico pasajero", not pico),
      ("Va en alza: sobre su promedio de 200 días", r.sobre200 > 0),
      ("No se disparó: hasta 15% sobre ese promedio y menos de 60% en un año", r.sobre200 <= .15 and r.r12m < .6),
      ("El mercado general está en alza", ter is not None and ter > 0)]
    c = [[t, bool(v)] for t, v in c]
    return "r", c

def colorea(emp):
    """Verde: la aprueban 2 o más maestros (la regla probada en 14 años, solo EE. UU. y sin O'Neil). Amarillo: 1, o 2 fuera de EE. UU. Rojo: ninguno."""
    o = [z["id"] for z in MAESTROS].index("oneil")
    for e in emp:
        n = sum("0" not in x and "-" not in x for i, x in enumerate(e["co"]) if i != o)
        e["z"] = "v" if n >= 2 and e["p"] == "Estados Unidos" else "a" if n else "r"

def registrar(emp, precios, ruta, hoy):
    """Anota cada señal verde nueva y mide cómo le va frente al S&P 500."""
    g = json.loads(ruta.read_text()) if ruta.exists() else {"act": [], "todas": []}
    g["todas"] = [x for x in g["todas"] if x["pais"] != "Chile"]
    P = precios.ffill(limit=5); px = lambda s: float(P[s].iloc[-1]) if s in P and pd.notna(P[s].iloc[-1]) else None
    # "m": señal por maestros. Las que no lo tienen son del puntaje anterior: se siguen midiendo aparte, sin mezclarlas
    verdes = [e["s"] for e in emp if e["z"] == "v"]; ult = {x["s"]: x["f"] for x in g["todas"] if x.get("m")}
    for e in emp:
        abierta = any(x["s"] == e["s"] and x.get("m") and not x.get("sal") for x in g["todas"])
        nueva = e["s"] not in ult or (not abierta and (dt.date.fromisoformat(hoy) - dt.date.fromisoformat(ult[e["s"]])).days > 365)
        if e["z"] == "v" and nueva and px(e["s"]) and px("SPY"):
            g["todas"].append({"s": e["s"], "n": e["n"], "f": hoy, "p": px(e["s"]), "i": px("SPY"), "pais": e["p"], "m": 1})
    g["act"] = verdes; hoy_emp = {e["s"]: e for e in emp}
    for x in g["todas"]:
        # Se relee el precio de la fecha de la señal: así las divisiones de acciones y los dividendos quedan bien contados
        d = pd.Timestamp(x["f"])
        for k, s in (("p", x["s"]), ("i", "SPY")):
            if s in P and P[s].first_valid_index() is not None and P[s].first_valid_index() <= d: x[k] = float(P[s].asof(d))
        if x.get("sal"): continue                      # ya salió: su resultado queda congelado
        if px(x["s"]): x["r"], x["ri"] = px(x["s"]) / x["p"] - 1, px("SPY") / x["i"] - 1
        if x.get("m"):                                 # como en la prueba: se mide un año completo
            x["mot"] = []
            if (dt.date.fromisoformat(hoy) - dt.date.fromisoformat(x["f"])).days >= 365: x["sal"], x["mot"] = hoy, ["cumplió un año"]
            continue
        e = hoy_emp.get(x["s"]); ser = precios[x["s"]].dropna() if x["s"] in precios else []
        mot = []
        if e and e["lu"] < .6: mot.append("su puntaje bajó del 40% mejor")
        if len(ser) >= 200 and ser.iloc[-1] < ser.iloc[-200:].mean() * .97: mot.append("su precio cayó 3% bajo el promedio de 200 días")
        if len(ser) and x.get("r") is not None and x["r"] <= -.2: mot.append("pierde 20% o más desde la señal")
        x["mot"] = mot
        if mot and x["f"] != hoy: x["sal"] = hoy
    ruta.write_text(json.dumps(limpio(g), ensure_ascii=False)); return g["todas"]


# ---------- noticias en español ----------
ESPANOL = re.compile(r"[¿¡ñ]|\b(de|del|la|el|los|las|en|por|con|una|su|sus|para|tras|y|que|se)\b", re.I)
def noticias(nombre, busca=None):
    import requests
    q = urllib.parse.quote(busca or f'"{nombre}" acciones when:7d')
    try:
        x = ET.fromstring(requests.get(f"https://news.google.com/rss/search?q={q}&hl=es-419&gl=CL&ceid=CL:es-419", timeout=20).content)
        todas = [{"t": i.findtext("title") or "", "u": i.findtext("link")} for i in x.iter("item")]
        return [n for n in todas if ESPANOL.search(n["t"].rsplit(" - ", 1)[0])][:3]   # solo titulares en español
    except Exception as e:
        print("sin noticias", nombre, type(e).__name__); return []


# ---------- cartera ficticia ----------
def cartera(top, precios, ruta, hoy):
    """10 empresas en partes iguales, máximo 3 por sector, solo EE. UU. (una sola moneda). Cambia una vez al mes."""
    P = precios.ffill(); px = lambda s: float(P[s].dropna().iloc[-1]) if s in P and P[s].notna().any() else None
    c = json.loads(ruta.read_text()) if ruta.exists() else {"inicio": hoy, "efectivo": INICIAL, "pos": {}, "mes": "", "hist": [], "indice": INICIAL * (1-COMISION) / px("SPY")}
    c.setdefault("ult", {})
    if c["hist"]:   # corrige cantidades por divisiones de acciones y dividendos desde la última vez
        d = pd.Timestamp(c["hist"][-1]["f"]); aj = lambda s, v: v / float(P[s].asof(d)) if v and s in P and pd.notna(P[s].asof(d)) else 1
        c["pos"] = {s: q * aj(s, c["ult"].get(s)) for s, q in c["pos"].items()}; c["indice"] *= aj("SPY", c.get("spy"))
    val = lambda: c["efectivo"] + sum(q * (px(s) or c["ult"].get(s, 0)) for s, q in c["pos"].items())
    if c["mes"] != hoy[:7]:
        elegidas, cuenta = [], {}
        for r in top[top.pais.eq("Estados Unidos") & top.puntaje.notna()].itertuples():
            if cuenta.get(r.sector, 0) < 3 and px(r.simbolo): elegidas.append(r.simbolo); cuenta[r.sector] = cuenta.get(r.sector, 0) + 1
            if len(elegidas) == N: break
        if len(elegidas) == N:
            total = val(); viejo = {s: q * (px(s) or c["ult"].get(s, 0)) for s, q in c["pos"].items()}
            movido = sum(abs(total/N * (s in elegidas) - viejo.get(s, 0)) for s in set(elegidas) | set(viejo))
            neto = total - movido * COMISION
            c["pos"] = {s: neto / N / px(s) for s in elegidas}; c["efectivo"] = 0.0; c["mes"] = hoy[:7]
    c["ult"] = {s: px(s) or c["ult"].get(s, 0) for s in c["pos"]}
    c["spy"] = px("SPY")
    h = {"f": hoy, "v": round(val(), 2), "i": round(c["indice"] * px("SPY"), 2)}
    c["hist"] = [x for x in c["hist"] if x["f"] != hoy] + [h]
    ruta.write_text(json.dumps(c, ensure_ascii=False)); return c


# ---------- fondos ----------
FONDOS = {"IVV": "Copia el S&P 500", "VOO": "Copia el S&P 500", "SPY": "Copia el S&P 500", "QQQ": "100 grandes del Nasdaq, con mucho peso en tecnología",
 "VTI": "Toda la bolsa de Estados Unidos", "SCHD": "Empresas de Estados Unidos que pagan dividendos", "VXUS": "Todo el mundo menos Estados Unidos", "VT": "Todo el mundo", "DBMF": "Futuros, manejados por un fondo",
 "BIL": "Letras del Tesoro de Estados Unidos"}
def grupo_verde(emp, precios):
    """Riesgo de comprar todas las verdes por igual. Solo mide riesgo: su ganancia pasada no sirve, porque se eligieron hoy."""
    v = [e for e in emp if e["z"] == "v" and e["s"] in precios]
    if len(v) < 5: return None
    R = precios[[e["s"] for e in v]].ffill(limit=5).pct_change(fill_method=None).iloc[-500:]; q = (1 + R.mean(axis=1).fillna(0)).cumprod(); c = R.corr().values
    sec = {}
    for e in v: sec[e["sec"]] = sec.get(e["sec"], 0) + 1
    return {"n": len(v), "ca": (q / q.cummax() - 1).min(), "peor": min(float((precios[e["s"]].iloc[-500:].dropna() / precios[e["s"]].iloc[-500:].dropna().cummax() - 1).min()) for e in v),
      "co": float(c[np.triu_indices_from(c, 1)].mean()), "sec": sorted(sec.items(), key=lambda x: -x[1])}

def fondos(precios=None):
    costo = {}
    if precios is None:
        import yfinance as yf
        precios = yf.download(list(FONDOS), period="max", auto_adjust=True, progress=False)["Close"]
        ny = dt.datetime.now(ZoneInfo("America/New_York"))
        if (ny.hour, ny.minute) < (16, 15): precios = precios[precios.index.date < ny.date()]
        for s in FONDOS:
            try: costo[s] = num((yf.Ticker(s).info or {}).get("netExpenseRatio"))
            except Exception as e: print("sin costo", s, type(e).__name__)
    o = []
    for s, n in FONDOS.items():
        if s not in precios or precios[s].notna().sum() < 260: continue
        x = precios[s].dropna(); an = lambda a: (1 + cambio(x, 12 * a)) ** (1 / a) - 1; ca = x / x.cummax() - 1; m = ca.idxmin()
        o.append({"s": s, "n": n, "co": costo.get(s), "a1": an(1), "a5": an(5), "a10": an(10), "ca": ca.min(), "cy": m.year, "de": x.index[0].year,
          "hi": linea(x), "pr": x.iloc[-1], "hoy": ca.iloc[-1], "s200": x.iloc[-1] / x.iloc[-200:].mean() - 1})
    # Bolsa con y sin una parte en futuros, desde que existe DBMF; el reparto se mantiene fijo
    fondos.mez = None
    if "DBMF" in precios and precios["DBMF"].notna().sum() > 500:
        r = precios[["IVV", "DBMF"]].dropna().pct_change().dropna(); fondos.mez = {"de": r.index[0].year}
        for w in (0, .1, .2): c = (1 + r.IVV * (1 - w) + r.DBMF * w - 0).div(1).cumprod(); fondos.mez[str(int(w * 100))] = {"an": float(c.iloc[-1] ** (252 / len(r)) - 1), "ca": float((c / c.cummax() - 1).min())}
        print("mezcla", fondos.mez)
    return o

def eventos(simbolos, ruta, desde="2026-12-29"):
    """Dividendos y divisiones de acciones desde que existe la app: sin esto, la cartera de cada persona mostraría pérdidas falsas. {símbolo: [[fecha, dividendo, división]]}"""
    g = json.loads(ruta.read_text()) if ruta.exists() else {}
    try:
        import yfinance as yf
        L = sorted(set(simbolos))
        for i in range(0, len(L), 80):
            d = yf.download(L[i:i+80], start=desde, actions=True, auto_adjust=False, progress=False, threads=True)
            for s in L[i:i+80]:
                try: di, sp = d["Dividends"][s].fillna(0), d["Stock Splits"][s].fillna(0)
                except KeyError: continue
                q = [[str(f.date()), round(float(di[f]), 6), round(float(sp[f]), 6)] for f in d.index if di[f] or sp[f]]
                if q: g[s] = sorted({x[0]: x for x in g.get(s, []) + q}.values())
            time.sleep(1)
    except Exception as e: print("sin eventos", type(e).__name__, str(e)[:80])
    ruta.write_text(json.dumps(g)); print("eventos", len(g)); return g

def examen(n="examen"):
    """Lo que la IA aprendió en sus exámenes (examen.py y seguro.py)."""
    r = AQUI / f"{n}.json"; return json.loads(r.read_text()) if r.exists() else None

def pagina():
    """Pone los futuros del día en la página ya publicada, sin repetir todo el análisis."""
    h = (AQUI / "index.html").read_text(); i = h.index("const D=") + 8; D, _ = json.JSONDecoder().raw_decode(h[i:]); D["fu"] = json.loads((AQUI / "futuros.json").read_text()); colorea(D["emp"]); D["ex"], D["seg"] = examen(), examen("seguro")
    (AQUI / "index.html").write_text((AQUI / "plantilla.html").read_text().replace("/*DATOS*/null", json.dumps(D, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c"))); print("página al día con futuros del", D["fu"]["f"])

def linea(x):
    """Recorrido de un año en unos 52 puntos de 0 a 99, con su mínimo y máximo: basta para dibujarlo y pesa poco."""
    x = x.dropna().iloc[-253:]; mn, mx = float(x.min()), float(x.max()); y = x.iloc[::-5].iloc[::-1]
    return [mn, mx, [int(round((v - mn) / (mx - mn or 1) * 99)) for v in y]]

BOLSAS = {"NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NYQ": "NYSE", "PCX": "AMEX", "ASE": "AMEX", "BTS": "CBOE"}   # nombres que usa TradingView
def mas(r, precios):
    """Datos extra para la ficha."""
    d = r["det"] if isinstance(r.get("det"), dict) else {}; an = r["anual"] if isinstance(r.get("anual"), list) else []; fx = r.fxr if r.fxr == r.fxr else None
    div = -(d.get("div") or 0) * (fx or np.nan) / r.marketCap if r.marketCap > 0 else np.nan
    return {"b": BOLSAS.get(r.get("exchange")), "hi": linea(precios[r.simbolo]), "mc": r.marketCap, "dv": div, "mg": r.profitMargins, "de": r.debtToEquity if r.sector != "Finanzas" else None, "rg": r.revenueGrowth,
      "an": [[int(x[0]), x[1]] for x in an[-4:]], "fm": r.financialCurrency if isinstance(r.financialCurrency, str) else None, "ve": d.get("ven")}

# Nombres abreviados en los informes de la SEC que no calzan solos con su símbolo
ABREV = {"Bank Of Amer": "BAC", "Occidental Pete": "OXY", "Seagate": "STX", "Taiwan Semiconductor": "TSM", "Elevance": "ELV", "Union Pac": "UNP", "Ge Aerospace": "GE", "Canadian Natl": "CNI", "Martin Marietta": "MLM",
 "Vulcan": "VMC", "Mastercard": "MA", "Veeva": "VEEV", "Texas Instrs": "TXN", "Crh ": "CRH", "Capital One": "COF", "Live Nation": "LYV", "Kkr": "KKR", "Oreilly": "ORLY"}
def diez(t, votos, barata, sec, n=10, tope=2):
    """Las 10 del portafolio: más maestros primero; si empatan, la más barata; máximo 2 por sector. La usan la prueba y la app."""
    o, c = [], {}
    for v, b, x, s in sorted(zip(votos, barata, t, sec), key=lambda z: (-z[0], -(z[1] if z[1] == z[1] else -9), z[2])):
        if v >= 2 and c.get(s, 0) < tope and len(o) < n: o.append(x); c[s] = c.get(s, 0) + 1
    return o


def portafolio(emp, t, ruta, hoy):
    """La lista de 10 se renueva una vez al mes, para que no cambie cada día. [símbolos, fecha en que se armó]"""
    g = json.loads(ruta.read_text()) if ruta.exists() else {}
    if g.get("mes") != hoy[:7]:
        iO = [m["id"] for m in MAESTROS].index("oneil"); E = [e for e in emp if e["p"] == "Estados Unidos" and e.get("pr")]
        v = [sum(not set(x) & {"0", "-"} for i, x in enumerate(e["co"]) if i != iO) for e in E]
        l = diez([e["s"] for e in E], v, [float(t.at[e["s"], "normal"] / t.at[e["s"], "marketCap"]) if e["s"] in t.index else float("nan") for e in E], [e["sec"] for e in E])
        if len(l) >= 8 or not g:
            viejas = g.get("hist") or ([{"f": g["f"], "l": g["l"]}] if g.get("l") else [])   # memoria: las listas anteriores no se borran
            g = {"mes": hoy[:7], "f": hoy, "l": l, "hist": viejas + [{"f": hoy, "l": l}]}; ruta.write_text(json.dumps(g))
    return {"l": [s for s in g["l"] if any(e["s"] == s for e in emp)], "f": g["f"], "hist": g.get("hist") or [{"f": g["f"], "l": g["l"]}]}

def compras(emp, ruta):
    """Compras de directivos por empresa: [personas distintas, dólares en total, las 4 más grandes]. Bajo 10.000 dólares no cuenta."""
    c = json.loads(ruta.read_text())["c"] if ruta.exists() else {}
    for e in emp:
        l = [x for x in c.get(e["s"], []) if x[3] >= 10000] if e["p"] == "Estados Unidos" else []
        vis = {}   # la misma compra informada por dos personas se cuenta una vez
        for x in l: vis.setdefault((x[0], x[3], x[4]), x[1])
        l = [x for x in l if vis[(x[0], x[3], x[4])] == x[1]]
        e["di"] = [len({x[1] for x in l}), sum(x[3] for x in l), sorted(l, key=lambda x: -x[3])[:4]] if l else None

def carteras(gr, emp):
    """Lo que declararon los grandes: sus 10 mayores posiciones, y en cada empresa quién la tiene entre las 25 mayores."""
    hay = {e["s"]: e for e in emp}; o = []
    for e in emp: e["ti"] = []
    for i, g in enumerate(gr or []):
        l = []
        for n, v, t in g["top"]:
            t = next((x for k, x in ABREV.items() if n.startswith(k)), t); t = {"GOOG": "GOOGL", "FOX": "FOXA", "NWS": "NWSA"}.get(t, t)
            if t in hay: hay[t]["ti"].append([i, v])
            l.append([hay[t]["n"] if t in hay else n, v, t if t in hay else None])
        o.append({"q": g["q"], "f": g["f"], "n": g["n"], "top": l[:10]})
    return o

def limpio(o):
    if isinstance(o, dict): return {k: limpio(v) for k, v in o.items()}
    if isinstance(o, list): return [limpio(v) for v in o]
    if isinstance(o, (float, np.floating)): return round(float(o), 4) if np.isfinite(o) else None
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    return o

def main():
    ej = "--ejemplo" in sys.argv
    f, precios = datos_ejemplo() if ej else datos_reales()
    con = sum(s in precios and precios[s].notna().any() for s in f.simbolo)
    t = puntuar(f, precios); ok = int(t.puntaje.notna().sum())
    print(f"{len(t)} empresas, {con} con precio, {ok} con puntaje")
    if ok < len(t) * .5 or "SPY" not in precios or precios["SPY"].dropna().empty:
        sys.exit("Llegaron muy pocos datos: no se publica nada y queda el análisis anterior.")
    hoy = str(precios["SPY"].dropna().index[-1].date())
    if not ej and (AQUI / "cartera.json").exists():   # a veces la fuente pierde por un rato el último cierre: no se publica nada más viejo que lo que ya está
        ya = max((x["f"] for x in json.loads((AQUI / "cartera.json").read_text())["hist"]), default="")
        if hoy < ya: print("datos más viejos que los publicados:", hoy, "<", ya); return
    c = cartera(t, precios, AQUI / ("cartera_ejemplo.json" if ej else "cartera.json"), hoy)
    # Termómetro de Faber: índice frente a su promedio de 10 cierres mensuales
    mes = precios["SPY"].dropna().resample("ME").last(); ter = mes.iloc[-1] / mes.iloc[-10:].mean() - 1 if len(mes) >= 10 else None
    emp = [{"s": r.simbolo, "n": r.nombre, "p": r.pais, "sec": r.sector, "x": r.puntaje, "k": [r[k] for k in PESOS],
      "pr": r.precio, "m": r.currency, "pe": r.pe, "roe": r.roe, "cr": r.crec, "fs": r.fscore if r.sector != "Finanzas" else None, "a": r.r12m, "t": r.r3m, "lu": r.lugar, "ok": razones(r), "ojo": riesgos(r), **dict(zip(("z", "c"), semaforo(r, ter))), **mas(r, precios)}
      for _, r in t[t.puntaje.notna()].iterrows()]
    P = precios.ffill()
    mer = [{"n": n, "a": cambio(P[s], 12), "t": cambio(P[s], 3), "c": P[s].dropna().iloc[-1] / P[s].dropna().iloc[-252:].max() - 1}
           for s, n in MERCADOS.items() if s in P and P[s].notna().sum() > 252]
    co, va = consejo(t, ter)
    for e in emp:
        e["co"], e["va"] = co[e["s"]], va.get(e["s"]); e["ap"] = sum("0" not in x and "-" not in x for x in e["co"])
    colorea(emp)
    if not ej:
        vistas = [e for e in emp if e["p"] == "Estados Unidos"][:20] + [e for e in emp if e["p"] != "Estados Unidos"][:10]
        vistas += [e for e in emp if e["z"] == "v" and e not in vistas]
        for e in vistas: e["nt"] = noticias(e["n"]); time.sleep(1)
    sen = registrar(emp, precios, AQUI / ("senales_ejemplo.json" if ej else "senales.json"), hoy)
    hi = json.loads((AQUI / "historia.json").read_text()) if (AQUI / "historia.json").exists() else {}
    try: fo = fondos(precios.rename(columns={"SPY": "IVV"}) if ej else None)
    except Exception as x: print("sin fondos", type(x).__name__, x); fo = []
    rg = json.loads((AQUI / "reglas.json").read_text()) if (AQUI / "reglas.json").exists() else None
    # Cierres del S&P 500 (con dividendos) para comparar las compras propias de cada visitante
    ivv = precios["SPY"].dropna().iloc[-500:]; ivv = [[str(i.date()), round(float(v), 2)] for i, v in ivv.items()]
    compras(emp, AQUI / "directivos.json")
    pl = portafolio(emp, t, AQUI / ("plan_ejemplo.json" if ej else "plan.json"), hoy)
    def desde_(s, f):   # cambio con dividendos desde el cierre de esa fecha
        q = P[s].dropna() if s in P else []; q = q[q.index >= f] if len(q) else q; return float(q.iloc[-1] / q.iloc[0] - 1) if len(q) else None
    for x in pl["hist"]:
        v = [y for y in (desde_(s, x["f"]) for s in x["l"]) if y is not None]; x["r"], x["i"], x["n"] = float(np.mean(v)) if v else None, desde_("SPY", x["f"]), len(v)
    for x in hi.get("pru") or []:
        for k in ("azar", "cur", "l"): x.get("co", {}).get("diez", {}).pop(k, None)
    fu = json.loads((AQUI / "futuros.json").read_text()) if (AQUI / "futuros.json").exists() else None
    ev = {} if ej else eventos([e["s"] for e in emp] + list(FONDOS) + [x["fd"] for x in (fu or {}).get("m", []) if not x["fd"].endswith("=F")], AQUI / "eventos.json")
    d = limpio({"ex": examen(), "seg": examen("seguro"), "ev": ev, "mez": getattr(fondos, "mez", None), "rep": hi.get("rep"), "fu": fu, "plan": pl, "gr": carteras(hi.get("gr"), emp), "ivv": ivv, "rg": rg, "gv": grupo_verde(emp, precios), "maes": MAESTROS, "fo": fo, "pru": hi.get("pru") if HISTORIA_REVISADA else None, "bk": hi.get("bk") or json.loads((AQUI / "berkshire.json").read_text()), "sen": sen, "ter": ter, "fecha": hoy, "ejemplo": ej, "revisadas": len(t), "emp": emp, "mer": mer,
      "car": {"inicio": c["inicio"], "hist": c["hist"], "pos": list(c["pos"])}})
    js = json.dumps(d, ensure_ascii=False, allow_nan=False)
    sal = AQUI / ("ejemplo.html" if ej else "index.html")
    sal.write_text((AQUI / "plantilla.html").read_text().replace("/*DATOS*/null", js.replace("<", "\\u003c")))
    if not ej: (AQUI / "datos.json").write_text(js)

if __name__ == "__main__": pagina() if "--pagina" in sys.argv else main()
