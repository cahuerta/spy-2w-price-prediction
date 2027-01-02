#!/usr/bin/env python3
"""
validar_red.py - ¿Una red neuronal gana dinero de verdad con acciones de EE.UU.?

Horizonte: 1 a 5 días (24 horas a 1 semana). Barras diarias de Alpaca (feed IEX, gratis).

Qué hace, todo en este archivo:
  1. Descarga ~8 años de barras diarias de todo el S&P 500 (lista actual de Wikipedia; si falla,
     ~100 acciones líquidas) + SPY + variables de contexto (volatilidad VIXY, tasas TLT/IEF/SHY,
     dólar UUP, oro, petróleo y los 11 ETF de sectores), todo del mismo feed gratis de Alpaca.
  2. Una red neuronal pequeña predice, para 1, 3 y 5 días, qué acciones rendirán más o menos
     que las demás (retorno contra SPY, ordenado cada día entre todas las acciones; no intenta
     adivinar hacia dónde va el mercado). Se promedian varias redes (semillas). Hay dos formas de tratar los números (opción --modelo):
       - fila:   una GRU lee las últimas 60 barras de cada acción por separado (SPY solo
                 como contexto).
       - bloque: la red recibe el bloque completo (60 días x ~100 acciones x características).
                 Una GRU lee cada acción y luego una capa de atención deja que cada acción
                 mire a todas las demás antes de dar su puntaje.
  3. Valida con walk-forward: entrena en el pasado, prueba en meses que la red nunca vio,
     con un hueco (embargo) entre ambos para que no se filtre información del futuro.
  4. Simula operar esas predicciones DESCONTANDO costos (spread/slippage y costo de pedir
     prestadas acciones para vender en corto).
  5. Compara dos formas de operar: solo compras (top K) y compras + ventas en corto.
  6. Entrega un veredicto contra la vara acordada: ganancia neta positiva en la mayoría de
     los períodos de prueba y mejor Sharpe que comprar SPY.

Cómo operar la señal (simulación):
  - Al cierre del día t se calcula la predicción. Se entra al día siguiente a la apertura (t+1)
    y se sale h días después, también a la apertura. Cada día se abre una nueva "tanda" con
    1/h del capital, así que siempre hay h tandas activas.

Uso:
    pip install torch alpaca-py pandas numpy
    export ALPACA_API_KEY=...  ALPACA_SECRET_KEY=...
    python validar_red.py                  # S&P 500 con Alpaca (IEX gratis), red en bloque
    python validar_red.py --universo top100  # solo las ~100 acciones líquidas (más rápido)
    python validar_red.py --modelo ambos   # también la red "fila" (o: fila, bloque)
    python validar_red.py --demo ruido     # prueba: datos SIN señal (no debe ganar)
    python validar_red.py --demo senal     # prueba: señal débil dentro de cada acción
    python validar_red.py --demo cruzada   # prueba: señal que solo se ve mirando varias acciones
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# PARÁMETROS (se pueden cambiar por línea de comandos cuando corresponde)
# ----------------------------------------------------------------------------
HORIZONTES = (1, 3, 5, 21, 63)  # días de tenencia: de 24 horas a ~3 meses (se cambia con --horizontes)
LOOKBACK = 60               # barras diarias que mira la red
TRAIN_DAYS = 504            # ~2 años para entrenar en cada tramo
TEST_DAYS = 126             # ~6 meses de prueba por tramo
VAL_FRAC = 0.2              # parte final del entrenamiento usada para parar a tiempo
WARMUP = 20                 # días iniciales sin features completas
BATCH = 512
LR = 2e-3
PACIENCIA = 3

UNIVERSO = list(dict.fromkeys([
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "JPM", "V",
    "MA", "UNH", "XOM", "LLY", "WMT", "JNJ", "PG", "HD", "COST", "ORCL",
    "NFLX", "BAC", "ABBV", "CRM", "CVX", "KO", "AMD", "MRK", "PEP", "TMO",
    "ADBE", "WFC", "LIN", "CSCO", "ACN", "MCD", "ABT", "TXN", "DHR", "QCOM",
    "GE", "IBM", "CAT", "AMGN", "INTU", "VZ", "PM", "NOW", "ISRG", "DIS",
    "NEE", "UBER", "GS", "SPGI", "RTX", "PFE", "HON", "UNP", "LOW", "AMAT",
    "BKNG", "T", "CMCSA", "AXP", "BLK", "MS", "ETN", "PGR", "TJX", "SYK",
    "LMT", "COP", "VRTX", "C", "BSX", "SCHW", "ADP", "MDT", "PANW", "MU",
    "ADI", "GILD", "CB", "MMC", "PLD", "LRCX", "KLAC", "SBUX", "DE", "BMY",
    "ANET", "MO", "SO", "INTC", "CME", "UPS", "ICE", "NKE", "SHW", "DUK",
    "TMUS", "APH", "WM", "CVS", "MDLZ",
]))
BENCH = "SPY"
# Variables de contexto (mismo feed de Alpaca, sin otra llave). VIXY = volatilidad esperada (VIX).
CONTEXTO = ["VIXY", "TLT", "IEF", "SHY", "UUP", "GLD", "USO",
            "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU", "XLRE", "XLC"]
CREDITO = ["HYG", "LQD"]     # bonos de empresas riesgosas y de empresas sólidas (solo para la salud del mercado)
SPY_C = None                # [días] cierre de SPY (para medir caídas y rebotes)
SPY_FECHAS = None           # fechas de SPY_C
CAUSAS = False              # red de causas de caída (causas_caida.py): qué inició la caída → cuánto dura y baja
REFUGIO = None              # red de refugios: aprende solo de los días en que cae SPY ("spy") o tecnología ("tec")
SEEDS_REFUGIO = 2           # redes de refugio por tramo (aprenden con menos días: los de caída)
TRAMOS = None               # (desde, hasta): entrenar solo esos tramos, para repartir en varios trabajos (--tramos 1-5)
OBJ_CONTINUA = "rico"       # objetivo de la red continua: "rico" (el mejor inversionista) o "spy" (ganarle a diario)
HISTORICO = False           # sumar las que salieron del S&P 500 (quebraron, fueron compradas o bajaron) (--historico)
DISPONIBLE = None           # [días, acciones] la acción existía ese día (tenía precio propio)
ESTADO_RED = None           # estado de la red continua al terminar (para que siga viviendo al día siguiente)
CONTINUA = False            # una sola red que nace una vez y aprende día a día (--continua)
MODO_CONTINUA = "normal"    # para buscar qué falla: normal / sin-jardinera (aprende a diario, sin podar ni crecer) /
                            # congelada (solo aprende al nacer: muestra si aprender cada día ayuda o daña)
NEURONAS = 32               # tamaño de la red (neuronas por capa); --neuronas para darle más
RED_DECIDE = False          # una sola red decide todo cada día: qué acciones, cuánto en cada una y cuánto en SPY;
                            # sin filtros ni números fijos; su nota: ganarle a SPY cada día, con comisiones (--red-decide)
REBOTE_REAL = False         # rebotes con listado propio: empresas de calidad bajo su promedio de 200 días (--rebote-real)
TENDENCIA = None            # [días, acciones] precio sobre su promedio de 200 días
XLK_FWD = None              # [días, horizontes] retorno futuro de tecnología (XLK), para la red de refugios
SALUD = False               # red de salud del mercado: amplitud, miedo y crédito deciden cuánto invertir (--salud)
SECTOR_ETF = {
    "Information Technology": "XLK", "Financials": "XLF", "Energy": "XLE", "Health Care": "XLV",
    "Consumer Discretionary": "XLY", "Consumer Staples": "XLP", "Industrials": "XLI",
    "Materials": "XLB", "Utilities": "XLU", "Real Estate": "XLRE", "Communication Services": "XLC",
}
SECTOR_DE = {}              # símbolo -> ETF de su sector (se llena al cargar el S&P 500)
OFFS = np.arange(-LOOKBACK + 1, 1)
NF_PRECIO = None            # cuántas columnas de F son de precio/relaciones/contexto (el resto: fundamentales)
GRUPOS = {}                 # filosofía -> columnas de F que lee (se llena en construir)
GATES_LOG = []              # peso que la red le da a cada filosofía (se llena al predecir)
CALIDAD = None              # [días, acciones] carril calidad (filosofías + Piotroski)
CRECIMIENTO = None          # [días, acciones] carril crecimiento (emergentes que crecen rápido)
AL_DIA = None               # [días, acciones] tiene informe a la SEC de los últimos ~13 meses
PRECIO_OK = None            # [días, acciones] precio de al menos 5 USD
FILTRO = None               # [días, acciones] pasa TODOS los filtros (lo que puede elegir la red)
EXPO = None                 # [días] cuánto invertir según el filtro de mercado (1 = todo, 0.25 = poco)
TICKERS_ACT, FECHAS_ACT = [], []   # acciones y días de esta corrida (para guardar/combinar predicciones)
MADURAR = False             # la red madura tramo a tramo en vez de nacer de nuevo (--madurar)
RED_PREVIA = {}
GRAFO = False               # mapa de conexiones entre acciones dentro de la red (--grafo)
SOBRE_SPY = False           # las redes aprenden a estar SIEMPRE sobre SPY: castigan los días bajo SPY (--sobre-spy)
ALERTAS = False             # capa de alertas (Munger invertido: señales de que una empresa se rompe) (--alertas)
PELIGRO = None              # [días, acciones] puntaje de peligro (0 = segura, 1 = la más peligrosa)
FEED = "iex"                # fuente de precios de Alpaca: iex (gratis, ~8 años) o sip (todas las bolsas)
MACRO = "no"                # sociología económica: "no", "mercado" (red que predice SPY) o "todo" (+ filosofía)
XMKT = None                 # [días, variables] economía y mercado, iguales para todas las acciones
EXPO_RED = None             # [días] cuánto invertir según la red que predice SPY (solo en los tramos de prueba)
PRED_RED = {}               # predicciones de la red grande por horizonte (para la tabla de mismos días)
PRED_CAL = {}               # red del carril calidad
PRED_CRE = {}               # red del carril crecimiento
PRED_REF = {}               # red de refugios (acciones que suben, o caen menos, cuando el mercado baja)
CARRIL_P = {}               # predicciones completas por carril ("cal", "cre")
CARRILES_OFF = False        # --sin-carriles
SPY_FWD = None              # [días, horizontes] retorno futuro de SPY (para el objetivo 'alfa')
BETA_T = None               # [días, acciones] beta de cada acción con datos hasta ese día
DEMO_Q = {}                 # calidad inventada de cada acción en los datos de prueba


# ----------------------------------------------------------------------------
# DATOS
# ----------------------------------------------------------------------------
PAGINAS = {
    "S&P 500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
    "S&P 400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
    "S&P 600": "https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
    "Nasdaq-100": "https://en.wikipedia.org/wiki/Nasdaq-100",
}


def leer_indice(nombre):
    """Lee de Wikipedia los símbolos (y su sector) de un índice."""
    import io
    import requests
    r = requests.get(PAGINAS[nombre], headers={"User-Agent": "validar_red/1.0"}, timeout=30)
    r.raise_for_status()
    for t in pd.read_html(io.StringIO(r.text)):
        col = next((c for c in t.columns if str(c).strip() in ("Symbol", "Ticker")), None)
        if col is None or len(t) < 50:
            continue
        syms = [str(x).strip().replace("-", ".") for x in t[col]]
        sec = next((c for c in t.columns if "GICS Sector" in str(c) or str(c).strip() == "Sector"), None)
        if sec is not None:
            for sym, se in zip(syms, t[sec]):
                if se in SECTOR_ETF and sym not in SECTOR_DE:
                    SECTOR_DE[sym] = SECTOR_ETF[se]
        return syms
    raise ValueError("no encontré la tabla de símbolos")


def obtener_universo(modo):
    """sp1500: S&P 500 + S&P 400 + S&P 600 + Nasdaq-100 (las extranjeras quedan fuera solas, porque
    no entregan informes 10-K/10-Q a la SEC y no pasan los filtros). sp500: solo el S&P 500."""
    if modo == "top100":
        return list(UNIVERSO)
    if modo == "sp1500":
        todos = []
        for nombre in PAGINAS:
            try:
                syms = leer_indice(nombre)
                print(f"{nombre} cargado de Wikipedia: {len(syms)} símbolos.")
                todos += syms
            except Exception as e:  # noqa: BLE001
                print(f"No pude leer {nombre} ({e}).")
        if todos:
            todos = list(dict.fromkeys(todos))
            print(f"Universo: {len(todos)} empresas en total.")
            return todos
        print("No pude leer ningún índice; uso la lista corta.")
        return list(UNIVERSO)
    try:
        import io
        import requests
        r = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
                         headers={"User-Agent": "validar_red/1.0"}, timeout=30)
        r.raise_for_status()
        t = pd.read_html(io.StringIO(r.text))[0]
        syms = [str(x).strip().replace("-", ".") for x in t["Symbol"]]
        for sym, sec in zip(syms, t["GICS Sector"]):
            if sec in SECTOR_ETF:
                SECTOR_DE[sym] = SECTOR_ETF[sec]
        print(f"S&P 500 cargado de Wikipedia: {len(syms)} símbolos.")
        return list(dict.fromkeys(syms))
    except Exception as e:  # noqa: BLE001
        print(f"No pude leer la lista del S&P 500 ({e}); uso la lista corta de ~100 acciones.")
        return list(UNIVERSO)


def descargar_alpaca(years, cache, refrescar, tickers, raw=False):
    if os.path.exists(cache) and not refrescar:
        print(f"Usando datos guardados en {cache} (usa --refresh para volver a descargar)")
        return pd.read_csv(cache)

    key = os.getenv("ALPACA_API_KEY")
    secret = os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        sys.exit("Faltan ALPACA_API_KEY y ALPACA_SECRET_KEY en el entorno.")

    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    cli = StockHistoricalDataClient(key, secret)
    fin = datetime.now(timezone.utc) - timedelta(days=1)
    ini = fin - timedelta(days=int(365.25 * years) + 10)
    todos = list(dict.fromkeys(tickers if raw else tickers + [BENCH] + CONTEXTO + (CREDITO if SALUD else [])))
    print(f"Descargando {len(todos)} símbolos desde Alpaca (feed {FEED.upper()})...", flush=True)
    partes = []
    for i in range(0, len(todos), 100):
        lote_s = todos[i:i + 100]
        for intento in range(3):
            try:
                req = StockBarsRequest(symbol_or_symbols=lote_s, timeframe=TimeFrame.Day,
                                       start=ini, end=fin, adjustment=Adjustment.RAW if raw else Adjustment.ALL,
                                       feed=DataFeed.SIP if FEED == "sip" else DataFeed.IEX)
                d = cli.get_stock_bars(req).df.reset_index()
                partes.append(d)
                break
            except Exception as e:  # noqa: BLE001
                print(f"  lote {i // 100 + 1}: error ({e}); reintento {intento + 1}/3", flush=True)
                time.sleep(5 * (intento + 1))
        print(f"  {min(i + 100, len(todos))}/{len(todos)}", flush=True)
    if not partes:
        sys.exit("No se pudo descargar ningún dato de Alpaca.")
    df = pd.concat(partes, ignore_index=True)
    df.to_csv(cache, index=False)
    return df


def a_paneles(df):
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"], utc=True)
    df["fecha"] = ts.dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    return {
        c: df.pivot_table(index="fecha", columns="symbol", values=c, aggfunc="last").sort_index()
        for c in ("open", "high", "low", "close", "volume")
    }


def datos_demo(modo, seed=0):
    """Datos inventados. 'ruido': sin ninguna señal. 'senal': persistencia débil dentro de cada
    acción (corr ~0.06). 'cruzada': las 90 acciones "seguidoras" repiten con un día de retraso
    el movimiento promedio de 10 "líderes"; solo se ve mirando varias acciones a la vez."""
    rng = np.random.default_rng(seed)
    T, N = 1260, 100
    mkt = rng.normal(0.0004, 0.010, T)
    beta = rng.uniform(0.7, 1.3, N)
    idio = rng.normal(0.0, 0.015, (T, N))
    if modo == "calidad":    # las acciones de "buena calidad" suben algo más, de a poco
        q = rng.normal(0.0, 1.0, N)
        idio += 0.0003 * q[None, :]
        DEMO_Q["q"] = q
    if modo == "senal":
        for t in range(1, T):
            idio[t] += 0.06 * idio[t - 1]
    if modo == "cruzada":
        lider = idio[:, :10].mean(axis=1)
        for t in range(1, T):
            idio[t, 10:] += 0.25 * lider[t - 1]
    ret = beta[None, :] * mkt[:, None] + idio
    close = 100 * np.exp(np.cumsum(ret, axis=0))
    spy_c = 100 * np.exp(np.cumsum(mkt))
    ctx_n = ["VIXY", "TLT", "XLK"]
    ctx_c = np.column_stack([100 * np.exp(np.cumsum(rng.normal(0, 0.01, T) + k * mkt)) for k in (-3, 0.2, 1.0)])
    close = np.column_stack([close, spy_c, ctx_c])
    prev = np.vstack([close[:1], close[:-1]])
    open_ = prev * np.exp(rng.normal(0, 0.003, close.shape))
    high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, 0.004, close.shape)))
    low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, 0.004, close.shape)))
    vol = np.exp(rng.normal(15, 0.4, close.shape))
    cols = [f"T{i:03d}" for i in range(N)] + [BENCH] + ctx_n
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=T)
    mk = lambda a: pd.DataFrame(a, index=idx, columns=cols)
    SECTOR_DE.clear()
    for i in range(0, N, 3):
        SECTOR_DE[f"T{i:03d}"] = "XLK"
    return {"open": mk(open_), "high": mk(high), "low": mk(low), "close": mk(close), "volume": mk(vol)}


def salidas_sp500(years, archivo="datos/sp500_intervalos.csv"):
    """Acciones que salieron del S&P 500 en los últimos 'years' años (quebraron, fueron compradas o bajaron)."""
    try:
        d = pd.read_csv(archivo)
    except Exception as e:  # noqa: BLE001
        print("  no pude leer el histórico del S&P 500:", e)
        return []
    desde = pd.Timestamp(datetime.now() - timedelta(days=365 * years))
    fin = pd.to_datetime(d["end_date"], errors="coerce")
    return sorted(set(d.loc[fin >= desde, "ticker"].astype(str).str.replace(".", "-", regex=False)))


def miembro_sp500(tickers, fechas, archivo="datos/sp500_intervalos.csv"):
    """[días, acciones]: True si ese día la acción podía comprarse. Las que salieron del S&P 500 solo mientras
    estaban dentro; las demás (las que siguen o las del S&P 400/600) siempre."""
    M = np.ones((len(fechas), len(tickers)), dtype=bool)
    try:
        d = pd.read_csv(archivo)
    except Exception:  # noqa: BLE001
        return M
    d["ticker"] = d["ticker"].astype(str).str.replace(".", "-", regex=False)
    ix = pd.DatetimeIndex(fechas)
    ix = ix.tz_localize(None) if ix.tz is not None else ix
    pos = {t: j for j, t in enumerate(tickers)}
    for t, g in d.groupby("ticker"):
        if t not in pos or g["end_date"].isna().any():
            continue                                   # sigue en el índice: siempre se puede comprar
        dentro = np.zeros(len(ix), dtype=bool)
        for _, r in g.iterrows():
            a = pd.Timestamp(r["start_date"]); b = pd.Timestamp(r["end_date"])
            dentro |= (ix >= a) & (ix <= b)
        M[:, pos[t]] = dentro
    return M


def limpiar(p):
    cal = p["close"][BENCH].dropna().index
    for k in p:
        p[k] = p[k].reindex(cal)
    for k in ("open", "high", "low", "close"):
        p[k] = p[k].ffill(limit=3)
    p["volume"] = p["volume"].fillna(0.0)
    cols = [c for c in p["close"].columns if c != BENCH and c not in CONTEXTO and c not in CREDITO]
    global DISPONIBLE
    if HISTORICO:
        # las que no existieron todo el período (salieron o entraron a la bolsa) se quedan si tienen 2 años de datos;
        # los días sin precio quedan marcados como no disponibles (nunca se compran) y con precio plano
        hay = p["close"][cols].notna()
        malos = [c for c in cols if hay[c].sum() < 504]
        buenos = [c for c in cols if c not in malos]
        DISPONIBLE = hay[buenos].values
        for k in ("open", "high", "low", "close"):
            p[k][buenos] = p[k][buenos].ffill().bfill()
    else:
        malos = [c for c in cols if any(p[k][c].isna().any() for k in ("open", "high", "low", "close"))]
        buenos = [c for c in cols if c not in malos]
    if malos:
        print(f"Descartados por datos incompletos ({len(malos)}): {', '.join(malos)}")
    if len(buenos) < 30:
        sys.exit("Quedaron muy pocas acciones con datos completos; no se puede validar.")
    return p, buenos


def filtrar_liquidas(p, tickers, n, precio_min=10.0):
    """Criterio más estricto que el del S&P 500: se quedan solo las N acciones más líquidas
    (valor transado diario promedio) y con precio de al menos 10 dólares. La elección usa SOLO la
    primera ventana de entrenamiento, así ninguna decisión mira el futuro de los períodos de
    prueba (elegir 'las que mejor rindieron' hasta hoy daría un resultado falso)."""
    if n <= 0 or n >= len(tickers):
        return tickers
    fin = LOOKBACK + WARMUP + TRAIN_DAYS
    c = p["close"][tickers].iloc[:fin]
    v = p["volume"][tickers].iloc[:fin]
    liq = (c * v).mean()
    ok = liq[c.median() >= precio_min].sort_values(ascending=False)
    elegidas = list(ok.index[:n])
    print(f"Filtro de liquidez: de {len(tickers)} acciones quedan las {len(elegidas)} más líquidas "
          f"(precio ≥ {precio_min:g} USD), elegidas con datos de {c.index[0].date()} a {c.index[-1].date()}.")
    return elegidas


def relaciones(rex, tickers, W=60, k=5, WL=250):
    """Variables de RELACIÓN entre acciones. Todo se calcula día a día con datos hasta ese día.
    rex: retornos diarios de cada acción contra SPY, forma [días, acciones].
      - vecinos: las k acciones que más se mueven igual que ella en los últimos W días. Se mide
        cómo les fue hoy y en 5 días, y si ella va atrasada o adelantada respecto de ellas.
      - líderes: las k acciones cuyo movimiento de AYER mejor anticipó el movimiento de HOY de
        ella (correlación con un día de rezago). Se mide cómo les fue hoy.
      - pares del sector: promedio de las demás acciones de su mismo sector.
      - estado del mercado: correlación promedio entre acciones y dispersión del día."""
    T, N = rex.shape
    k = max(1, min(k, N - 1))
    cs = np.cumsum(rex, axis=0)
    m5 = cs.copy()
    m5[5:] = cs[5:] - cs[:-5]
    nb1, nb5, ld1 = (np.zeros((T, N)) for _ in range(3))
    corr_prom = np.zeros(T)

    def zs(X):
        return (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)

    for t in range(W, T):
        Z = zs(rex[t - W + 1:t + 1])                    # ventana que termina hoy
        C = Z.T @ Z / W                                 # quién se mueve como quién
        np.fill_diagonal(C, -9.0)
        corr_prom[t] = (C.sum() + 9.0 * N) / (N * (N - 1))
        nb = np.argpartition(-C, k - 1, axis=1)[:, :k]
        nb1[t] = rex[t][nb].mean(axis=1)
        nb5[t] = m5[t][nb].mean(axis=1)
        if t < WL:
            continue
        # quién de ayer anticipa a quién de hoy; ventana larga porque la relación es muy débil
        # y con pocos días se confunde con ruido
        L = zs(rex[t - WL + 1:t + 1]).T @ zs(rex[t - WL:t]) / WL
        np.fill_diagonal(L, -9.0)
        ld = np.argpartition(-L, k - 1, axis=1)[:, :k]
        ld1[t] = rex[t][ld].mean(axis=1)

    sec1, sec5 = np.zeros((T, N)), np.zeros((T, N))
    grupos = {}
    for j, tk in enumerate(tickers):
        grupos.setdefault(SECTOR_DE.get(tk), []).append(j)
    for g, idx in grupos.items():
        if g is None or len(idx) < 2:
            continue
        for src, dst in ((rex, sec1), (m5, sec5)):
            s = src[:, idx].sum(axis=1, keepdims=True)
            dst[:, idx] = (s - src[:, idx]) / (len(idx) - 1)

    disp = np.repeat(rex.std(axis=1)[:, None], N, axis=1)
    cp = np.repeat(corr_prom[:, None], N, axis=1)
    return [nb1, nb5, m5 - nb5, ld1, sec1, sec5, disp, cp]


# ----------------------------------------------------------------------------
# FUNDAMENTALES (SEC EDGAR, gratis): lo que miran los inversores de largo plazo
# ----------------------------------------------------------------------------
HECHOS_FLUJO = {   # cifras de un año completo (informe 10-K)
    "ing": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
            "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet", "SalesRevenueGoodsNet"],
    "util": ["NetIncomeLoss", "ProfitLoss"],
    "op": ["OperatingIncomeLoss"],
    "fop": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
    "idi": ["ResearchAndDevelopmentExpense", "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"],
    "div": ["PaymentsOfDividendsCommonStock", "PaymentsOfDividends"],
}
HECHOS_SALDO = {   # foto del balance en una fecha
    "pat": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
    "act": ["Assets"],
    "efec": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "cxc": ["AccountsReceivableNetCurrent"],      # cuentas por cobrar (ventas "fiadas")
    "inv": ["InventoryNet"],                      # inventario
}
GRUPO_NOTICIAS = ["sent_5d", "sent_21d", "sent_cambio", "n_noticias"]

FILOSOFIAS = {     # qué cifras lee la capa de cada inversor
    "Buffett/Munger": ["roe", "margen", "solidez", "estab", "r_util", "r_caja"],
    "Graham": ["r_libro", "r_util", "solidez", "r_div"],
    "Lynch": ["crec_util", "r_util", "peg_inv", "crec_ing"],
    "Kiyosaki": ["caja_act", "r_caja", "r_div"],
    "Musk": ["crec_ing", "id_ing", "capex_ing"],
    "Eventos": ["sorpresa_util", "sorpresa_ing", "sorpresa_reciente", "compras_ejec", "n_compras_ejec"],
}
# Munger invertido ("invierte, siempre invierte"): en vez de buscar qué empresa sube, qué empresa se rompe.
# Contabilidad maquillada (Beneish, accruals de Sloan), riesgo de quiebra (Altman) y conductas de alerta.
GRUPO_ALERTAS = ["acruales", "crec_act", "emision", "altman", "cxc_ventas", "inv_ventas", "apalanc",
                 "n_ventas_ejec"]


def compactar(cf):
    """De la respuesta completa de la SEC deja solo lo que usamos: [fin del período, fecha en que
    se PUBLICÓ, valor]. Para cada período se guarda la primera publicación (sin correcciones
    posteriores), que es lo que se sabía en ese momento."""
    hechos = cf.get("facts", {})
    gaap, dei = hechos.get("us-gaap", {}), hechos.get("dei", {})

    def ttm(entradas):
        """Últimos 12 meses en cada informe (anual o trimestral): año anterior + lo que va del
        año actual - lo que iba a la misma altura del año anterior."""
        prim = {}
        for ini, fin, pub, val in sorted(entradas, key=lambda r: r[2]):
            prim.setdefault((ini, fin), (pub, val))
        filas_ = [(pd.Timestamp(a), pd.Timestamp(b), p, v) for (a, b), (p, v) in prim.items()]
        anuales = [r for r in filas_ if 330 <= (r[1] - r[0]).days <= 400]
        out = [(b.strftime("%Y-%m-%d"), p, v) for a, b, p, v in anuales]
        for a, b, p, v in filas_:
            dur = (b - a).days
            if not 80 <= dur <= 300:
                continue
            fy = [r for r in anuales if abs((a - r[1]).days - 1) <= 20]
            ant = [r for r in filas_ if abs((b - r[1]).days - 365) <= 20 and abs((r[1] - r[0]).days - dur) <= 20]
            if fy and ant:
                out.append((b.strftime("%Y-%m-%d"), max(p, fy[0][2], ant[0][2]), fy[0][3] + v - ant[0][3]))
        return out

    def filas(tag, fuente, unidades, flujo):
        res, crudo = [], []
        for u in unidades:
            for f in fuente.get(tag, {}).get("units", {}).get(u, []):
                try:
                    if flujo:
                        if f.get("form") not in ("10-K", "10-K/A", "10-Q", "10-Q/A") or "start" not in f:
                            continue
                        crudo.append((f["start"], f["end"], f["filed"], float(f["val"])))
                        continue
                    res.append((f["end"], f["filed"], float(f["val"])))
                except (KeyError, ValueError, TypeError):
                    continue
        return ttm(crudo) if flujo else res

    def combinar(tags, fuente, unidades, flujo):
        por_fin = {}
        for tag in tags:
            for fin, pub, val in sorted(filas(tag, fuente, unidades, flujo), key=lambda r: r[1]):
                por_fin.setdefault(fin, (pub, val))
        return sorted([[fin, pub, val] for fin, (pub, val) in por_fin.items()])

    out = {k: combinar(v, gaap, ("USD",), True) for k, v in HECHOS_FLUJO.items()}
    out.update({k: combinar(v, gaap, ("USD",), False) for k, v in HECHOS_SALDO.items()})
    out["acc"] = combinar(["EntityCommonStockSharesOutstanding"], dei, ("shares",), False) or \
        combinar(["CommonStockSharesOutstanding"], gaap, ("shares",), False)
    return out


def descargar_fundamentales(tickers, cache, refrescar):
    """Baja de la SEC (data.sec.gov, gratis, sin llave) las cifras de cada empresa. La SEC pide
    identificarse con un contacto (variable SEC_CONTACT) y no más de 10 consultas por segundo."""
    import json
    import requests
    datos = {}
    if os.path.exists(cache) and not refrescar:
        datos = json.load(open(cache))
        print(f"Fundamentales: usando {cache} ({len(datos)} empresas)")
    faltan = [t for t in tickers if t not in datos]
    if not faltan:
        return datos
    contacto = os.getenv("SEC_CONTACT") or "github.com/cahuerta/spy-2w-price-prediction"
    ses = requests.Session()
    ses.headers.update({"User-Agent": f"validar_red {contacto}", "Accept-Encoding": "gzip, deflate"})
    r = ses.get("https://www.sec.gov/files/company_tickers.json", timeout=60)
    r.raise_for_status()
    cik = {str(v["ticker"]).upper(): int(v["cik_str"]) for v in r.json().values()}
    print(f"Fundamentales: bajando {len(faltan)} empresas de la SEC...", flush=True)
    for i, tk in enumerate(faltan, 1):
        c = cik.get(tk.upper().replace(".", "-")) or cik.get(tk.upper())
        if c is None:
            print(f"  {tk}: no aparece en la lista de la SEC")
            continue
        for intento in range(3):
            try:
                rr = ses.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{c:010d}.json", timeout=90)
                if rr.status_code == 404:
                    break
                rr.raise_for_status()
                datos[tk] = compactar(rr.json())
                break
            except Exception as e:  # noqa: BLE001
                print(f"  {tk}: error ({e}); reintento {intento + 1}/3", flush=True)
                time.sleep(3 * (intento + 1))
        time.sleep(0.15)
        if i % 25 == 0:
            print(f"  {i}/{len(faltan)}", flush=True)
    json.dump(datos, open(cache, "w"))
    return datos


def descargar_insiders(tickers, desde, cache, refrescar):
    """Compras y ventas de directores y ejecutivos en su propia empresa (formularios 3/4/5 de la
    SEC, archivos trimestrales gratis). Devuelve una fila por transacción de compra (P) o venta (S)
    en el mercado abierto, con la fecha en que se PUBLICÓ (desde ahí se puede usar)."""
    import io
    import zipfile
    import requests
    if os.path.exists(cache) and not refrescar:
        df = pd.read_csv(cache, parse_dates=["pub"])
        print(f"Compras de ejecutivos: usando {cache} ({len(df)} transacciones)")
        return df
    contacto = os.getenv("SEC_CONTACT") or "github.com/cahuerta/spy-2w-price-prediction"
    ses = requests.Session()
    ses.headers.update({"User-Agent": f"validar_red {contacto}", "Accept-Encoding": "gzip, deflate"})
    quiero = {t.upper() for t in tickers}
    partes = []
    hoy = pd.Timestamp.today()
    print("Compras de ejecutivos (SEC, formulario 4): bajando archivos trimestrales...", flush=True)
    for anio in range(desde.year, hoy.year + 1):
        for q in range(1, 5):
            if pd.Timestamp(anio, 3 * q - 2, 1) > hoy:
                break
            url = (f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/"
                   f"{anio}q{q}_form345.zip")
            try:
                r = ses.get(url, timeout=180)
                if r.status_code != 200:
                    print(f"  {anio}q{q}: no disponible ({r.status_code})")
                    continue
                z = zipfile.ZipFile(io.BytesIO(r.content))
                nom = {n.split("/")[-1].upper(): n for n in z.namelist()}
                sub = pd.read_csv(z.open(nom["SUBMISSION.TSV"]), sep="\t", dtype=str,
                                  usecols=["ACCESSION_NUMBER", "FILING_DATE", "ISSUERTRADINGSYMBOL"])
                tr = pd.read_csv(z.open(nom["NONDERIV_TRANS.TSV"]), sep="\t", dtype=str,
                                 usecols=["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
                tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
                m = tr.merge(sub, on="ACCESSION_NUMBER")
                m["sym"] = m["ISSUERTRADINGSYMBOL"].str.upper().str.strip()
                m = m[m["sym"].isin(quiero)]
                valor = pd.to_numeric(m["TRANS_SHARES"], errors="coerce") * \
                    pd.to_numeric(m["TRANS_PRICEPERSHARE"], errors="coerce")
                partes.append(pd.DataFrame({
                    "sym": m["sym"], "acc": m["ACCESSION_NUMBER"], "codigo": m["TRANS_CODE"],
                    "pub": pd.to_datetime(m["FILING_DATE"], errors="coerce", format="mixed"),
                    "valor": valor.where(m["TRANS_CODE"] == "P", -valor)}))
                print(f"  {anio}q{q}: {len(m)} compras/ventas de estas empresas", flush=True)
            except Exception as e:  # noqa: BLE001
                print(f"  {anio}q{q}: error ({e})")
            time.sleep(0.3)
    if not partes:
        print("Compras de ejecutivos: no se pudo bajar nada; esa parte queda en neutro.")
        return None
    df = pd.concat(partes).dropna(subset=["pub", "valor"])
    df.to_csv(cache, index=False)
    return df


def descargar_noticias(tickers, desde, cache):
    """Titulares de noticias de cada acción (API de noticias de Alpaca, Benzinga) y su tono según
    FinBERT, un modelo abierto entrenado con textos financieros. A diferencia de Claude, FinBERT no
    sabe qué pasó después, así que se puede probar con el pasado sin hacer trampa.
    Guarda un archivo con lo ya calculado y en la próxima corrida solo baja lo nuevo."""
    import requests
    key, sec = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    previo = pd.DataFrame(columns=["sym", "fecha", "tono"])
    if os.path.exists(cache):
        previo = pd.read_csv(cache, parse_dates=["fecha"])
        print(f"Noticias: {len(previo)} titulares ya calculados en {cache}")
    ini = previo["fecha"].max() + pd.Timedelta(seconds=1) if len(previo) else pd.Timestamp(desde)
    fin = pd.Timestamp.now(tz="UTC").tz_localize(None)
    quiero = {t.upper() for t in tickers}
    ses = requests.Session()
    ses.headers.update({"APCA-API-KEY-ID": key or "", "APCA-API-SECRET-KEY": sec or ""})
    filas = []
    print(f"Noticias: bajando titulares desde {ini.date()}...", flush=True)
    lotes = [sorted(quiero)[i:i + 50] for i in range(0, len(quiero), 50)]
    for mes in pd.period_range(ini, fin, freq="M"):
        a, b = max(mes.start_time, ini), min(mes.end_time, fin)
        for lote in lotes:
            token = None
            for _ in range(200):
                params = {"symbols": ",".join(lote), "start": a.strftime("%Y-%m-%dT%H:%M:%SZ"),
                          "end": b.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 50, "sort": "asc"}
                if token:
                    params["page_token"] = token
                try:
                    r = ses.get("https://data.alpaca.markets/v1beta1/news", params=params, timeout=60)
                    if r.status_code == 429:
                        time.sleep(15)
                        continue
                    r.raise_for_status()
                except Exception as e:  # noqa: BLE001
                    print(f"  {mes}: error ({e})")
                    break
                js = r.json()
                for n in js.get("news", []):
                    for sym in n.get("symbols", []):
                        if sym.upper() in quiero:
                            filas.append((sym.upper(), n.get("created_at"), n.get("headline") or ""))
                token = js.get("next_page_token")
                time.sleep(0.31)                       # máximo ~200 consultas por minuto
                if not token:
                    break
        print(f"  {mes}: {len(filas)} titulares acumulados", flush=True)
    if not filas:
        return previo if len(previo) else None
    df = pd.DataFrame(filas, columns=["sym", "fecha", "titular"])
    df["fecha"] = pd.to_datetime(df["fecha"], utc=True, errors="coerce").dt.tz_localize(None)
    df = df.dropna(subset=["fecha"])

    print(f"Noticias: calculando el tono de {len(df)} titulares con FinBERT...", flush=True)
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    mod = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
    etiquetas = {v.lower(): int(k) for k, v in mod.config.id2label.items()}
    unicos = df["titular"].drop_duplicates().tolist()
    tono = {}
    with torch.no_grad():
        for i in range(0, len(unicos), 64):
            t = unicos[i:i + 64]
            enc = tok(t, padding=True, truncation=True, max_length=64, return_tensors="pt")
            pr = torch.softmax(mod(**enc).logits, dim=-1).numpy()
            for txt, p_ in zip(t, pr):
                tono[txt] = float(p_[etiquetas["positive"]] - p_[etiquetas["negative"]])
            if (i // 64) % 200 == 0:
                print(f"  {i}/{len(unicos)}", flush=True)
    df["tono"] = df["titular"].map(tono)
    df = pd.concat([previo, df[["sym", "fecha", "tono"]]], ignore_index=True)
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    df = df.dropna(subset=["fecha"])
    df.to_csv(cache, index=False)
    print(f"Noticias: hay titulares desde {df['fecha'].min().date()} hasta {df['fecha'].max().date()}.")
    return df


def serie_pit(filas, fechas):
    """Valor vigente cada día usando SOLO lo ya publicado (desde el día hábil siguiente a la
    publicación). Devuelve (valor actual, valor del período anterior)."""
    T = len(fechas)
    cur, prev = np.full(T, np.nan), np.full(T, np.nan)
    previo = np.nan
    for fin, pub, val in filas:
        i = fechas.searchsorted(pd.Timestamp(pub), side="right")
        if i >= T:
            previo = val
            continue
        prev[i:] = previo
        cur[i:] = val
        previo = val
    return cur, prev


def panel_fundamentales(datos, tickers, fechas, close_raw, insiders=None, noticias=None):
    """Arma las variables de cada filosofía, todas con datos conocidos ese día. Cada una se
    convierte en posición entre todas las acciones (de -0.5 a +0.5); sin dato = 0 (neutro)."""
    T, N = len(fechas), len(tickers)
    base = {k: np.full((T, N), np.nan) for k in
            ["ing", "ing_p", "util", "util_p", "op", "fop", "capex", "idi", "div", "pat", "act", "acc", "estab",
             "ing_ant", "util_ant", "pub_ord", "efec", "act_p", "pat_p", "acc_p", "op_p",
             "cxc", "inv", "cxc_p", "inv_p"]}
    con_datos = 0
    for j, tk in enumerate(tickers):
        d = datos.get(tk)
        if not d:
            continue
        con_datos += 1
        for k in ("ing", "util"):
            filas_k = d.get(k, [])
            base[k][:, j], _ = serie_pit(filas_k, fechas)
            por_fin = {pd.Timestamp(f[0]): f[2] for f in filas_k}
            hace_un_anio = []
            for fin, pub, _v in filas_k:
                previos = [v for ff, v in por_fin.items() if abs((pd.Timestamp(fin) - ff).days - 365) <= 20]
                if previos:
                    hace_un_anio.append((fin, pub, previos[0]))
            base[k + "_p"][:, j], _ = serie_pit(hace_un_anio, fechas)
            _, base[k + "_ant"][:, j] = serie_pit(filas_k, fechas)       # informe anterior (hace ~3 meses)
        # fecha del último informe publicado (para saber qué tan reciente es la sorpresa)
        base["pub_ord"][:, j], _ = serie_pit([(f[0], f[1], pd.Timestamp(f[1]).toordinal())
                                              for f in d.get("util", [])], fechas)
        for k in ("op", "fop", "capex", "idi", "div", "pat", "act", "acc", "efec", "cxc", "inv"):
            base[k][:, j], _ = serie_pit(d.get(k, []), fechas)
        for k in ("act", "pat", "acc", "op", "cxc", "inv"):   # el mismo dato hace un año (Piotroski, alertas)
            filas_k = d.get(k, [])
            por_fin = {pd.Timestamp(f[0]): f[2] for f in filas_k}
            atras = []
            for fin, pub, _v in filas_k:
                prev = [v for ff, v in por_fin.items() if abs((pd.Timestamp(fin) - ff).days - 365) <= 30]
                if prev:
                    atras.append((fin, pub, prev[0]))
            base[k + "_p"][:, j], _ = serie_pit(atras, fechas)
        act_fin = {f[0]: f[2] for f in d.get("act", [])}
        roa = [(f[0], f[1], f[2] / act_fin[f[0]]) for f in d.get("util", []) if act_fin.get(f[0])]
        est = [(roa[i][0], roa[i][1], float(np.std([x[2] for x in roa[max(0, i - 4):i + 1]])))
               for i in range(len(roa)) if i >= 2]
        base["estab"][:, j], _ = serie_pit(est, fechas)
    print(f"Fundamentales: {con_datos} de {N} acciones con datos de la SEC.")

    with np.errstate(all="ignore"):
        cr = close_raw.reindex(index=fechas, columns=tickers).ffill().values   # si falta alguna, queda vacía
        mcap = cr * base["acc"]
        mcap = np.where(mcap > 0, mcap, np.nan)
        pat = np.where(base["pat"] > 0, base["pat"], np.nan)
        ing = np.where(base["ing"] > 0, base["ing"], np.nan)
        capex = np.nan_to_num(base["capex"], nan=0.0)
        fcf = base["fop"] - capex
        r_util = base["util"] / mcap
        crec_util = np.clip((base["util"] - base["util_p"]) / np.abs(base["util_p"]), -2, 2)
        crec_ing = np.clip(base["ing"] / np.where(base["ing_p"] > 0, base["ing_p"], np.nan) - 1, -1, 2)
        cols = {
            "roe": base["util"] / pat,
            "margen": base["op"] / ing,
            "solidez": -(base["act"] - base["pat"]) / base["act"],      # menos deuda = más sólida
            "estab": -base["estab"],                                    # ganancias más estables
            "r_util": r_util,                                           # ganancia / precio
            "r_caja": fcf / mcap,                                       # caja libre / precio
            "r_libro": base["pat"] / mcap,                              # patrimonio / precio
            "r_div": np.nan_to_num(base["div"], nan=0.0) / mcap,        # dividendos / precio
            "crec_util": crec_util,
            "crec_ing": crec_ing,
            "peg_inv": np.where(r_util > 0, crec_util * r_util, np.nan),
            "caja_act": base["fop"] / base["act"],
            "id_ing": np.nan_to_num(base["idi"], nan=0.0) / ing,
            "capex_ing": capex / ing,
            # --- eventos: qué pasó recién ---
            "sorpresa_util": np.clip((base["util"] - base["util_ant"]) / np.abs(base["util_ant"]), -2, 2),
            "sorpresa_ing": np.clip(base["ing"] / np.where(base["ing_ant"] > 0, base["ing_ant"], np.nan) - 1, -1, 1),
        }
        dias = np.array([f.toordinal() for f in fechas])[:, None] - base["pub_ord"]
        cols["sorpresa_reciente"] = cols["sorpresa_util"] * np.exp(-np.clip(dias, 0, None) / 30.0)
        neto, ncomp, nvent = np.full((T, N), np.nan), np.full((T, N), np.nan), np.full((T, N), np.nan)
        if insiders is not None and len(insiders):
            for j, tk in enumerate(tickers):
                ev = insiders[insiders["sym"] == tk.upper()]
                if ev.empty:
                    neto[:, j], ncomp[:, j], nvent[:, j] = 0.0, 0.0, 0.0
                    continue
                pos = fechas.searchsorted(ev["pub"].values, side="right")   # se usa desde el día hábil siguiente
                ok = pos < T
                v = np.zeros(T)
                c_ = np.zeros(T)
                np.add.at(v, pos[ok], ev["valor"].values[ok])
                np.add.at(c_, pos[ok], (ev["codigo"].values[ok] == "P").astype(float))
                s_ = np.zeros(T)
                np.add.at(s_, pos[ok], (ev["codigo"].values[ok] == "S").astype(float))
                neto[:, j] = pd.Series(v).rolling(63, min_periods=1).sum().values     # últimos ~3 meses
                ncomp[:, j] = pd.Series(c_).rolling(63, min_periods=1).sum().values
                nvent[:, j] = pd.Series(s_).rolling(63, min_periods=1).sum().values
        cols["compras_ejec"] = neto / mcap
        cols["n_compras_ejec"] = ncomp
        # ---- alertas (Munger invertido): todas con datos ya publicados ese día ----
        act_a = np.where(base["act"] > 0, base["act"], np.nan)
        actp_a = np.where(base["act_p"] > 0, base["act_p"], np.nan)
        ingp_a = np.where(base["ing_p"] > 0, base["ing_p"], np.nan)
        pasivo = act_a - base["pat"]
        alertas = {
            "acruales": (base["util"] - base["fop"]) / act_a,                    # gana en papel, no en caja
            "crec_act": np.clip(act_a / actp_a - 1, -1, 3),                       # crece demasiado rápido
            "emision": np.clip(base["acc"] / np.where(base["acc_p"] > 0, base["acc_p"], np.nan) - 1, -1, 3),
            # Altman (versión con lo que hay): menos = más cerca de quebrar
            "altman": 3.3 * base["op"] / act_a + 1.0 * base["ing"] / act_a
                      + 0.6 * mcap / np.where(pasivo > 0, pasivo, np.nan),
            # Beneish: cobra o almacena más rápido de lo que vende
            "cxc_ventas": np.clip((base["cxc"] / ing) / (base["cxc_p"] / ingp_a) - 1, -1, 3),
            "inv_ventas": np.clip((base["inv"] / ing) / (base["inv_p"] / ingp_a) - 1, -1, 3),
            "apalanc": pasivo / act_a - (actp_a - base["pat_p"]) / actp_a,        # más deuda que hace un año
            "n_ventas_ejec": nvent,                                              # ejecutivos vendiendo
        }
        # puntaje de peligro (para usarlo como filtro): promedio de las posiciones, todas en el sentido
        # "más alto = más peligroso"; sin dato = neutro
        def rango(x):
            return pd.DataFrame(np.where(np.isfinite(x), x, np.nan)).rank(axis=1, pct=True).values
        partes_p = [rango(alertas[k]) for k in GRUPO_ALERTAS if k != "altman"] + [1 - rango(alertas["altman"])]
        global PELIGRO
        PELIGRO = np.nanmean(np.stack(partes_p), axis=0)
        PELIGRO = np.where(np.isfinite(PELIGRO), PELIGRO, 0.5).astype(np.float32)
        if ALERTAS:
            cols.update(alertas)
        if noticias is not None and len(noticias):
            suma, cnt = np.zeros((T, N)), np.zeros((T, N))
            col = {t.upper(): j for j, t in enumerate(tickers)}
            nn = noticias[noticias["sym"].isin(col)].copy()
            nn["fecha"] = pd.to_datetime(nn["fecha"], errors="coerce")
            nn["tono"] = pd.to_numeric(nn["tono"], errors="coerce")
            nn = nn.dropna(subset=["fecha", "tono"])
            # una noticia se usa desde el día hábil SIGUIENTE a su publicación
            pos = fechas.searchsorted((nn["fecha"].dt.normalize()).values, side="right")
            ok = pos < T
            jj = nn["sym"].map(col).values
            np.add.at(suma, (pos[ok], jj[ok]), nn["tono"].values[ok])
            np.add.at(cnt, (pos[ok], jj[ok]), 1.0)
            s5, c5 = (pd.DataFrame(x).rolling(5, min_periods=1).sum().values for x in (suma, cnt))
            s21, c21 = (pd.DataFrame(x).rolling(21, min_periods=1).sum().values for x in (suma, cnt))
            cols["sent_5d"] = np.where(c5 > 0, s5 / np.maximum(c5, 1), np.nan)
            cols["sent_21d"] = np.where(c21 > 0, s21 / np.maximum(c21, 1), np.nan)
            cols["sent_cambio"] = cols["sent_5d"] - cols["sent_21d"]
            cols["n_noticias"] = c21
        # FILTRO DE CALIDAD (las filosofías como filtro, al estilo Graham/Buffett): pasan solo empresas
        # con ganancias y caja positivas, y que no estén entre el 20% más endeudado ni el 20% más caro
        def no_peor(x, q=0.2):
            r = pd.DataFrame(np.where(np.isfinite(x), x, np.nan)).rank(axis=1, pct=True).values
            return ~(r <= q)
        global CALIDAD, CRECIMIENTO, AL_DIA, PRECIO_OK
        # Piotroski (8 de sus 9 preguntas; la del capital de trabajo no está en estos datos)
        actp = np.where(base["act_p"] > 0, base["act_p"], np.nan)
        act_ = np.where(base["act"] > 0, base["act"], np.nan)
        ingp = np.where(base["ing_p"] > 0, base["ing_p"], np.nan)
        señales = [
            base["util"] / act_ > 0,                                        # gana plata
            base["fop"] > 0,                                                # genera caja
            base["util"] / act_ > base["util_p"] / actp,                    # gana más que hace un año
            base["fop"] > base["util"],                                     # la ganancia es caja, no contable
            (act_ - base["pat"]) / act_ < (actp - base["pat_p"]) / actp,    # menos deuda que hace un año
            base["acc"] <= base["acc_p"] * 1.02,                            # no emitió acciones nuevas
            base["op"] / ing > base["op_p"] / ingp,                         # mejor margen
            ing / act_ > ingp / actp,                                       # usa mejor sus activos
        ]
        piotroski = np.sum([np.nan_to_num(x.astype(float)) for x in señales], axis=0)
        CALIDAD = ((base["util"] > 0) & (base["fop"] > 0) & no_peor(cols["solidez"]) & no_peor(cols["r_util"])
                   & (piotroski >= 4))
        # carril crecimiento: ventas +20% al año y caja para aguantar si todavía pierde plata
        caja_ok = (base["fop"] > 0) | (np.nan_to_num(base["efec"]) > 1.5 * np.nan_to_num(-base["fop"]))
        CRECIMIENTO = (np.nan_to_num(crec_ing) > 0.20) & caja_ok
        dias_inf = np.array([f.toordinal() for f in fechas])[:, None] - base["pub_ord"]
        AL_DIA = np.nan_to_num(dias_inf, nan=9999) <= 400
        PRECIO_OK = np.nan_to_num(cr) >= 5.0
        nombres = list(cols)
        F = np.stack([pd.DataFrame(np.where(np.isfinite(cols[k]), cols[k], np.nan)).rank(axis=1, pct=True)
                      .values - 0.5 for k in nombres], axis=2)
    F = np.nan_to_num(F, nan=0.0).astype(np.float32)
    grupos = {g: [nombres.index(k) for k in ks] for g, ks in FILOSOFIAS.items()}
    if all(k in nombres for k in GRUPO_NOTICIAS):
        grupos["Noticias"] = [nombres.index(k) for k in GRUPO_NOTICIAS]
    if ALERTAS and all(k in nombres for k in GRUPO_ALERTAS):
        grupos["Alertas (Munger invertido)"] = [nombres.index(k) for k in GRUPO_ALERTAS]
    return F, grupos


def fund_demo(p, tickers):
    """Cifras inventadas en el MISMO formato de la SEC, para probar todo el camino sin internet.
    La calidad de cada empresa (DEMO_Q) se refleja en sus cifras."""
    q = DEMO_Q.get("q")
    idx = p["close"].index
    anios = range(idx[0].year - 2, idx[-1].year + 1)
    rng = np.random.default_rng(5)
    datos = {}
    for j, tk in enumerate(tickers):
        qj = 0.0 if q is None else float(q[j])
        facts = {"us-gaap": {}, "dei": {}}

        def put(tag, unidad, filas):
            facts["us-gaap" if unidad == "USD" else "dei"][tag] = {"units": {unidad: filas}}

        flujos = {k: [] for k in ("Revenues", "NetIncomeLoss", "OperatingIncomeLoss",
                                  "NetCashProvidedByUsedInOperatingActivities",
                                  "PaymentsToAcquirePropertyPlantAndEquipment",
                                  "ResearchAndDevelopmentExpense", "PaymentsOfDividendsCommonStock")}
        saldos = {"StockholdersEquity": [], "Assets": []}
        for a in anios:
            fin, ini = f"{a}-12-31", f"{a}-01-01"
            pub = (pd.Timestamp(fin) + pd.Timedelta(days=60)).strftime("%Y-%m-%d")
            pat = 1e9 * (1 + 0.1 * (a - anios[0]))
            act = pat * (1.5 + 0.5 * rng.random())
            ing = act * 0.8
            ni = (0.08 + 0.05 * qj + 0.01 * rng.normal()) * pat
            vals = {"Revenues": ing, "NetIncomeLoss": ni, "OperatingIncomeLoss": ing * (0.12 + 0.04 * qj),
                    "NetCashProvidedByUsedInOperatingActivities": ni * 1.1,
                    "PaymentsToAcquirePropertyPlantAndEquipment": ing * 0.05,
                    "ResearchAndDevelopmentExpense": ing * 0.03,
                    "PaymentsOfDividendsCommonStock": max(ni, 0) * 0.3}
            for k, v in vals.items():
                flujos[k].append({"start": ini, "end": fin, "val": v, "form": "10-K", "fp": "FY", "filed": pub})
            saldos["StockholdersEquity"].append({"end": fin, "val": pat, "form": "10-K", "filed": pub})
            saldos["Assets"].append({"end": fin, "val": act, "form": "10-K", "filed": pub})
        for k, v in flujos.items():
            put(k, "USD", v)
        for k, v in saldos.items():
            put(k, "USD", v)
        facts["dei"]["EntityCommonStockSharesOutstanding"] = {"units": {"shares": [
            {"end": f"{anios[0]}-12-31", "val": 1e8, "form": "10-K", "filed": f"{anios[0] + 1}-02-28"}]}}
        datos[tk] = compactar({"facts": facts})
    return datos, p["close"].copy()


# ----------------------------------------------------------------------------
# SOCIOLOGÍA ECONÓMICA (FRED, Reserva Federal de St. Louis; gratis y sin clave)
# ----------------------------------------------------------------------------
# serie -> días que tarda en publicarse después de la fecha que mide (para no mirar el futuro)
SERIES_FRED = {
    "UMCSENT": 32,    # confianza del consumidor (U. de Michigan), mensual
    "UNRATE": 38,     # desempleo, mensual (sale el primer viernes del mes siguiente)
    "ICSA": 6,        # solicitudes iniciales de seguro de cesantía, semanal (sale el jueves siguiente)
    "CPIAUCSL": 46,   # inflación (IPC), mensual
    "T10Y2Y": 1,      # curva de tasas: 10 años menos 2 años, diaria
    "DFF": 1,         # tasa de la Reserva Federal, diaria
    "BAA10Y": 1,      # diferencia bonos de empresas (Baa) vs gobierno: miedo en el crédito, diaria
}


def descargar_fred(cache="fred_macro.csv", refresh=True):
    """Baja las series de FRED. Cada valor queda fechado el día en que se PUBLICÓ (fecha + retraso)."""
    import io
    import requests
    if os.path.exists(cache) and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    cols = {}
    desde = (datetime.now() - timedelta(days=365 * 15)).strftime("%Y-%m-%d")
    for sid, lag in SERIES_FRED.items():
        r = None
        clave = os.getenv("FRED_API_KEY")
        for intento in range(4):                  # FRED a veces tarda en responder: reintentar
            try:
                if clave:                         # API oficial (la descarga simple no le responde a GitHub)
                    r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                                     params={"series_id": sid, "api_key": clave, "file_type": "json",
                                             "observation_start": desde}, timeout=(20, 120))
                else:
                    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                                     params={"id": sid, "cosd": desde}, timeout=(20, 180),
                                     headers={"User-Agent": "Mozilla/5.0 (validar_red)", "Accept": "text/csv"})
                r.raise_for_status()
                break
            except Exception as e:  # noqa: BLE001
                print(f"  FRED {sid}: intento {intento + 1} falló ({type(e).__name__}); reintentando...", flush=True)
                time.sleep(15 * (intento + 1))
                r = None
        if r is None:
            raise RuntimeError(f"FRED no respondió para {sid}")
        if clave:
            obs = r.json()["observations"]
            d = pd.DataFrame({"fecha": [o["date"] for o in obs], "valor": [o["value"] for o in obs]})
        else:
            d = pd.read_csv(io.StringIO(r.text))
        fechas = pd.to_datetime(d.iloc[:, 0]) + pd.Timedelta(days=lag)
        cols[sid] = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, index=fechas).dropna()
        print(f"  FRED {sid}: {len(cols[sid])} datos, hasta {cols[sid].index[-1].date()}")
    m = pd.DataFrame(cols).sort_index()
    m.to_csv(cache)
    return m


def variables_macro(m, fechas):
    """Variables de economía y sociedad en los días de bolsa (solo lo ya publicado ese día)."""
    d = m.reindex(m.index.union(fechas)).ffill().reindex(fechas)

    def z(x, n=756):                                     # qué tan alto está contra sus ~3 años previos
        return (x - x.rolling(n, min_periods=250).mean()) / x.rolling(n, min_periods=250).std()

    v = pd.DataFrame(index=fechas)
    v["confianza"] = z(d["UMCSENT"])
    v["desempleo_sube"] = d["UNRATE"] - d["UNRATE"].rolling(252, min_periods=120).min()   # estilo regla de Sahm
    v["cesantia_anual"] = np.log(d["ICSA"].rolling(20, min_periods=5).mean() / d["ICSA"].shift(252))
    v["inflacion"] = d["CPIAUCSL"] / d["CPIAUCSL"].shift(252) - 1
    v["curva"] = d["T10Y2Y"]
    v["tasa_6m"] = d["DFF"] - d["DFF"].shift(126)
    v["credito"] = z(d["BAA10Y"])
    v["credito_3m"] = d["BAA10Y"] - d["BAA10Y"].shift(63)
    return v.replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)


def construir(p, tickers, usar_rel=True, fund=None, close_raw=None, insiders=None, noticias=None, macro=None):
    ctx = [x for x in CONTEXTO if x in p["close"].columns]
    o, h, l, c, v = (p[k][tickers + [BENCH] + ctx] for k in ("open", "high", "low", "close", "volume"))
    ret1 = np.log(c / c.shift(1))
    spy_ret = ret1[BENCH]
    vol_rel = np.log((v + 1) / (v.rolling(20, min_periods=5).mean().shift(1) + 1))
    T, N = len(c), len(tickers)

    def cols(x):
        return x[tickers].values

    spy_b = np.repeat(spy_ret.values[:, None], N, axis=1)
    rt = ret1[tickers]
    rel_sec = np.zeros((T, N))
    for j, tk in enumerate(tickers):
        se = SECTOR_DE.get(tk)
        if se in ctx:
            rel_sec[:, j] = (rt[tk] - ret1[se]).values
    ctx_b = [np.repeat(ret1[x].values[:, None], N, axis=1) for x in ctx]
    mom5 = np.log(c / c.shift(5))
    mom20 = np.log(c / c.shift(20))
    mom60 = np.log(c / c.shift(60))
    vol20 = ret1.rolling(20, min_periods=10).std()

    def rk(x):  # posición de cada acción entre todas ese día, de -0.5 (la peor) a +0.5 (la mejor)
        return x[tickers].rank(axis=1, pct=True).values - 0.5

    # momentum de 5 días contra su sector
    mom5_sec = np.zeros((T, N))
    for j, tk in enumerate(tickers):
        se = SECTOR_DE.get(tk)
        if se in ctx:
            mom5_sec[:, j] = (mom5[tk] - mom5[se]).values
    # dónde cerró dentro del rango del día (0 = en el mínimo, 1 = en el máximo)
    pos_rango = ((c - l) / (h - l).replace(0, np.nan)).clip(0, 1) - 0.5
    # distancia al máximo de 60 días
    dist_max = np.log(c / c.rolling(60, min_periods=20).max())
    # volumen de la última semana contra el del último mes
    vol_trend = np.log((v.rolling(5, min_periods=3).mean() + 1) / (v.rolling(20, min_periods=10).mean() + 1))

    rel_feats = []
    if usar_rel:
        rex = np.nan_to_num(cols(ret1.sub(spy_ret, axis=0)), nan=0.0, posinf=0.0, neginf=0.0)
        rel_feats = relaciones(rex, tickers)

    F = np.stack(
        [
            cols(ret1),                                   # retorno del día
            cols(ret1.sub(spy_ret, axis=0)),              # retorno vs SPY
            cols(np.log(h / l)),                          # rango del día
            cols(np.log(o / c.shift(1))),                 # gap de apertura
            cols(vol_rel),                                # volumen relativo
            spy_b,                                        # contexto de mercado
            cols(mom5),                                   # momentum 5 días
            cols(mom20),                                  # momentum 20 días
            cols(vol20),                                  # volatilidad 20 días
            rel_sec,                                      # retorno vs su sector
            cols(mom60),                                  # momentum 60 días
            cols(mom20.sub(mom20[BENCH], axis=0)),        # momentum 20 días vs SPY
            mom5_sec,                                     # momentum 5 días vs su sector
            cols(pos_rango),                              # dónde cerró dentro de su rango
            cols(dist_max),                               # distancia al máximo de 60 días
            cols(vol_trend),                              # tendencia del volumen
            rk(ret1), rk(mom5), rk(mom20), rk(vol20),     # posición entre todas las acciones ese día
        ] + rel_feats + ctx_b,                                      # volatilidad, tasas, dólar, oro, petróleo, sectores
        axis=2,
    )
    F = np.nan_to_num(F, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    global NF_PRECIO, GRUPOS
    NF_PRECIO, GRUPOS = F.shape[2], {}
    if fund is not None:
        Ff, g = panel_fundamentales(fund, tickers, c.index, close_raw, insiders, noticias)
        F = np.concatenate([F, Ff], axis=2)
        GRUPOS = {nom: [NF_PRECIO + i for i in idx] for nom, idx in g.items()}
    global XMKT
    XMKT = None
    if macro is not None or SALUD:
        vm = variables_macro(macro, c.index) if macro is not None else pd.DataFrame(index=c.index)
        # mercado: tendencia y volatilidad de SPY y del índice de volatilidad (lo que ya mira la regla fija)
        sp = c[BENCH]
        vm["spy_20d"] = np.log(sp / sp.shift(20))
        vm["spy_60d"] = np.log(sp / sp.shift(60))
        vm["spy_vs_200"] = np.log(sp / sp.rolling(200, min_periods=120).mean())
        vm["spy_vol20"] = ret1[BENCH].rolling(20, min_periods=10).std() * np.sqrt(252)
        if "VIXY" in c.columns:
            vm["vixy_vs_1a"] = np.log(c["VIXY"] / c["VIXY"].rolling(252, min_periods=120).mean())
        if SALUD:
            # salud interna del mercado: antes de las grandes caídas el índice sigue arriba, pero cada vez
            # con menos acciones detrás (amplitud), más nervios y el crédito riesgoso cayendo primero
            ca = c[tickers]
            ma200 = ca.rolling(200, min_periods=120).mean()
            ma50 = ca.rolling(50, min_periods=30).mean()
            vm["amplitud_200"] = (ca > ma200).where(ma200.notna()).mean(axis=1)
            vm["amplitud_50"] = (ca > ma50).where(ma50.notna()).mean(axis=1)
            vm["amplitud_50_cambio"] = vm["amplitud_50"] - vm["amplitud_50"].shift(20)
            alto = ca.rolling(252, min_periods=120).max()
            bajo = ca.rolling(252, min_periods=120).min()
            vm["maximos_menos_minimos"] = ((ca >= alto * 0.98).where(alto.notna()).mean(axis=1)
                                           - (ca <= bajo * 1.02).where(bajo.notna()).mean(axis=1))
            vm["dispersion_20d"] = np.log(ca / ca.shift(20)).std(axis=1)
            vm["divergencia"] = vm["spy_vs_200"] - (vm["amplitud_200"] - 0.5)    # índice arriba sin acciones detrás
            pc = p["close"]
            if all(x in pc.columns for x in CREDITO):
                cr = np.log(pc["HYG"] / pc["LQD"]).reindex(c.index).ffill()
                vm["credito_vs_60d"] = cr - cr.rolling(60, min_periods=30).mean()
                vm["credito_20d"] = cr - cr.shift(20)
            print(f"Salud del mercado: {len(vm.columns)} variables (amplitud, máximos/mínimos, dispersión, miedo"
                  + (", crédito" if all(x in pc.columns for x in CREDITO) else ", sin datos de crédito") + ").")
        XMKT = np.nan_to_num(vm.values.astype(np.float32))
        if MACRO == "todo":                        # filosofía nueva dentro de la red que elige acciones
            Fm = np.repeat(XMKT[:, None, :len(SERIES_FRED) + 1], N, axis=1)
            GRUPOS["Sociedad y economía"] = list(range(F.shape[2], F.shape[2] + Fm.shape[2]))
            F = np.concatenate([F, Fm.astype(np.float32)], axis=2)

    op = cols(o)
    spy_op = o[BENCH].values
    Ys = []
    for hz in HORIZONTES:
        y = np.full((T, N), np.nan)
        y_t = op[1 + hz:T] / op[1:T - hz] - 1.0
        y_s = spy_op[1 + hz:T] / spy_op[1:T - hz] - 1.0
        y[: T - 1 - hz] = y_t - y_s[:, None]
        Ys.append(y)
    Y = np.stack(Ys, axis=2)

    R = np.zeros((T, N))
    R[1:] = op[1:] / op[:-1] - 1.0
    spyR = np.zeros(T)
    spyR[1:] = spy_op[1:] / spy_op[:-1] - 1.0
    global SPY_FWD, BETA_T
    SPY_FWD = np.full((T, len(HORIZONTES)), np.nan)
    for hi, hz in enumerate(HORIZONTES):
        SPY_FWD[: T - 1 - hz, hi] = spy_op[1 + hz:T] / spy_op[1:T - hz] - 1.0
    BETA_T = betas_rodantes(R, spyR)
    global XLK_FWD
    XLK_FWD = None
    if "XLK" in o.columns:
        xo = o["XLK"].values
        XLK_FWD = np.full((T, len(HORIZONTES)), np.nan)
        for hi, hz in enumerate(HORIZONTES):
            XLK_FWD[: T - 1 - hz, hi] = xo[1 + hz:T] / xo[1:T - hz] - 1.0

    global FILTRO, EXPO, SPY_C, SPY_FECHAS
    SPY_C = c[BENCH].values.astype(float)
    SPY_FECHAS = c.index
    # tendencia por acción: no comprar las que van bajo su promedio de 200 días
    tendencia = (c[tickers] >= c[tickers].rolling(200, min_periods=120).mean()).values
    global TENDENCIA
    TENDENCIA = tendencia
    if CALIDAD is not None:
        FILTRO = PRECIO_OK & AL_DIA & tendencia & (CALIDAD | CRECIMIENTO)
    if HISTORICO and FILTRO is not None:
        # solo se puede comprar una acción mientras existía y, si salió del S&P 500, mientras estaba en él
        FILTRO = FILTRO & miembro_sp500(tickers, c.index)
        if DISPONIBLE is not None and DISPONIBLE.shape == FILTRO.shape:
            FILTRO = FILTRO & DISPONIBLE
    EXPO = exposicion(c[BENCH], c["VIXY"] if "VIXY" in c.columns else None)
    return F, Y, R, spyR, c.index


def exposicion(spy_c, vx=None):
    """Filtro de mercado: SPY bajo su promedio de 200 días (-50%) o volatilidad alta (-25%) -> invertir
    menos (mínimo 25%). Solo cambia si la señal nueva se mantiene 5 días seguidos (evita ir y venir)."""
    T = len(spy_c)
    bajo = (spy_c < spy_c.rolling(200, min_periods=120).mean()).values
    if vx is not None:
        alto = (vx > vx.rolling(252, min_periods=120).quantile(0.8)).values
    else:
        alto = np.zeros(T, dtype=bool)
    crudo = np.clip(1.0 - 0.5 * bajo - 0.25 * alto, 0.25, 1.0)
    expo = crudo.copy()
    actual, racha = crudo[0], 0
    for t in range(T):
        if crudo[t] != actual:
            racha += 1
            if racha >= 5:
                actual, racha = crudo[t], 0
        else:
            racha = 0
        expo[t] = actual
    return expo


# ----------------------------------------------------------------------------
# RED
# ----------------------------------------------------------------------------
def crear_red(nf, nout):
    import torch.nn as nn

    class Red(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(nf, 32, batch_first=True)
            self.drop = nn.Dropout(0.2)
            self.out = nn.Linear(32, nout)

        def forward(self, x):
            _, hn = self.gru(x)
            return self.out(self.drop(hn[-1]))

    return Red()


def lote(Fn, ts, ns):
    import torch
    return torch.from_numpy(Fn[ts[:, None] + OFFS[None, :], ns[:, None], :])


def muestras(Y, t0, t1):
    ok = np.isfinite(Y[t0:t1 + 1]).all(axis=2)
    ti, ni = np.nonzero(ok)
    return (ti + t0).astype(np.int64), ni.astype(np.int64)


def entrenar(Fn, Ys, tr, va, seed, epochs):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = crear_red(Fn.shape[2], Ys.shape[2])
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-3)
    lossf = nn.HuberLoss(delta=1.0)
    ttr, ntr = tr
    tva, nva = va
    mejor, estado, malas, ep_mejor = np.inf, None, 0, 0

    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(ttr))
        for i in range(0, len(perm), BATCH):
            j = perm[i:i + BATCH]
            x = lote(Fn, ttr[j], ntr[j])
            y = torch.from_numpy(Ys[ttr[j], ntr[j], :])
            opt.zero_grad()
            lossf(net(x), y).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        tot = 0.0
        with torch.no_grad():
            for i in range(0, len(tva), 4096):
                x = lote(Fn, tva[i:i + 4096], nva[i:i + 4096])
                y = torch.from_numpy(Ys[tva[i:i + 4096], nva[i:i + 4096], :])
                tot += lossf(net(x), y).item() * len(x)
        vl = tot / len(tva)
        if vl < mejor - 1e-5:
            mejor, malas, ep_mejor = vl, 0, ep + 1
            estado = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            malas += 1
            if malas >= PACIENCIA:
                break
    if estado is not None:          # si la validación nunca dio un número (muy pocos días), queda la última
        net.load_state_dict(estado)
    net.eval()
    return net, ep_mejor, mejor


def predecir(net, Fn, ts, ns):
    import torch
    out = []
    with torch.no_grad():
        for i in range(0, len(ts), 4096):
            out.append(net(lote(Fn, ts[i:i + 4096], ns[i:i + 4096])).numpy())
    return np.concatenate(out, axis=0)


# ----------------------------------------------------------------------------
# RED EN BLOQUE: ve todas las acciones a la vez
# ----------------------------------------------------------------------------
def crear_red_bloque(nf, nout, hid=32, heads=4, n_precio=None, grupos=None, grafo=False):
    """Una GRU lee el precio de 60 días de cada acción (capa 'Soros/Dalio': precio, relaciones y
    mercado). Si hay fundamentales, cada filosofía (Buffett, Graham, Lynch, Kiyosaki, Musk) tiene
    su propia capa que lee solo sus cifras. Una compuerta aprende cuánto pesa cada filosofía para
    cada acción, y después la atención deja que las acciones se miren entre sí."""
    import torch
    import torch.nn as nn

    n_precio = n_precio or nf
    grupos = grupos or {}
    nombres = ["Soros/Dalio (precio y mercado)"] + list(grupos)

    class RedBloque(nn.Module):
        def __init__(self):
            super().__init__()
            self.nombres = nombres
            self.gru = nn.GRU(n_precio, hid, batch_first=True)
            self.mlps = nn.ModuleList([
                nn.Sequential(nn.Linear(len(ix), hid), nn.GELU(), nn.Linear(hid, hid)) for ix in grupos.values()])
            self.gate = nn.Linear(hid * len(nombres), len(nombres)) if grupos else None
            self.gate_prom = None
            self.att = nn.MultiheadAttention(hid, heads, dropout=0.1, batch_first=True)
            self.n1 = nn.LayerNorm(hid)
            self.ff = nn.Sequential(nn.Linear(hid, 2 * hid), nn.GELU(), nn.Linear(2 * hid, hid))
            self.n2 = nn.LayerNorm(hid)
            self.drop = nn.Dropout(0.2)
            self.out = nn.Linear(hid, nout)
            # mapa de conexiones (opcional): cada acción recibe lo que "piensan" las k acciones que más
            # se mueven como ella en los últimos 60 días (se calcula dentro, con los mismos datos de entrada)
            self.grafo = nn.Sequential(nn.Linear(2 * hid, hid), nn.GELU(), nn.Linear(hid, hid)) if grafo else None
            self.n0 = nn.LayerNorm(hid) if grafo else None
            # neuronas vivas por área (para crecer y podar como el cerebro): 1 = viva, 0 = sin nacer o podada
            # (no se guarda en el modelo: así los modelos ya entrenados se siguen cargando igual)
            self.vivas = None
            self.ultimo_st = None

        def vecinos(self, x, e, k=5):
            r = x[..., 1]                              # retorno vs SPY de cada día de la ventana [días, acciones, barras]
            r = (r - r.mean(-1, keepdim=True)) / (r.std(-1, keepdim=True) + 1e-6)
            c = r @ r.transpose(1, 2) / r.shape[-1]    # quién se mueve como quién [días, acciones, acciones]
            n = c.shape[1]
            c = c - 9.0 * torch.eye(n, device=c.device).unsqueeze(0)
            kk = min(k, n - 1)
            peso, idx = c.topk(kk, dim=-1)             # las k más parecidas
            w = torch.softmax(peso * 4, dim=-1).unsqueeze(-1)
            vec = torch.gather(e.unsqueeze(1).expand(-1, n, -1, -1), 2,
                               idx.unsqueeze(-1).expand(-1, -1, -1, e.shape[-1]))
            m = (w * vec).sum(2)
            return self.n0(e + self.drop(self.grafo(torch.cat([e, m], dim=-1))))

        def forward(self, x):  # x: [días, acciones, barras, características]
            b, n, l, f = x.shape
            _, hn = self.gru(x[..., :n_precio].reshape(b * n, l, n_precio))
            e = hn[-1].reshape(b, n, -1)              # una "huella" por acción
            if self.gate is not None:
                ultimo = x[:, :, -1, :]                # cifras vigentes hoy
                es = [e] + [m(ultimo[..., ix]) for m, ix in zip(self.mlps, grupos.values())]
                st = torch.stack(es, dim=2)            # [días, acciones, filosofías, hid]
                if self.vivas is not None:
                    st = st * self.vivas[:-1]           # solo trabajan las neuronas vivas de cada área
                self.ultimo_st = st.detach()
                g = torch.softmax(self.gate(st.flatten(2)), dim=-1)
                self.gate_prom = g.detach().mean(dim=(0, 1))
                e = (g.unsqueeze(-1) * st).sum(dim=2)
            if self.grafo is not None:
                e = self.vecinos(x, e)
            a, _ = self.att(e, e, e, need_weights=False)  # cada acción mira a todas las demás
            e = self.n1(e + self.drop(a))
            e = self.n2(e + self.drop(self.ff(e)))
            if self.vivas is not None:
                e = e * self.vivas[-1]                 # área de decisión
            return self.out(e)                         # [días, acciones, horizontes]

    return RedBloque()


def lote_bloque(Fn, dias):
    import torch
    x = Fn[dias[:, None] + OFFS[None, :]]              # [días, barras, acciones, caract.]
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1, 3)))


def perdida_portafolio(out, y):
    """La 'nota' de la red cuando el objetivo es GANARLE A SPY: con sus puntajes arma un
    portafolio (pesos = softmax entre las acciones), y se mide cuánto rindió por sobre SPY en
    esos días, dividido por su variabilidad (como un Sharpe). Se castiga además concentrar todo
    en muy pocas acciones. La red minimiza esto, o sea, maximiza ganarle al índice."""
    import torch
    w = torch.softmax(out, dim=1)                   # [días, acciones, horizontes]
    pe = (w * y).sum(dim=1)                         # exceso sobre SPY de cada día y horizonte
    if SOBRE_SPY:
        # siempre sobre SPY: solo castiga lo que queda POR DEBAJO de SPY (Sortino), no lo que gana de más
        abajo = torch.relu(-pe).pow(2).mean(dim=0).sqrt()
        sharpe = pe.mean(dim=0) / (abajo + 1e-4)
    else:
        sharpe = pe.mean(dim=0) / (pe.std(dim=0) + 1e-4)
    concentra = (w.pow(2).sum(dim=1) * w.shape[1]).mean()
    return -sharpe.mean() + 0.01 * concentra


def perdida_decide(out, y, costo_bps=5.0):
    """Nota de la red que decide todo: cada día arma su cuenta con sus propios pesos (softmax de sus notas
    de 1 día) entre TODAS las acciones y SPY (SPY es la opción 0: si ninguna acción le convence, se queda
    en el mercado). Se mide cuánto le ganó a SPY ESE día, descontando la comisión de lo que cambió respecto
    del día anterior, y se castiga solo lo que queda bajo SPY (Sortino). Los días del lote son seguidos."""
    import torch
    o = out[:, :, 0]
    yy = torch.nan_to_num(y[:, :, 0])
    cero = torch.zeros(o.shape[0], 1, dtype=o.dtype)
    w = torch.softmax(torch.cat([o, cero], dim=1), dim=1)
    pe = (w[:, :-1] * yy).sum(dim=1)                 # SPY contra SPY = 0
    giro = torch.cat([torch.zeros(1, dtype=o.dtype), (w[1:] - w[:-1]).abs().sum(dim=1)])
    pe = pe - costo_bps * 1e-4 * giro
    abajo = torch.relu(-pe).pow(2).mean().sqrt()
    return -pe.mean() / (abajo + 1e-4)


def cuenta_red_decide(S1):
    """La cuenta que arma la red que decide todo, cada día: sus pesos entre las acciones y SPY."""
    T, N = S1.shape
    W = np.zeros((T, N + 1), dtype=np.float32)
    for t in range(T):
        x = np.nan_to_num(S1[t], nan=-1e3)
        z = np.r_[x, 0.0]
        z = np.exp(z - z.max())
        W[t] = z / z.sum()
    return W


def expandir_red(net, nf, H, hid_nuevo):
    """La red crece sin límite: cuando un área ya usa todo su espacio, se le hace lugar a las neuronas que nacen,
    conservando lo que ya sabe. Las conexiones nuevas parten casi en cero."""
    import torch
    nuevo = crear_red_bloque(nf, H, hid=hid_nuevo, n_precio=NF_PRECIO, grupos=GRUPOS, grafo=GRAFO)
    viejo, nd = net.state_dict(), nuevo.state_dict()
    ho, hn, nA = net.vivas.shape[1], hid_nuevo, len(net.nombres)
    normas = {n + ".weight" for n, m in nuevo.named_modules() if isinstance(m, torch.nn.LayerNorm)}
    for k, v in viejo.items():
        w = nd[k]
        if w.shape == v.shape:
            nd[k] = v.clone()
            continue
        z = w.clone() if k in normas else w.clone() * 0.1
        if k.startswith("gate.") and k.endswith("weight"):
            z.view(z.shape[0], nA, hn)[:, :, :ho] = v.view(v.shape[0], nA, ho)
        elif ("gru" in k or "in_proj" in k) and v.shape[0] == 3 * ho:
            for c in range(3):
                if v.dim() == 1:
                    z[c * hn:c * hn + ho] = v[c * ho:(c + 1) * ho]
                else:
                    z[c * hn:c * hn + ho, :v.shape[1]] = v[c * ho:(c + 1) * ho]
        else:
            z[tuple(slice(0, d_) for d_ in v.shape)] = v
        nd[k] = z
    nuevo.load_state_dict(nd)
    nuevo.vivas = torch.zeros(net.vivas.shape[0], hn)
    nuevo.vivas[:, :ho] = net.vivas
    return nuevo


def aprender_continuo(F, Y, R, spyR, tr_list, seed=0, bloque=16, pasos_dia=2, costo_bps=5.0, epocas_infancia=15,
                      objetivo="rico", nacen=16, cada_noche=1, ventana=10, max_poda=1, min_vivas=4,
                      archivo="red_continua.json", fechas=None, estado=None, tickers=None):
    """UNA red que nace una sola vez y aprende día a día, como un niño:
    - Infancia: aprende con los 2 años anteriores al primer día de prueba.
    - Después, cada día: decide su cuenta (qué acciones de la lista de entrada, cuánto en cada una y cuánto
      en SPY) SABIENDO LO QUE TIENE; y apenas se conoce el resultado de un día (2 días después), aprende de
      él (aciertos y errores) y repasa días antiguos al azar para no olvidar (como el cerebro al soñar).
    - Su única nota: ganarle a SPY cada día, descontando la comisión de lo que cambia; castiga solo los
      días bajo SPY. Nunca ve el futuro: solo aprende de días cuyo resultado ya pasó."""
    import torch
    T, N, nf = F.shape
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    p0 = tr_list[0][0]
    w1 = p0 - 3
    w0 = LOOKBACK + 1                                             # infancia con TODA la historia anterior
    sel = np.where(FILTRO.any(axis=0))[0] if FILTRO is not None else np.arange(N)
    if estado is not None:                                        # la red ya vive: misma escala de siempre
        mu, sd = estado["mu"], estado["sd"]
    else:
        mu = F[w0:w1 + 1][:, sel].reshape(-1, nf).mean(axis=0)
        sd = F[w0:w1 + 1][:, sel].reshape(-1, nf).std(axis=0) + 1e-6
    Fs = np.clip((F[:, sel] - mu) / sd, -5, 5).astype(np.float32)
    Y1 = np.nan_to_num(Y[:, sel, 0]).astype(np.float32)          # lo que le ganó cada acción a SPY al día siguiente
    M = (FILTRO[:, sel] if FILTRO is not None else np.ones((T, len(sel)), bool))
    n = len(sel)
    hid0 = int(estado.get("hid", NEURONAS)) if estado is not None else NEURONAS
    net = crear_red_bloque(nf, Y.shape[2], hid=hid0, n_precio=NF_PRECIO, grupos=GRUPOS, grafo=GRAFO)
    tengo_peso = torch.nn.Parameter(torch.zeros(1))              # cuánto valora seguir con lo que ya tiene
    # nace pequeña: cada área parte con 'nacen' neuronas vivas (de NEURONAS posibles)
    areas = list(net.nombres) + ["Decisión"]
    net.vivas = torch.zeros(len(areas), hid0)
    net.vivas[:, :min(nacen, hid0)] = 1.0
    eventos, historia = [], []
    Rs = np.nan_to_num(R[:, sel]).astype(np.float32)
    hs = list(HORIZONTES)[: Y.shape[2]]
    Yh = np.nan_to_num(Y[:, sel, :]).astype(np.float32)          # lo que le ganó cada acción a SPY a 1..63 días
    sp_pad = np.r_[np.nan_to_num(spyR), np.zeros(80)]
    spyh = np.stack([np.array([np.prod(1 + sp_pad[t + 2:t + 2 + h]) - 1 for t in range(T)]) for h in hs],
                    axis=1).astype(np.float32)                    # lo que hizo SPY en cada plazo
    # hipocampo: memoria de análisis (cada decisión con lo que resultó) e importancia de cada recuerdo
    mem_dias, mem_imp = [], []
    k21 = hs.index(21) if 21 in hs else len(hs) - 1
    opt = torch.optim.Adam(list(net.parameters()) + [tengo_peso], lr=LR, weight_decay=1e-4)
    W = np.zeros((T, n + 1), dtype=np.float32)
    W[:, -1] = 1.0                                                # antes de nacer: todo en SPY
    fe = pd.DatetimeIndex(fechas) if fechas is not None else None
    perdidas, ultima_nota = [], None
    if estado is not None:
        # sigue viviendo donde quedó: su red, sus neuronas vivas, su memoria y lo que tenía en la cuenta
        net.load_state_dict(estado["red"])
        net.vivas = estado["vivas"].clone()
        with torch.no_grad():
            tengo_peso.copy_(estado["tengo"])
        try:
            opt.load_state_dict(estado["opt"])
        except Exception:  # noqa: BLE001
            pass
        eventos, historia = estado["eventos"], estado["historia"]
        perdidas, ultima_nota = list(estado.get("perdidas", [])), None
        pos_f = {d: i for i, d in enumerate(fe)}
        for d_, imp_ in zip(estado["mem_fechas"], estado["mem_imp"]):
            if d_ in pos_f:
                mem_dias.append(pos_f[d_]); mem_imp.append(imp_)
        Wg = estado["W"]
        cols = [tickers[i] for i in sel] + ["SPY"]
        Wg = Wg.reindex(index=fe, columns=cols).fillna(0.0)
        hay = Wg.sum(axis=1).values > 0.5
        W[hay] = Wg.values[hay]
        p0 = int(np.searchsorted(fe, pd.Timestamp(estado["ultimo"]), side="right"))

    def pesos(d, w_ant):
        """Cuenta de cada día del bloque d (seguidos), decidiendo uno tras otro con lo que tenía."""
        # solo se piensa en las acciones que se pueden comprar en estos días (o que ya tiene): mucho más rápido
        idx = np.where(M[d].any(axis=0) | (w_ant[:-1].detach().numpy() > 0))[0]
        if len(idx) == 0:          # días sin ninguna acción comprable: igual pasa una (queda bloqueada) para no romper
            idx = np.array([0])
        filas_ = (d[:, None] + OFFS[None, :]).ravel()
        x = Fs[np.ix_(filas_, idx)].reshape(len(d), len(OFFS), len(idx), -1).transpose(0, 2, 1, 3)
        o_ = net(torch.from_numpy(np.ascontiguousarray(x)))[:, :, 0]
        o = torch.full((len(d), Fs.shape[1]), -1e4)
        o = o.index_copy(1, torch.from_numpy(idx), o_)
        m = torch.from_numpy(M[d])
        sal, w = [], w_ant
        for j in range(len(d)):
            lg = o[j] + tengo_peso * w[:-1] * 10.0
            lg = torch.where(m[j], lg, torch.full_like(lg, -1e4))
            w = torch.softmax(torch.cat([lg, torch.zeros(1)]), dim=0)
            sal.append(w)
        return torch.stack(sal)

    def aprender(d, hoy=None, solo_medir=False):
        """Aprende de un bloque de días seguidos, en TODOS los plazos cuyo resultado ya se conoce hoy.
        Con solo_medir: solo dice cuánto se equivoca en esos días, sin aprender."""
        if solo_medir:
            net.eval()
            with torch.no_grad():
                return aprender.__wrapped__(d, hoy, False, medir=True)
        return aprender.__wrapped__(d, hoy, True)

    def _aprender(d, hoy=None, paso=True, medir=False, devolver_tensor=False):
        net.train() if paso else None
        hoy = T + 999 if hoy is None else hoy
        w_ant = torch.from_numpy(W[d[0] - 1])
        w = pesos(d, w_ant)
        giro = torch.cat([(w[:1] - w_ant).abs().sum(1), (w[1:] - w[:-1]).abs().sum(1)])
        costo = costo_bps * 1e-4 * giro
        notas = []
        for k, h in enumerate(hs):
            vale = torch.from_numpy((d + h + 1) < hoy)
            if not bool(vale.any()):
                continue
            yh = torch.from_numpy(Yh[d, :, k])
            sh = torch.from_numpy(spyh[d, k])
            if objetivo == "rico":
                ret = (w[:, :-1] * (yh + sh[:, None])).sum(1) + w[:, -1] * sh - costo
                notas.append(-(torch.log1p(ret.clamp(min=-0.9))[vale] / h).mean() * 100)
            else:
                pe = (w[:, :-1] * yh).sum(1) - costo
                pe = pe[vale]
                notas.append(-pe.mean() / (torch.relu(-pe).pow(2).mean().sqrt() + 1e-4))
        if not notas:
            return None if devolver_tensor else 0.0
        loss = torch.stack(notas).mean()
        if objetivo == "rico" and bool(((d + 2) < hoy).all()):
            ra = torch.from_numpy(Rs[d + 2])
            sp = torch.from_numpy(spyR[d + 2].astype(np.float32))
            ret = (w[:, :-1] * ra).sum(1) + w[:, -1] * sp - costo
            cap = torch.cumsum(torch.log1p(ret.clamp(min=-0.9)), 0)
            caida = torch.exp(cap) / torch.exp(torch.cummax(cap, 0).values) - 1
            loss = loss + 5.0 * (-caida).mean() * 100                # las caídas fuertes se castigan
        if devolver_tensor:
            return loss
        if not medir:
            opt.zero_grad(); loss.backward(); opt.step()
        return float(loss.detach())
    aprender.__wrapped__ = _aprender

    # infancia (solo al nacer)
    t0 = time.time()
    for ep in range(epocas_infancia if estado is None else 0):
        for i0 in rng.permutation(np.arange(w0, w1 - 2 - bloque))[: (w1 - w0) // bloque]:
            aprender(np.arange(i0, i0 + bloque))
    print(f"  red continua: {'sigue viva' if estado is not None else 'infancia lista'} ({epocas_infancia if estado is None else 0} repasos de {w1 - w0} días, {time.time() - t0:.0f}s)", flush=True)
    # vida: decide cada día y aprende de lo que ya pasó
    fin = tr_list[-1][1]
    t0 = time.time()

    # EL ÁREA DE APRENDIZAJE: decide podas y crecimientos mirando la historia de cada neurona desde que nació.
    # Cada noche la red mide, neurona por neurona, cuánto ayuda (cuánto más se equivocaría sin ella) y, para las que
    # están por nacer, cuánto ayudarían. Eso se suma en la historia de cada una. El área aprende sola cuánto se
    # puede confiar en una historia corta: compara lo que mostraba una neurona de joven con lo que terminó
    # mostrando de vieja. Poda solo a las que, con lo aprendido, no van a servir, y hace nacer a las que sí.
    A_, H_ = net.vivas.shape
    reg = {"n": np.zeros((A_, H_)), "s1": np.zeros((A_, H_)), "s2": np.zeros((A_, H_))}
    fotos = [[{} for _ in range(H_)] for _ in range(A_)]           # lo que mostraba cada neurona a los 1, 2, 4, 8... días
    escala_hist = []
    juez = torch.nn.Sequential(torch.nn.Linear(3, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    with torch.no_grad():
        juez[2].weight.zero_(); juez[2].bias.zero_()             # nace sin saber nada: no poda ni hace crecer hasta que aprende
    opt_juez = torch.optim.Adam(juez.parameters(), lr=3e-3)
    ultimo_cambio = {}
    if estado is not None and "area_aprendizaje" in estado:
        e_ = estado["area_aprendizaje"]
        juez.load_state_dict(e_["juez"]); reg = {k: np.array(v) for k, v in e_["reg"].items()}
        fotos = e_["fotos"]; escala_hist = list(e_["escala"])

    def crecer_registros(h_nuevo):
        nonlocal fotos
        for k in reg:
            reg[k] = np.pad(reg[k], ((0, 0), (0, h_nuevo - reg[k].shape[1])))
        for fa in fotos:
            fa.extend({} for _ in range(h_nuevo - len(fa)))

    def resumen(n, s1, s2, esc):                                  # lo que muestra una historia: promedio, duda, edad
        m = s1 / np.maximum(n, 1)
        sd = np.sqrt(np.maximum(s2 / np.maximum(n, 1) - m ** 2, 0)) / np.sqrt(np.maximum(n, 1))
        return np.stack([np.tanh(m / esc), np.tanh(sd / esc), np.log1p(n) / 8], -1).astype(np.float32)

    def efecto_neuronas(d, hoy):
        """Para cada neurona (viva o por nacer) de cada área: cuánto cambiaría el error de la red si se prende o se
        apaga. Sale del gradiente del error respecto a cada neurona, en días cuyo resultado ya se conoce."""
        vivas0 = net.vivas
        net.vivas = vivas0.clone().requires_grad_(True)
        net.eval()
        with torch.enable_grad():
            err = aprender.__wrapped__(d, hoy, False, medir=True, devolver_tensor=True)
            gr = torch.autograd.grad(err, net.vivas, allow_unused=True)[0] if err is not None else None
        net.vivas = vivas0
        opt.zero_grad()
        return (np.zeros(tuple(vivas0.shape)) if gr is None else gr.numpy()), (0.0 if err is None else float(err))

    def noche(t):
        nonlocal net, opt
        fecha = str(fechas[t].date()) if fechas is not None else str(t)
        g = net.gate_prom.numpy() if net.gate_prom is not None else np.ones(len(areas) - 1) / (len(areas) - 1)
        G, err = efecto_neuronas(np.arange(t - 2 - bloque + 1, t - 2 + 1), t)
        V = net.vivas.numpy() > 0
        # ayuda de hoy: viva = cuánto más se equivocaría si se apaga (-G); por nacer = cuánto menos si se prende (-G)
        h = -G
        escala_hist.append(float(np.abs(h).mean()) + 1e-12)
        esc = float(np.mean(escala_hist))
        reg["n"] += 1; reg["s1"] += h; reg["s2"] += h ** 2
        # guarda cómo se veía cada neurona a los 1, 2, 4, 8... días, para después saber qué tan confiable era
        R = resumen(reg["n"], reg["s1"], reg["s2"], esc)
        X, Yj = [], []
        for a in range(R.shape[0]):
            for j in range(R.shape[1]):
                n_ = int(reg["n"][a, j])
                if n_ & (n_ - 1) == 0:
                    fotos[a][j][n_] = R[a, j].tolist()
                actual = float(R[a, j, 0])
                for edad, f in fotos[a][j].items():
                    if int(edad) * 2 <= n_:                      # lo que mostraba de joven -> lo que muestra ahora
                        X.append(f); Yj.append(actual)
        if X:                                                     # el área aprende qué tan confiable es una historia corta
            X = torch.tensor(X); Yj = torch.tensor(Yj).unsqueeze(1)
            loss_j = ((juez(X) - Yj) ** 2).mean()
            opt_juez.zero_grad(); loss_j.backward(); opt_juez.step()
        with torch.no_grad():
            futuro = juez(torch.from_numpy(R)).squeeze(-1).numpy()  # lo que cree que va a mostrar cada neurona
        # decide: poda a las vivas que no van a servir; hace nacer a las por nacer que sí van a servir
        necesita = 0
        with torch.no_grad():
            for a in range(len(areas)):
                viv = np.where(V[a])[0]; mue = np.where(~V[a])[0]
                malas = viv[futuro[a, viv] < 0]
                if len(malas) >= len(viv):                       # nunca deja un área sin neuronas
                    malas = malas[np.argsort(futuro[a, malas])][:len(viv) - 1]
                buenas = mue[futuro[a, mue] > 0]
                for j in malas:
                    net.vivas[a, j] = 0.0
                for j in buenas:
                    net.vivas[a, j] = 1.0
                for j in np.r_[malas, buenas].astype(int):       # empieza una historia nueva
                    for k in reg:
                        reg[k][a, j] = 0.0
                    fotos[a][j] = {}
                if len(malas):
                    eventos.append({"fecha": fecha, "tipo": "poda", "area": areas[a], "n": int(len(malas))})
                if len(buenas):
                    eventos.append({"fecha": fecha, "tipo": "crece", "area": areas[a], "n": int(len(buenas))})
                if len(malas) or len(buenas):
                    ultimo_cambio[a] = t
                necesita = max(necesita, 4 - int((net.vivas[a] == 0).sum()))
        if necesita > 0:                                          # sin límite: siempre hay lugar para que nazcan
            h_ = net.vivas.shape[1]
            net = expandir_red(net, nf, Y.shape[2], h_ + -(-necesita // 4) * 4)
            opt = torch.optim.Adam(list(net.parameters()) + [tengo_peso], lr=LR, weight_decay=1e-4)
            crecer_registros(net.vivas.shape[1])
        if (t - p0) % 5 == 0:
            historia.append({"fecha": fecha, "neuronas": {areas[a]: int(net.vivas[a].sum()) for a in range(len(areas))},
                             "peso": {areas[a]: round(float(g[a]), 3) for a in range(len(areas) - 1)}})

    for t in range(p0, fin + 1):
        net.eval()
        with torch.no_grad():
            W[t] = pesos(np.array([t]), torch.from_numpy(W[t - 1]))[0].numpy()
        conocido = t - 2                                           # último día con algún resultado conocido
        # de día: aprende de lo reciente (en los plazos que ya se conocen)
        if MODO_CONTINUA == "congelada":
            continue
        perdidas.append(aprender(np.arange(conocido - bloque + 1, conocido + 1), hoy=t))
        # el hipocampo guarda el recuerdo de hace 21 días, ya con su resultado: un acierto o un error grande
        # (o un día de caída del mercado) es un recuerdo importante
        dm = t - 23
        if dm >= p0:
            r21 = float((W[dm, :-1] * Yh[dm, :, k21]).sum())
            imp = abs(r21) + (abs(float(spyh[dm, k21])) if spyh[dm, k21] < -0.05 else 0.0)
            mem_dias.append(dm); mem_imp.append(imp + 1e-4)
        # de noche (cada fin de semana): duerme y repasa: recuerdos importantes y otros al azar de toda la historia
        if (t - p0) % 5 == 4:
            for j in range(3 * pasos_dia):
                if j % 2 == 0 and len(mem_dias) > 10:
                    pr = np.array(mem_imp); pr = pr / pr.sum()
                    c = mem_dias[int(rng.choice(len(mem_dias), p=pr))]
                    i0 = int(np.clip(c - bloque // 2, w0 + 1, conocido - bloque))
                else:
                    i0 = int(rng.integers(w0 + 1, conocido - bloque + 1))
                aprender(np.arange(i0, i0 + bloque), hoy=t)
        if (t - p0) % cada_noche == cada_noche - 1 and MODO_CONTINUA == "normal":
            noche(t)
        if (t - p0) % 250 == 0:
            print(f"  red continua: día {t - p0} de {fin - p0}, {time.time() - t0:.0f}s, "
                  f"valora lo que tiene: {float(tengo_peso.detach()):+.2f}", flush=True)
    if MODO_CONTINUA == "normal":
        noche(fin)
    try:
        with open(archivo, "w") as fh:
            json.dump({"areas": areas, "maximo": int(net.vivas.shape[1]), "eventos": eventos, "historia": historia,
                       "objetivo": objetivo}, fh, ensure_ascii=False)
        print(f"  red continua: {len([e for e in eventos if e['tipo'] == 'crece'])} crecimientos, "
              f"{len([e for e in eventos if e['tipo'] == 'poda'])} podas; neuronas al final: {historia[-1]['neuronas']}")
    except Exception as ex:
        print("  no pude guardar el esquema de la red:", ex)
    global ESTADO_RED
    if fe is not None and tickers is not None:
        a_ = max(0, fin - 400)
        ESTADO_RED = {"red": net.state_dict(), "vivas": net.vivas.clone(), "tengo": tengo_peso.detach().clone(),
                      "opt": opt.state_dict(), "mu": mu, "sd": sd, "eventos": eventos, "historia": historia,
                      "mem_fechas": [fe[d] for d in mem_dias], "mem_imp": list(mem_imp), "perdidas": perdidas[-100:],
                      "W": pd.DataFrame(W[a_:fin + 1], index=fe[a_:fin + 1],
                                        columns=[tickers[i] for i in sel] + ["SPY"]),
                      "ultimo": fe[fin], "areas": areas, "nf": nf, "objetivo": objetivo,
                      "hid": int(net.vivas.shape[1]),
                      "area_aprendizaje": {"juez": juez.state_dict(), "reg": {k: v.tolist() for k, v in reg.items()},
                                           "fotos": fotos, "escala": escala_hist[-5000:]}}
    Wf = np.zeros((T, N + 1), dtype=np.float32)
    Wf[:, sel] = W[:, :-1]
    Wf[:, -1] = W[:, -1]
    return Wf


def informe_continuo(W, R, spyR, tr_list, fechas, costo_bps=5.0):
    """¿Va acertando más con el tiempo? Año por año: % de días que le ganó a SPY y cuánto le ganó."""
    Rn = np.nan_to_num(R)
    dias = np.concatenate([np.arange(a, min(b, len(spyR) - 3) + 1) for a, b in tr_list])
    giro = np.r_[0.0, np.abs(np.diff(W, axis=0)).sum(1)]
    net = np.array([(W[t, :-1] * Rn[t + 2]).sum() + W[t, -1] * spyR[t + 2] - costo_bps * 1e-4 * giro[t] for t in dias])
    spy = spyR[dias + 2]
    ex = net - spy
    print("\nRED CONTINUA — ¿va acertando más con el tiempo? (año por año, días que nunca vio)")
    print(f"  {'año':>6}{'gana días':>11}{'le ganó a SPY':>15}{'en SPY':>8}{'cambia/día':>12}")
    años = np.array([fechas[t].year for t in dias])
    for a in sorted(set(años)):
        m = años == a
        print(f"  {a:>6}{(ex[m] > 0).mean() * 100:>10.0f}%{(np.prod(1 + net[m]) / np.prod(1 + spy[m]) - 1) * 100:>14.1f}%"
              f"{W[dias[m], -1].mean() * 100:>7.0f}%{giro[dias[m]].mean() / 2 * 100:>11.0f}%")
    tot = np.prod(1 + net) ** (252 / len(net)) - 1
    ts = np.prod(1 + spy) ** (252 / len(spy)) - 1
    rel = np.cumprod(1 + net) / np.cumprod(1 + spy)
    g21 = (rel[21:] / rel[:-21] > 1).mean()
    print(f"  TOTAL: {tot * 100:.1f}%/año vs SPY {ts * 100:.1f}%/año · gana {(ex > 0).mean() * 100:.0f}% de los días · "
          f"gana {g21 * 100:.0f}% de los meses · peor vs SPY {(rel / np.maximum.accumulate(rel) - 1).min() * 100:.1f}%")


def entrenar_bloque(Fn, Ys, dias_tr, dias_va, seed, epochs, batch_dias=8, paciencia=8, frac=1.0,
                    objetivo="ranking", inicial=None):
    import torch
    import torch.nn as nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = crear_red_bloque(Fn.shape[2], Ys.shape[2], hid=NEURONAS, n_precio=NF_PRECIO, grupos=GRUPOS, grafo=GRAFO)
    lr = LR
    if inicial is not None:                         # madurar: sigue desde lo que ya sabía, aprende más suave
        net.load_state_dict(inicial)
        lr = LR * 0.5
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    lossf = nn.HuberLoss(delta=1.0)
    if objetivo in ("portafolio", "alfa"):
        lossf = perdida_portafolio
        batch_dias, frac = 24, 1.0                  # hacen falta varios días para medir variabilidad
    if RED_DECIDE:
        lossf = perdida_decide
        batch_dias, frac = 24, 1.0
    mejor, estado, malas, ep_mejor = np.inf, None, 0, 0

    for ep in range(epochs):
        net.train()
        perm = rng.permutation(len(dias_tr))[:max(batch_dias, int(len(dias_tr) * frac))]
        if RED_DECIDE:                              # lotes de días seguidos (para medir lo que cambia cada día)
            inicios = rng.permutation(max(1, len(dias_tr) - batch_dias))
            perm = np.concatenate([np.arange(i0, min(i0 + batch_dias, len(dias_tr))) for i0 in inicios[:len(dias_tr) // batch_dias]])
        for i in range(0, len(perm), batch_dias):
            d = dias_tr[perm[i:i + batch_dias]]
            opt.zero_grad()
            lossf(net(lote_bloque(Fn, d)), torch.from_numpy(Ys[d])).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        tot = 0.0
        with torch.no_grad():
            paso = len(dias_va) if (objetivo in ("portafolio", "alfa") or RED_DECIDE) else 16
            for i in range(0, len(dias_va), paso):
                d = dias_va[i:i + paso]
                tot += lossf(net(lote_bloque(Fn, d)), torch.from_numpy(Ys[d])).item() * len(d)
        vl = tot / len(dias_va)
        if vl < mejor - 1e-5:
            mejor, malas, ep_mejor = vl, 0, ep + 1
            estado = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            malas += 1
            if malas >= paciencia:
                break
    if estado is not None:          # si la validación nunca dio un número (muy pocos días), queda la última
        net.load_state_dict(estado)
    net.eval()
    return net, ep_mejor, mejor


def predecir_bloque(net, Fn, dias):
    import torch
    out, pesos = [], []
    with torch.no_grad():
        for i in range(0, len(dias), 16):
            d = dias[i:i + 16]
            out.append(net(lote_bloque(Fn, d)).numpy())
            if net.gate_prom is not None:
                pesos.append(net.gate_prom.numpy() * len(d))
    if pesos:
        GATES_LOG.append(np.sum(pesos, axis=0) / len(dias))
    return np.concatenate(out, axis=0)                 # [días, acciones, horizontes]


# ----------------------------------------------------------------------------
# WALK-FORWARD
# ----------------------------------------------------------------------------
def tramos(T, hmax):
    gap = hmax + 2
    t_min = LOOKBACK + WARMUP
    t_max = T - 2 - hmax
    a = t_min + TRAIN_DAYS + gap
    out = []
    while a + TEST_DAYS - 1 <= t_max:
        out.append((a, a + TEST_DAYS - 1))
        a += TEST_DAYS
    return out, gap


def con_histeresis(crudo, dias=5):
    """Solo cambia de nivel si el nivel nuevo se mantiene 'dias' seguidos (igual que la regla fija)."""
    out = crudo.copy()
    actual, racha = crudo[0], 0
    for t in range(len(crudo)):
        if crudo[t] != actual:
            racha += 1
            if racha >= dias:
                actual, racha = crudo[t], 0
        else:
            racha = 0
        out[t] = actual
    return out


def expo_red_mercado(tr_list, gap, h=21, lam=10.0):
    """Red de mercado (uso 1): con la economía, la sociedad y la tendencia de SPY predice el retorno de SPY
    a h días, y con eso decide cuánto invertir: 100% si espera que suba, 50% si espera que baje (mismos
    niveles que la regla fija). Para cada tramo aprende SOLO con días anteriores al tramo (menos el
    embargo), con todo el historial disponible antes (más ciclos). Modelo lineal con penalización (ridge):
    pocas variables y pocos ciclos, así se evita que memorice."""
    T = XMKT.shape[0]
    y_all = SPY_FWD[:, HORIZONTES.index(h)]
    pred = np.full(T, np.nan)
    for a, b in tr_list:
        tr = np.arange(252, max(252, a - gap))
        tr = tr[np.isfinite(y_all[tr])]
        if len(tr) < 250:
            continue
        mu, sd = XMKT[tr].mean(0), XMKT[tr].std(0) + 1e-9
        X = (XMKT[tr] - mu) / sd
        yc = y_all[tr] - y_all[tr].mean()
        w = np.linalg.solve(X.T @ X + lam * len(tr) * np.eye(X.shape[1]) / 100, X.T @ yc)
        te = np.arange(a, b + 1)
        pred[te] = ((XMKT[te] - mu) / sd) @ w + y_all[tr].mean()
    crudo = np.where(np.isnan(pred), np.nan, np.where(pred > 0, 1.0, 0.5))
    expo = np.where(np.isnan(crudo), EXPO, crudo)
    expo = con_histeresis(expo)
    ok = np.isfinite(pred) & np.isfinite(y_all)
    if ok.any():
        acierto = ((pred[ok] > 0) == (y_all[ok] > 0)).mean()
        print(f"\nRed de mercado (predice SPY a {h} días con economía y tendencia): acierta la dirección "
              f"{acierto * 100:.0f}% de los días de prueba (SPY sube en {np.mean(y_all[ok] > 0) * 100:.0f}% de ellos); "
              f"invertido en promedio {expo[ok].mean() * 100:.0f}% (regla fija: {EXPO[ok].mean() * 100:.0f}%)")
    return expo


def objetivo_relativo(Y):
    """Lo que la red aprende: cada día, qué acciones rinden más o menos que las demás.
    Se resta el promedio de ese día y se divide por la dispersión de ese día (puntaje z).
    Así la red no gasta capacidad en adivinar hacia dónde va todo el mercado, solo en ordenar
    las acciones. Usa solo información del mismo día, no mezcla días."""
    Yr = np.full(Y.shape, np.nan)
    for t in range(Y.shape[0]):
        y = Y[t]                                   # [acciones, horizontes]
        if not np.isfinite(y).all():
            continue
        sd = y.std(axis=0)
        sd[sd < 1e-12] = 1.0
        Yr[t] = (y - y.mean(axis=0)) / sd
    return np.clip(Yr, -5, 5).astype(np.float32)


def correr_walk_forward(F, Y, tr_list, gap, seeds, epochs, modelo="fila", frac=1.0, objetivo="ranking"):
    T, N, H = Y.shape
    pred = np.full((T, N, H), np.nan)
    val_len = int(TRAIN_DAYS * VAL_FRAC)
    for k, (a, b) in enumerate(tr_list, 1):
        if TRAMOS and not (TRAMOS[0] <= k <= TRAMOS[1]):
            continue                                # otro trabajo entrena este tramo (--tramos)
        t_fin = a - gap - 1
        t_ini = t_fin - TRAIN_DAYS + 1
        v_ini = t_fin - val_len + 1
        fit_fin = v_ini - gap - 1

        mu = F[t_ini:t_fin + 1].reshape(-1, F.shape[2]).mean(axis=0)
        sd = F[t_ini:t_fin + 1].reshape(-1, F.shape[2]).std(axis=0) + 1e-8
        Fn = np.clip((F - mu) / sd, -5, 5).astype(np.float32)
        if modelo != "bloque" and NF_PRECIO:
            Fn = np.ascontiguousarray(Fn[:, :, :NF_PRECIO])   # la red por fila no usa fundamentales

        tr = muestras(Y, t_ini, fit_fin)
        va = muestras(Y, v_ini, t_fin)
        Ys = objetivo_relativo(Y)
        if modelo == "bloque" and objetivo == "portafolio":
            # retorno real por sobre SPY (no el puntaje ordenado): es lo que se quiere ganar
            Yp = np.where(np.isfinite(Ys), np.clip(np.nan_to_num(Y), -0.5, 0.5), np.nan).astype(np.float32)
        elif modelo == "bloque" and objetivo == "alfa":
            # ganancia por ELEGIR BIEN: lo que rindió cada acción menos lo que 'debía' rendir por su
            # beta (riesgo de mercado). Comprar acciones de beta alto en un mercado que sube ya no suma.
            ya = Y + (1.0 - BETA_T)[:, :, None] * SPY_FWD[:, None, :]
            Yp = np.where(np.isfinite(Ys), np.clip(np.nan_to_num(ya), -0.5, 0.5), np.nan).astype(np.float32)
        else:
            Yp = Ys

        if modelo == "bloque" and FILTRO is not None and FILTRO[t_fin].sum() >= 30:
            # solo las acciones que pasan los filtros el último día de entrenamiento (sin mirar adelante)
            def entrenar_sel(sel, nombre):
                print(f"  tramo {k} [{nombre}]: {len(sel)} de {N} acciones", flush=True)
                Fs = np.ascontiguousarray(Fn[:, sel])
                Yps, Yss = np.ascontiguousarray(Yp[:, sel]), Ys[:, sel]
                d_tr = np.arange(t_ini, fit_fin + 1)
                d_tr = d_tr[np.isfinite(Yss[d_tr]).all(axis=(1, 2))]
                d_va = np.arange(v_ini, t_fin + 1)
                d_va = d_va[np.isfinite(Yss[d_va]).all(axis=(1, 2))]
                d_te = np.arange(a, b + 1)
                acum_b = np.zeros((len(d_te), len(sel), H))
                if MADURAR:
                    # como un niño: no nace de nuevo en cada tramo. Parte de lo que sabía y aprende lo nuevo
                    # repasando recuerdos del pasado (incluidas las crisis), así no olvida
                    viejos = np.arange(int(-OFFS.min()), t_ini)
                    viejos = viejos[np.isfinite(Yss[viejos]).all(axis=(1, 2))]
                    if len(viejos):            # repaso: la mitad de una ventana, elegida al azar del pasado
                        rep_ = np.random.default_rng(k).choice(viejos, min(len(viejos), TRAIN_DAYS // 2), replace=False)
                        d_tr = np.sort(np.concatenate([rep_, d_tr]))
                for s_ in range(seeds):
                    t0 = time.time()
                    previa = RED_PREVIA.get((nombre, s_)) if MADURAR else None
                    net, ep, vl = entrenar_bloque(Fs, Yps, d_tr, d_va, seed=SEMILLA0 + s_,
                                                  epochs=min(epochs, 15) if previa is not None else epochs,
                                                  frac=frac, objetivo=objetivo, inicial=previa)
                    if MADURAR:
                        RED_PREVIA[(nombre, s_)] = {k_: v_.clone() for k_, v_ in net.state_dict().items()}
                    acum_b += predecir_bloque(net, Fs, d_te)
                    print(f"  tramo {k}/{len(tr_list)} [{nombre}] semilla {s_}: {len(d_tr)} días, "
                          f"mejor época {ep}, pérdida val {vl:.4f}, {time.time() - t0:.0f}s", flush=True)
                bloque_p = np.full((b - a + 1, N, H), -1e3)    # las que no están: al fondo
                bloque_p[:, sel] = acum_b / seeds
                if REFUGIO and nombre == "una red, todas" and 21 in HORIZONTES:
                    # red de refugios: la misma red, pero aprende SOLO de los días en que el mercado (o
                    # tecnología) cayó en los 21 días siguientes. Así descubre sola qué acciones suben, o
                    # caen menos, en las caídas. Usa solo días pasados del tramo (sin mirar el futuro de la prueba).
                    base_ = (SPY_FWD if REFUGIO == "spy" else XLK_FWD)[:, HORIZONTES.index(21)]
                    cae = np.nan_to_num(base_, nan=0.0) < 0
                    r_tr = d_tr[cae[d_tr]] if cae[d_tr].sum() >= 40 else d_tr   # pocos días de caída: usa todos
                    r_va = d_va[cae[d_va]] if cae[d_va].sum() >= 20 else d_va
                    acum_r = np.zeros_like(acum_b)
                    for s_ in range(SEEDS_REFUGIO):
                        t0 = time.time()
                        net, ep, vl = entrenar_bloque(Fs, Yps, r_tr, r_va, seed=SEMILLA0 + 100 + s_,
                                                      epochs=epochs, frac=frac, objetivo=objetivo)
                        acum_r += predecir_bloque(net, Fs, d_te)
                        print(f"  tramo {k}/{len(tr_list)} [refugios {REFUGIO}] semilla {s_}: {len(r_tr)} días de caída, "
                              f"mejor época {ep}, pérdida val {vl:.4f}, {time.time() - t0:.0f}s", flush=True)
                    CARRIL_P.setdefault("ref", np.full((T, N, H), -1e3))[a:b + 1, sel] = acum_r / SEEDS_REFUGIO
                return bloque_p

            pred[a:b + 1] = entrenar_sel(np.arange(N) if RED_DECIDE else np.where(FILTRO[t_fin])[0], "una red, todas")
            if REBOTE_REAL and CALIDAD is not None and 5 in HORIZONTES:
                # rebote real: aprende de las empresas de calidad SIN el filtro de tendencia (incluye las
                # que cayeron); al elegir, solo se miran las que están bajo su promedio de 200 días
                sel_r = np.where(PRECIO_OK[t_fin] & AL_DIA[t_fin] & CALIDAD[t_fin])[0]
                Fs = np.ascontiguousarray(Fn[:, sel_r])
                Yps, Yss = np.ascontiguousarray(Yp[:, sel_r]), Ys[:, sel_r]
                d_tr = np.arange(t_ini, fit_fin + 1)
                d_tr = d_tr[np.isfinite(Yss[d_tr]).all(axis=(1, 2))]
                d_va = np.arange(v_ini, t_fin + 1)
                d_va = d_va[np.isfinite(Yss[d_va]).all(axis=(1, 2))]
                d_te = np.arange(a, b + 1)
                acum_r = np.zeros((len(d_te), len(sel_r), H))
                for s_ in range(SEEDS_REFUGIO):
                    t0 = time.time()
                    net, ep, vl = entrenar_bloque(Fs, Yps, d_tr, d_va, seed=SEMILLA0 + 200 + s_,
                                                  epochs=epochs, frac=frac, objetivo=objetivo)
                    acum_r += predecir_bloque(net, Fs, d_te)
                    print(f"  tramo {k}/{len(tr_list)} [rebote real] semilla {s_}: {len(sel_r)} acciones, "
                          f"mejor época {ep}, pérdida val {vl:.4f}, {time.time() - t0:.0f}s", flush=True)
                CARRIL_P.setdefault("reb", np.full((T, N, H), -1e3))[a:b + 1, sel_r] = acum_r / SEEDS_REFUGIO
            if CALIDAD is not None and CRECIMIENTO is not None and not CARRILES_OFF:
                cal = np.where(FILTRO[t_fin] & CALIDAD[t_fin])[0]
                cre = np.where(FILTRO[t_fin] & CRECIMIENTO[t_fin] & ~CALIDAD[t_fin])[0]
                for nom, sel_, destino in (("red calidad", cal, "cal"), ("red crecimiento", cre, "cre")):
                    if len(sel_) >= 20:
                        CARRIL_P.setdefault(destino, np.full((T, N, H), -1e3))[a:b + 1] = entrenar_sel(sel_, nom)
                    else:
                        print(f"  tramo {k} [{nom}]: solo {len(sel_)} acciones, no alcanza para entrenar")
            continue

        if modelo == "bloque":
            dias_tr = np.arange(t_ini, fit_fin + 1)
            dias_tr = dias_tr[np.isfinite(Ys[dias_tr]).all(axis=(1, 2))]
            dias_va = np.arange(v_ini, t_fin + 1)
            dias_va = dias_va[np.isfinite(Ys[dias_va]).all(axis=(1, 2))]
            dias_te = np.arange(a, b + 1)
            acum_b = np.zeros((len(dias_te), N, H))
            for s in range(seeds):
                t0 = time.time()
                net, ep, vl = entrenar_bloque(Fn, Yp, dias_tr, dias_va, seed=SEMILLA0 + s, epochs=epochs, frac=frac,
                                              objetivo=objetivo)
                acum_b += predecir_bloque(net, Fn, dias_te)
                print(f"  tramo {k}/{len(tr_list)} semilla {s}: {len(dias_tr)} días de entrenamiento, "
                      f"mejor época {ep}, pérdida val {vl:.4f}, {time.time() - t0:.0f}s", flush=True)
            pred[a:b + 1] = acum_b / seeds
            continue

        ts_te = np.repeat(np.arange(a, b + 1), N).astype(np.int64)
        ns_te = np.tile(np.arange(N), b - a + 1).astype(np.int64)
        acum = np.zeros((len(ts_te), H))
        for s in range(seeds):
            t0 = time.time()
            net, ep, vl = entrenar(Fn, Ys, tr, va, seed=SEMILLA0 + s, epochs=epochs)
            acum += predecir(net, Fn, ts_te, ns_te)
            print(f"  tramo {k}/{len(tr_list)} semilla {s}: {len(tr[0])} muestras, "
                  f"mejor época {ep}, pérdida val {vl:.4f}, {time.time() - t0:.0f}s", flush=True)
        pred[ts_te, ns_te, :] = acum / seeds
    return pred


# ----------------------------------------------------------------------------
# SIMULACIÓN DE OPERACIÓN CON COSTOS
# ----------------------------------------------------------------------------
def rango(x):
    return np.argsort(np.argsort(x)).astype(float)


def spearman(a, b):
    ra, rb = rango(a), rango(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def estadisticas(r):
    r = np.asarray(r, dtype=float)
    ann = r.mean() * 252
    vol = r.std(ddof=1) * np.sqrt(252)
    eq = np.cumprod(1 + r)
    dd = float((eq / np.maximum.accumulate(eq) - 1).min())
    return {"ann": ann, "vol": vol, "sharpe": ann / vol if vol > 0 else np.nan, "dd": dd}


def betas_rodantes(R, spyR, W=120):
    """Beta de cada acción contra SPY con los últimos W días hasta HOY (sin mirar adelante)."""
    r = pd.DataFrame(R)
    m = pd.Series(spyR)
    cov = r.rolling(W, min_periods=60).cov(m)
    var = m.rolling(W, min_periods=60).var()
    beta = cov.div(var, axis=0).values
    return np.clip(np.nan_to_num(beta, nan=1.0), 0.2, 3.0)


def simular(pred_h, R, spyR, h, modo, tr_list, k, cost_bps, borrow, beta=None):
    """modo: long | short (solo diagnóstico) | ls (compras y ventas del mismo tamaño) |
    lsn (compras y ventas con beta total cero: la pierna vendida se escala para que el
    mercado no empuje el resultado)."""
    T, N = pred_h.shape
    W = np.zeros((T, N))
    for t in range(T):
        p = pred_h[t]
        if np.isnan(p).any():
            continue
        if modo == "todas":                  # comparación: todas las acciones a partes iguales
            W[t] = 1.0 / N
            continue
        if modo == "pesos":                  # el portafolio que armó la red (softmax de sus puntajes)
            e = np.exp(p - p.max())
            W[t] = e / e.sum()
            continue
        orden = np.argsort(p)
        if modo == "short":                  # solo diagnóstico: la canasta que la red menos quiere
            W[t, orden[:k]] = 1.0 / k
            continue
        W[t, orden[-k:]] = 1.0 / k
        if modo == "ls":
            W[t, orden[:k]] = -1.0 / k
        elif modo == "lsn":
            bl = beta[t, orden[-k:]].mean()
            bs = beta[t, orden[:k]].mean()
            W[t, orden[:k]] = -(bl / bs) / k
    gross_t = np.abs(W).sum(axis=1)
    short_t = -np.where(W < 0, W, 0.0).sum(axis=1)
    es_ls = modo in ("ls", "lsn")

    brutos, netos, spys, por_tramo = [], [], [], []
    for a, b in tr_list:
        dias = np.arange(a + h + 1, b + 2)
        pnl = np.zeros(len(dias))
        g = np.zeros(len(dias))
        sh = np.zeros(len(dias))
        for lag in range(2, h + 2):
            pnl += (W[dias - lag] * R[dias]).sum(axis=1) / h
            g += gross_t[dias - lag] / h
            sh += short_t[dias - lag] / h
        costo = 2.0 * cost_bps * 1e-4 * g / h
        borr = borrow / 252.0 * sh if es_ls else 0.0
        neto = pnl - costo - borr
        brutos.append(pnl)
        netos.append(neto)
        spys.append(spyR[dias])
        por_tramo.append(float(np.prod(1 + neto) - 1))
    return np.concatenate(brutos), np.concatenate(netos), np.concatenate(spys), por_tramo


def veredicto(por_tramo, st_neto, st_spy):
    pos = sum(1 for x in por_tramo if x > 0)
    ok = pos > len(por_tramo) / 2 and st_neto["ann"] > 0 and st_neto["sharpe"] > st_spy["sharpe"]
    return ok, pos


# ----------------------------------------------------------------------------
# PRINCIPAL
# ----------------------------------------------------------------------------
SEMILLA0 = 0   # primera semilla (con '--seeds 5@10' se usan las semillas 10..14)


def leer_semillas(txt):
    global SEMILLA0
    n, _, base = str(txt).partition("@")
    SEMILLA0 = int(base or 0)
    return int(n)


def crear_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo", choices=["ruido", "senal", "cruzada", "calidad"],
                    help="usar datos inventados para probar el sistema")
    ap.add_argument("--modelo", type=str.lower, choices=["fila", "bloque", "ambos"], default="bloque",
                    help="fila: una GRU por acción; bloque: la red ve todas las acciones a la vez")
    ap.add_argument("--universo", type=str.lower, choices=["sp1500", "sp500", "top100"], default="sp1500",
                    help="sp500: todo el índice (Wikipedia); top100: lista corta")
    ap.add_argument("--sin-noticias", action="store_true", help="no usar la capa de noticias (FinBERT)")
    ap.add_argument("--sin-filtro", action="store_true", help="el gestor no usa el filtro de calidad")
    ap.add_argument("--liquidas", type=int, default=0,
                    help="quedarse solo con las N acciones más líquidas (y de precio >= 10 USD); 0 = sin filtro")
    ap.add_argument("--frac", type=float, default=0.5,
                    help="fracción de días de entrenamiento usada por época en la red en bloque (acelera)")
    ap.add_argument("--madurar", action="store_true",
                    help="la red no nace de nuevo en cada tramo: sigue desde lo que sabía y repasa toda su historia")
    ap.add_argument("--refugio", type=str.lower, choices=["spy", "tec"], default=None,
                    help="red de refugios: aprende solo de los días en que cae SPY (spy) o tecnología (tec)")
    ap.add_argument("--seeds-refugio", type=int, default=2, help="redes de refugio por tramo")
    ap.add_argument("--salud", action="store_true",
                    help="red de salud del mercado (amplitud, miedo, crédito) que decide cuánto invertir")
    ap.add_argument("--causas", action="store_true",
                    help="probar la red de causas de caída (todo el historial desde 1993, Yahoo)")
    ap.add_argument("--semilla-causas", type=int, default=0)
    ap.add_argument("--sobre-spy", action="store_true",
                    help="las redes aprenden a estar siempre sobre SPY (castigan solo los días bajo SPY)")
    ap.add_argument("--tramos", default=None, help="entrenar solo estos tramos (ej. 1-5) y guardar sus predicciones")
    ap.add_argument("--objetivo-continua", default="rico", choices=["rico", "spy"],
                    help="rico = el mejor inversionista (crecer sin quebrar); spy = ganarle a SPY cada día")
    ap.add_argument("--historico", action="store_true",
                    help="sumar las acciones que salieron del S&P 500 en estos años, para aprender de sus fracasos")
    ap.add_argument("--modo-continua", default="normal", choices=["normal", "sin-jardinera", "congelada"])
    ap.add_argument("--continua", action="store_true",
                    help="una sola red que nace una vez y aprende cada día (sabe lo que tiene y aprende de sus errores)")
    ap.add_argument("--neuronas", type=int, default=32, help="neuronas por capa de la red (más = puede aprender más)")
    ap.add_argument("--red-decide", action="store_true",
                    help="una sola red decide todo cada día (acciones, pesos y cuánto en SPY), sin filtros ni reglas")
    ap.add_argument("--rebote-real", action="store_true",
                    help="rebotes con listado propio: empresas de calidad que cayeron bajo su promedio de 200 días")
    ap.add_argument("--alertas", action="store_true",
                    help="capa de alertas: señales de que una empresa se rompe (Munger invertido)")
    ap.add_argument("--grafo", action="store_true",
                    help="agrega a la red el mapa de conexiones: cada acción aprende de las que más se mueven como ella")
    ap.add_argument("--feed", type=str.lower, default="iex", choices=["iex", "sip"],
                    help="precios de Alpaca: iex (~8 años) o sip (todas las bolsas; más historia)")
    ap.add_argument("--guardar-pred", default=None, help="guarda las predicciones de la red grande (.npz)")
    ap.add_argument("--sumar-pred", default=None,
                    help="no entrena: promedia predicciones guardadas (a.npz,b.npz) = más redes sin pasar el límite de tiempo")
    ap.add_argument("--macro", type=str.lower, default="no", choices=["no", "mercado", "todo"],
                    help="sociología económica (FRED): 'mercado' = red que predice SPY y decide cuánto invertir; "
                         "'todo' = además como filosofía dentro de la red que elige acciones")
    ap.add_argument("--sin-relaciones", action="store_true",
                    help="no usar las variables de relación entre acciones (para comparar con y sin)")
    ap.add_argument("--objetivo", type=str.lower, choices=["alfa", "portafolio", "ranking"], default="portafolio",
                    help="portafolio: la red aprende a ganarle a SPY directamente; ranking: a ordenar acciones")
    ap.add_argument("--sin-gestor", action="store_true", help="no correr el gestor diario")
    ap.add_argument("--sin-carriles", action="store_true", help="no entrenar las dos redes por carril")
    ap.add_argument("--solo-gestor", action="store_true", help="correr solo el gestor diario (más rápido)")
    ap.add_argument("--max-sector", type=int, default=3, help="máximo de acciones por sector en la fila con límite")
    ap.add_argument("--candidatas", type=int, default=20,
                    help="cuántas de las mejores de 'Todas juntas' revisa el gestor cada día")
    ap.add_argument("--sin-fundamentales", action="store_true",
                    help="no usar cifras de la SEC (capas de Buffett, Graham, Lynch, Kiyosaki, Musk)")
    ap.add_argument("--horizontes", default=",".join(str(x) for x in HORIZONTES),
                    help="días de tenencia a evaluar, separados por coma (por defecto 1,3,5,21,63)")
    ap.add_argument("--sec-cache", default="fundamentales_sec.json")
    ap.add_argument("--years", type=float, default=8.0, help="años de historial a descargar")
    ap.add_argument("--k", type=int, default=10, help="acciones por lado en el portafolio")
    ap.add_argument("--cost-bps", type=float, default=5.0, help="costo por lado en puntos base (spread + slippage)")
    ap.add_argument("--borrow", type=float, default=0.01, help="costo anual de pedir prestadas acciones (0.01 = 1%%)")
    ap.add_argument("--seeds", type=leer_semillas, default="5",
                    help="redes por tramo (se promedian); '5@10' = 5 redes empezando en la semilla 10 "
                         "(para repetir la prueba con redes distintas)")
    ap.add_argument("--epochs", type=int, default=None,
                    help="máximo de épocas por red (por defecto 20 en fila, 60 en bloque)")
    ap.add_argument("--cache", default="barras_diarias.csv")
    ap.add_argument("--refresh", action="store_true", help="volver a descargar aunque exista el archivo guardado")
    ap.add_argument("--produccion", action="store_true",
                    help="entrenar la red grande con todo el historial y guardarla en modelo_red.pt (para operar)")
    ap.add_argument("--con-carriles", action="store_true", help="entrenar además las dos redes por carril")
    return ap


def preparar(args):
    """Baja y arma todos los datos (precios, SEC, compras de ejecutivos, filtros)."""
    global HORIZONTES, CARRILES_OFF
    import torch
    torch.set_num_threads(os.cpu_count() or 1)
    HORIZONTES = tuple(int(x) for x in args.horizontes.split(","))
    CARRILES_OFF = not args.con_carriles
    global MACRO, FEED, GRAFO, MADURAR, ALERTAS, SALUD, REFUGIO, SEEDS_REFUGIO
    GRAFO = getattr(args, "grafo", False)
    ALERTAS = getattr(args, "alertas", False)
    global SOBRE_SPY
    SOBRE_SPY = getattr(args, "sobre_spy", False)
    global CAUSAS, SEMILLA_CAUSAS
    CAUSAS = getattr(args, "causas", False)
    SEMILLA_CAUSAS = getattr(args, "semilla_causas", 0)
    SALUD = getattr(args, "salud", False)
    REFUGIO = getattr(args, "refugio", None)
    SEEDS_REFUGIO = getattr(args, "seeds_refugio", 2)
    global REBOTE_REAL, RED_DECIDE
    REBOTE_REAL = getattr(args, "rebote_real", False)
    RED_DECIDE = getattr(args, "red_decide", False)
    global NEURONAS
    NEURONAS = getattr(args, "neuronas", 32)
    global CONTINUA
    CONTINUA = getattr(args, "continua", False)
    global MODO_CONTINUA
    MODO_CONTINUA = getattr(args, "modo_continua", "normal")
    global HISTORICO
    HISTORICO = getattr(args, "historico", False)
    global OBJ_CONTINUA
    OBJ_CONTINUA = getattr(args, "objetivo_continua", "rico")
    global TRAMOS
    if getattr(args, "tramos", None):
        a_, b_ = args.tramos.split("-")
        TRAMOS = (int(a_), int(b_))
    MADURAR = getattr(args, "madurar", False)
    MACRO = getattr(args, "macro", "no")
    FEED = getattr(args, "feed", "iex")
    macro = None
    if MACRO != "no":
        print("Sociología económica: bajando datos de FRED...", flush=True)
        macro = descargar_fred()           # primero: si falla, se detiene aquí sin gastar horas

    if args.demo:
        print(f"MODO PRUEBA con datos inventados ({args.demo}).")
        p = datos_demo(args.demo)
    else:
        lista = obtener_universo(args.universo)
        if HISTORICO:
            sal = salidas_sp500(args.years)
            nuevas = [t for t in sal if t not in lista]
            print(f"Histórico: se suman {len(nuevas)} acciones que salieron del S&P 500 en estos {args.years} años")
            lista = lista + nuevas
        p = a_paneles(descargar_alpaca(args.years, args.cache, args.refresh, lista))
    p, tickers = limpiar(p)
    tickers = filtrar_liquidas(p, tickers, args.liquidas)
    fund = close_raw = insiders = noticias = None
    if not args.sin_fundamentales and (args.demo in (None, "calidad")):
        if args.demo:
            fund, close_raw = fund_demo(p, tickers)
        else:
            fund = descargar_fundamentales(tickers, args.sec_cache, args.refresh)
            insiders = descargar_insiders(tickers, p["close"].index[0], "insiders_sec.csv", args.refresh)
            if not args.sin_noticias:
                try:
                    noticias = descargar_noticias(tickers, p["close"].index[0], "noticias_tono.csv")
                except Exception as e:  # noqa: BLE001
                    print(f"Noticias: no se pudieron usar ({e}); esa capa queda fuera.")
            close_raw = a_paneles(descargar_alpaca(args.years, "barras_raw.csv", args.refresh, tickers,
                                                   raw=True))["close"]
    global TICKERS_ACT, FECHAS_ACT
    TICKERS_ACT = list(tickers)
    F, Y, R, spyR, fechas = construir(p, tickers, usar_rel=not args.sin_relaciones,
                                      fund=fund, close_raw=close_raw, insiders=insiders, noticias=noticias,
                                      macro=macro)
    FECHAS_ACT = list(fechas)
    return p, tickers, F, Y, R, spyR, fechas


def objetivo_portafolio(Y, Ys):
    """Lo que aprende la red grande: retorno real por sobre SPY (recortado)."""
    return np.where(np.isfinite(Ys), np.clip(np.nan_to_num(Y), -0.5, 0.5), np.nan).astype(np.float32)


def entrenar_produccion(args, F, Y, tickers, fechas, salida="modelo_red.pt"):
    """Entrena la red grande (la versión validada: portafolio, filtros, 21 días) con los datos más
    recientes y la guarda para que el paper trading la use. Mismo esquema que cada tramo de la prueba."""
    import torch
    T, N, H = Y.shape
    gap = max(HORIZONTES) + 2
    t_fin = T - 1 - gap                       # último día con el resultado futuro ya conocido
    t_ini = t_fin - TRAIN_DAYS + 1
    val_len = int(TRAIN_DAYS * VAL_FRAC)
    v_ini = t_fin - val_len + 1
    fit_fin = v_ini - gap - 1
    mu = F[t_ini:t_fin + 1].reshape(-1, F.shape[2]).mean(axis=0)
    sd = F[t_ini:t_fin + 1].reshape(-1, F.shape[2]).std(axis=0) + 1e-8
    Fn = np.clip((F - mu) / sd, -5, 5).astype(np.float32)
    Ys = objetivo_relativo(Y)
    Yp = objetivo_portafolio(Y, Ys)
    sel = np.where(FILTRO[t_fin])[0] if FILTRO is not None and FILTRO[t_fin].sum() >= 30 else np.arange(N)
    print(f"\nPRODUCCIÓN: entreno con datos hasta {fechas[t_fin].date()}, {len(sel)} acciones pasan los filtros.")
    Fs = np.ascontiguousarray(Fn[:, sel])
    Yps, Yss = np.ascontiguousarray(Yp[:, sel]), Ys[:, sel]
    d_tr = np.arange(t_ini, fit_fin + 1)
    d_tr = d_tr[np.isfinite(Yss[d_tr]).all(axis=(1, 2))]
    d_va = np.arange(v_ini, t_fin + 1)
    d_va = d_va[np.isfinite(Yss[d_va]).all(axis=(1, 2))]
    estados = []
    for s_ in range(args.seeds):
        t0 = time.time()
        net, ep, vl = entrenar_bloque(Fs, Yps, d_tr, d_va, seed=s_, epochs=args.epochs or 60, objetivo="portafolio")
        estados.append({k: v.clone() for k, v in net.state_dict().items()})
        print(f"  semilla {s_}: mejor época {ep}, pérdida val {vl:.4f}, {time.time() - t0:.0f}s", flush=True)
    torch.save({"estados": estados, "mu": mu, "sd": sd, "nf": F.shape[2], "H": H,
                "horizontes": list(HORIZONTES), "n_precio": NF_PRECIO, "grupos": GRUPOS, "grafo": GRAFO, "alertas": ALERTAS, "sobre_spy": SOBRE_SPY, "hid": NEURONAS,
                "acciones": [tickers[i] for i in sel], "entrenado_hasta": str(fechas[t_fin].date()),
                "creado": str(datetime.now(timezone.utc))}, salida)
    print(f"Modelo guardado en {salida} ({len(estados)} redes).")


def puntajes_red(ck, F, tickers, dias, h=21):
    """Puntaje de la red guardada para cada acción del modelo, en los días pedidos (horizonte h)."""
    import torch
    if F.shape[2] != ck["nf"]:
        raise ValueError(f"los datos tienen {F.shape[2]} variables y el modelo {ck['nf']}; hay que reentrenar")
    idx = [tickers.index(t) for t in ck["acciones"] if t in tickers]
    nombres = [tickers[i] for i in idx]
    Fn = np.clip((F[:, idx] - ck["mu"]) / ck["sd"], -5, 5).astype(np.float32)
    hi = ck["horizontes"].index(h)
    acum = np.zeros((len(dias), len(idx)))
    for est in ck["estados"]:
        net = crear_red_bloque(ck["nf"], ck["H"], hid=ck.get("hid", 32), n_precio=ck["n_precio"],
                               grupos=ck["grupos"], grafo=ck.get("grafo", False))
        net.load_state_dict(est)
        net.eval()
        acum += predecir_bloque(net, Fn, np.asarray(dias))[:, :, hi]
    return nombres, acum / len(ck["estados"])


def main():
    args = crear_parser().parse_args()
    p, tickers, F, Y, R, spyR, fechas = preparar(args)
    if args.produccion:
        entrenar_produccion(args, F, Y, tickers, fechas)
        return
    T, N, H = Y.shape
    print(f"{N} acciones, {T} días ({fechas[0].date()} a {fechas[-1].date()}).")

    tr_list, gap = tramos(T, max(HORIZONTES))
    if len(tr_list) < 2:
        sys.exit("Historial insuficiente para al menos 2 tramos de prueba. Usa más años.")
    print(f"{len(tr_list)} tramos de prueba (entrena {TRAIN_DAYS}d, prueba {TEST_DAYS}d, embargo {gap}d):")
    global EXPO_RED
    if XMKT is not None and EXPO is not None and 21 in HORIZONTES:
        EXPO_RED = expo_red_mercado(tr_list, gap)
    for i, (a, b) in enumerate(tr_list, 1):
        print(f"  tramo {i}: {fechas[a].date()} a {fechas[b].date()}")

    modelos = ["fila", "bloque"] if args.modelo == "ambos" else [args.modelo]
    pasan_total = []
    if not args.solo_gestor:
        for m in modelos:
            pasan_total += [(m, h, n) for h, n in ejecutar(m, args, F, Y, R, spyR, tr_list, gap)]
    if GRUPOS and not args.sin_gestor:
        S = np.mean([F[:, :, ix].mean(axis=2) for ix in GRUPOS.values()], axis=0)
        if FILTRO is not None:
            rg = slice(tr_list[0][0], tr_list[-1][1] + 1)
            print("\nFiltros (promedio en los períodos de prueba, % de las acciones que pasa cada uno):")
            for nom, m in (("precio >= 5 USD", PRECIO_OK), ("informe SEC al día", AL_DIA), ("calidad + Piotroski", CALIDAD),
                           ("crecimiento", CRECIMIENTO), ("calidad o crecimiento", CALIDAD | CRECIMIENTO),
                           ("TODOS (incluye tendencia)", FILTRO)):
                print(f"  {nom:<28}{m[rg].mean() * 100:5.0f}%")
            print(f"  filtro de mercado: invertido en promedio {EXPO[rg].mean() * 100:.0f}% "
                  f"(días con exposición reducida: {(EXPO[rg] < 1).mean() * 100:.0f}%)")
        if gestor_walk_forward(F, R, spyR, S, tr_list, gap, args, fechas, tickers,
                               p["close"].reindex(fechas)[tickers].values):
            pasan_total.append(("gestor", 1, "gestor diario"))
    resumen(pasan_total, len(modelos))


# ----------------------------------------------------------------------------
# GESTOR DIARIO: la red decide cuánto de cada acción elegida, y cuándo rotar
# ----------------------------------------------------------------------------
def crear_gestor(nf, hid=32):
    """Cada día recibe las acciones candidatas (las mejores de 'Todas juntas'), sus datos de hoy y
    cuánto se tiene de cada una. Entrega:
      - el reparto que quisiera (porcentaje para cada acción y para SPY, que es 'no sé, me quedo en
        el índice'): así aprende el TAMAÑO de cada posición y cuántas acciones tener;
      - la velocidad para acercarse a ese reparto (0 = no tocar nada hoy, 1 = rotar todo): así
        aprende CUÁNDO conviene operar y cuándo esperar para no pagar costos."""
    import torch
    import torch.nn as nn

    class Gestor(nn.Module):
        def __init__(self):
            super().__init__()
            self.acc = nn.Sequential(nn.Linear(nf + 2, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU())
            self.tam = nn.Linear(hid, 1)                 # capa del tamaño de cada posición
            self.mer = nn.Sequential(nn.Linear(hid, hid), nn.GELU())
            self.spy = nn.Linear(hid, 1)                 # cuánto dejar en el índice
            self.vel = nn.Linear(hid + 1, 1)             # cuánto rotar hoy
            for capa in (self.tam, self.spy):            # al inicio no corrige nada: sigue la base
                nn.init.zeros_(capa.weight)
                nn.init.zeros_(capa.bias)

        def forward(self, x, sc, mask, w_prev, base):
            # x [N, nf] datos de hoy; sc [N] puntaje 'Todas juntas'; mask [N] candidatas; w_prev [N+1]
            e = self.acc(torch.cat([x, sc[:, None], 10 * w_prev[:-1, None]], dim=1))
            # parte de 'Todas juntas' trimestral (base) y la red solo corrige hacia arriba o abajo
            logit = (torch.log(base[:-1] + 1e-3) + self.tam(e).squeeze(1)).masked_fill(~mask, -1e9)
            ctx = self.mer(e[mask].mean(dim=0))
            objetivo = torch.softmax(torch.cat([logit, torch.log(base[-1:] + 1e-3) + self.spy(ctx)]), dim=0)
            dist = (objetivo - w_prev).abs().sum().reshape(1)
            vel = torch.sigmoid(self.vel(torch.cat([ctx, dist])))
            return objetivo, vel

    return Gestor()


def base_trimestral(S, t0, t1, k=10, cada=63):
    """'Todas juntas' sin red: las k mejores al 10% cada una, rotando cada 'cada' días desde t0."""
    T, N = S.shape
    B = np.zeros((T, N + 1), dtype=np.float32)
    actual = None
    for t in range(t0, t1 + 1):
        if (t - t0) % cada == 0:
            actual = np.argsort(-S[t])[:k]
        B[t, actual] = 1.0 / k
    return B


def elegir(fila, k, sectores=None, max_sector=None):
    """Las k de mejor puntaje; con max_sector, no más de esa cantidad por sector."""
    orden = np.argsort(-fila)
    if not max_sector or sectores is None:
        return orden[:k]
    cuenta, out = {}, []
    for i in orden:
        sec = sectores[i]
        if sec is not None and cuenta.get(sec, 0) >= max_sector:
            continue
        cuenta[sec] = cuenta.get(sec, 0) + 1
        out.append(i)
        if len(out) == k:
            break
    return np.array(out)


def base_escalonada(S, t0, t1, k=10, cada=63, partes=3, sectores=None, max_sector=None):
    """'Todas juntas' escalonada: el dinero en 'partes' carteras de k acciones; cada una rota cada
    'cada' días pero en fechas distintas (una por mes). Cada cartera pesa 1/partes."""
    T, N = S.shape
    B = np.zeros((T, N + 1), dtype=np.float32)
    paso = cada // partes
    actuales = [elegir(S[t0], k, sectores, max_sector) for _ in range(partes)]
    for t in range(t0, t1 + 1):
        for j in range(partes):
            if t > t0 and (t - t0 - j * paso) % cada == 0:
                actuales[j] = elegir(S[t], k, sectores, max_sector)
            B[t, actuales[j]] += 1.0 / (k * partes)
    return B


def escalonada_banda(S, t0, t1, k=10, cada=21, partes=3, banda=20):
    """Igual que base_escalonada, pero al rotar una cartera MANTIENE las acciones que siguen entre las
    'banda' mejores y solo cambia las que salieron (menos compras y ventas = menos costo)."""
    T, N = S.shape
    B = np.zeros((T, N + 1), dtype=np.float32)
    paso = cada // partes
    actuales = [list(elegir(S[t0], k)) for _ in range(partes)]
    for t in range(t0, t1 + 1):
        for j in range(partes):
            if t > t0 and (t - t0 - j * paso) % cada == 0:
                orden = np.argsort(-S[t])
                arriba = set(orden[:banda].tolist())
                quedan = [i for i in actuales[j] if i in arriba]
                nuevas = [i for i in orden if i not in quedan][: k - len(quedan)]
                actuales[j] = quedan + nuevas
            for i in actuales[j]:
                B[t, i] += 1.0 / (k * partes)
    return B


def escalonada_confianza(S, t0, t1, k=10, cada=21, partes=3):
    """Igual que base_escalonada, pero dentro de cada cartera pone más dinero donde la red está más
    segura: peso según el puesto (la 1.ª lleva k partes, la última 1 parte)."""
    T, N = S.shape
    B = np.zeros((T, N + 1), dtype=np.float32)
    paso = cada // partes
    pesos = np.arange(k, 0, -1, dtype=np.float32)
    pesos /= pesos.sum()
    actuales = [elegir(S[t0], k) for _ in range(partes)]
    for t in range(t0, t1 + 1):
        for j in range(partes):
            if t > t0 and (t - t0 - j * paso) % cada == 0:
                actuales[j] = elegir(S[t], k)
            B[t, actuales[j]] += pesos[:len(actuales[j])] / partes
    return B


def tope_sector(W, sectores, tope=0.40, a_spy=False):
    """Ningún sector pasa de 'tope' de la cuenta (sumando carteras y rebotes). Lo que sobra se reparte,
    en la misma proporción, entre las acciones de los otros sectores que ya se tienen; si no hay, queda
    en efectivo. No elige acciones nuevas: solo cambia cuánto se pone en cada una."""
    W = W.copy()
    sec = np.array([s_ if s_ else "?" for s_ in sectores] + ["_efectivo"])
    nombres = [x for x in set(sec) if x != "_efectivo"]
    idx = {x: np.where(sec == x)[0] for x in nombres}
    for t in range(W.shape[0]):
        fila = W[t]
        if a_spy:
            # variante: lo que pasa del tope va a SPY (acompaña al mercado en vez de quedar en efectivo)
            for x, ix in idx.items():
                v = fila[ix].sum()
                if v > tope + 1e-6:
                    fila[ix] *= tope / v
                    fila[-1] += v - tope
            W[t] = fila
            continue
        for _ in range(4):
            sumas = {x: fila[ix].sum() for x, ix in idx.items()}
            pasados = [x for x, v in sumas.items() if v > tope + 1e-6]
            if not pasados:
                break
            sobra = 0.0
            for x in pasados:
                f = tope / sumas[x]
                sobra += sumas[x] - tope
                fila[idx[x]] *= f
            partes_o = [idx[x] for x in nombres if x not in pasados and sumas[x] < tope]
            otros = np.concatenate(partes_o) if partes_o else np.array([], dtype=int)
            base = fila[otros].sum() if len(otros) else 0.0
            if base <= 0:
                break                                    # sin otras acciones: lo que sobra queda en efectivo
            fila[otros] += sobra * fila[otros] / base
        W[t] = fila
    return W


def tope_tema(W, R, tope=0.40, corr=0.6, ventana=120, cada=5):
    """Tope por TEMA en vez de sector: las acciones que se mueven juntas (correlación de sus retornos de
    los últimos 'ventana' días mayor a 'corr') forman un tema, aunque estén en sectores distintos. Ningún
    tema pasa de 'tope' de la cuenta; lo que sobra va a SPY. Los temas se recalculan cada 'cada' días."""
    W = W.copy()
    T, N1 = W.shape
    Rn = np.nan_to_num(R)
    grupos = []
    for t in range(T):
        fila = W[t]
        held = np.where(fila[:-1] > 1e-6)[0]
        if len(held) < 2:
            continue
        if t % cada == 0 or not grupos:
            x = Rn[max(0, t - ventana + 1):t + 1, held]
            sd = x.std(0)
            c = np.corrcoef(x.T) if (sd > 0).all() and len(x) > 20 else np.eye(len(held))
            c = np.nan_to_num(c)
            # temas = grupos conectados por correlación alta
            sin = list(range(len(held)))
            grupos = []
            while sin:
                pila, g = [sin.pop(0)], []
                while pila:
                    i = pila.pop()
                    g.append(i)
                    vec = [j for j in sin if c[i, j] > corr]
                    for j in vec:
                        sin.remove(j)
                    pila += vec
                grupos.append(held[g])
        for g in grupos:
            g = g[fila[g] > 0] if len(g) else g
            v = fila[g].sum()
            if v > tope + 1e-6:
                fila[g] *= tope / v
                fila[-1] += v - tope
        W[t] = fila
    return W


def sobre_spy(netos, spys, ventana=21):
    """¿Estuvo sobre SPY sin importar el día en que se retire? (1) % de ventanas de 'ventana' días (empezando
    cualquier día) en que la cuenta ganó más que SPY; (2) la peor caída de la cuenta MEDIDA CONTRA SPY
    (cuánto llegó a quedar por debajo del mercado desde su mejor momento relativo)."""
    gana, tot, peor = 0, 0, 0.0
    for n, s_ in zip(netos, spys):
        rel = np.cumprod(1 + n) / np.cumprod(1 + s_)
        if len(rel) > ventana:
            r = rel[ventana:] / rel[:-ventana]
            gana += int((r > 1).sum()); tot += len(r)
        peor = min(peor, float((rel / np.maximum.accumulate(rel) - 1).min()))
    return (gana / tot if tot else float("nan")), peor


def mezclador_sobre_spy(Wa, R, spyR, tr_list, extra, cada=63, semillas=3, castigo=3.0, costo_bps=5.0):
    """Red que aprende CADA DÍA cuánto poner en lo actual y cuánto en SPY para estar siempre sobre SPY.
    Ve solo lo que ya pasó (lo que lleva ganando o perdiendo contra SPY en 1, 5 y 21 días, su variabilidad,
    el mercado y lo concentrada que está la cuenta). Se castiga cada día bajo SPY 'castigo' veces más de lo
    que se premia un día sobre SPY. Se reentrena cada 'cada' días solo con días ya validados."""
    import torch
    import torch.nn as nn
    T, N1 = Wa.shape
    N = N1 - 1
    Rn = np.nan_to_num(R)
    ex = np.full(T, np.nan)
    for t in range(T - 2):
        ex[t] = (Wa[t, :N] * Rn[t + 2]).sum() + Wa[t, N] * spyR[t + 2] - spyR[t + 2]
    valido = np.zeros(T, bool)
    for a, b in tr_list:
        valido[a:min(b, T - 3) + 1] = True
    ex0 = np.where(valido, np.nan_to_num(ex), 0.0)
    def lag(x, k):
        return np.r_[np.zeros(k), x[:-k]]
    e2 = lag(ex0, 2)                                   # lo último que ya se sabe el día t
    s_ = pd.Series(e2)
    sp2 = pd.Series(lag(np.nan_to_num(spyR), 2))
    X = np.column_stack([e2 * 100, s_.rolling(5, min_periods=1).sum() * 20, s_.rolling(21, min_periods=1).sum() * 10,
                         s_.rolling(21, min_periods=2).std().fillna(0) * 100, sp2.rolling(5, min_periods=1).sum() * 20,
                         sp2.rolling(21, min_periods=2).std().fillna(0) * 100, (Wa[:, :N] ** 2).sum(1) * 10,
                         Wa[:, N]] + list(extra))
    X = np.nan_to_num(X)
    alfa = np.ones(T)
    dias = np.where(valido)[0]
    if len(dias) < 300:
        return alfa
    for i0 in range(252, len(dias), cada):
        t0 = dias[i0]
        tr = dias[:max(0, i0 - 2)]
        pr = dias[i0:i0 + cada]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        xb = torch.tensor((X[tr] - mu) / sd, dtype=torch.float32)
        eb = torch.tensor(ex0[tr], dtype=torch.float32)
        xv = torch.tensor((X[pr] - mu) / sd, dtype=torch.float32)
        acum = 0.0
        for k in range(semillas):
            torch.manual_seed(500 + k + t0)
            net = nn.Sequential(nn.Linear(X.shape[1], 16), nn.Tanh(), nn.Linear(16, 1))
            with torch.no_grad():
                net[2].bias.fill_(2.0)                 # parte con casi todo en lo actual
            opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-3)
            for _ in range(300):
                a_ = torch.sigmoid(net(xb)).squeeze(1)
                e = a_ * eb - costo_bps * 1e-4 * (a_[1:] - a_[:-1]).abs().mean()
                loss = -(e.mean() - castigo * torch.relu(-e).mean()) * 100
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                acum = acum + torch.sigmoid(net(xv)).squeeze(1).numpy()
        alfa[pr] = acum / semillas
    print(f"  mezclador sobre SPY: en promedio deja {np.mean(alfa[dias[252:]]):.0%} en lo actual "
          f"(mín {np.min(alfa[dias[252:]]):.0%}, máx {np.max(alfa[dias[252:]]):.0%})")
    return alfa


def revision_diaria(S, t0, t1, k=10, banda=10):
    """Cada día la red revisa lo que se tiene contra lo que elegiría hoy: se mantiene cada acción mientras
    siga entre sus 'banda' mejores; las que deja de elegir se venden y entran las mejores que no se tienen.
    Sin calendario de rotación: cambia solo lo que la red decide cambiar."""
    T, N = S.shape
    B = np.zeros((T, N + 1), dtype=np.float32)
    tengo = list(elegir(S[t0], k, None, None))
    for t in range(t0, t1 + 1):
        if t > t0:
            top_b = set(elegir(S[t], banda, None, None))
            tengo = [i for i in tengo if i in top_b]
            for i in elegir(S[t], k + len(tengo) + 5, None, None):
                if len(tengo) >= k:
                    break
                if i not in tengo:
                    tengo.append(i)
        for i in tengo:
            B[t, i] = 1.0 / k
    return B


def cartera_red_decide(S, t0, t1, cada=21, partes=3):
    """La red decide cuántas acciones y cuánto en cada una: usa los MISMOS pesos con que aprendió
    (softmax de sus notas, como en su entrenamiento), sin un número fijo de acciones. Carteras escalonadas
    igual que hoy. Si un día no hay ninguna acción válida, esa parte queda en SPY."""
    T, N = S.shape
    B = np.zeros((T, N + 1), dtype=np.float32)
    paso = max(1, cada // partes)
    def pesos(t):
        x = np.nan_to_num(S[t], nan=-1e3)
        ok = x > -100
        w = np.zeros(N + 1)
        if not ok.any():
            w[-1] = 1.0
            return w
        z = np.where(ok, x, -np.inf)
        z = np.exp(z - z[ok].max())
        w[:N] = z / z.sum()
        return w
    actuales = [pesos(t0) for _ in range(partes)]
    for t in range(t0, t1 + 1):
        for j in range(partes):
            if t > t0 and (t - t0 - j * paso) % cada == 0:
                actuales[j] = pesos(t)
            B[t] += actuales[j] / partes
    return B


def rebote_listado(S, t0, t1, k=5, cada=5, partes=5):
    """Rebotes con listado propio: las k mejores notas entre las candidatas (S > -100); si hay menos de k,
    lo que falta queda en SPY."""
    T, N = S.shape
    B = np.zeros((T, N + 1), dtype=np.float32)
    paso = max(1, cada // partes)
    def elige(t):
        x = np.nan_to_num(S[t], nan=-1e3)
        idx = [i for i in np.argsort(-x)[:k] if x[i] > -100]
        w = np.zeros(N + 1)
        for i in idx:
            w[i] = 1.0 / k
        w[-1] = 1.0 - len(idx) / k
        return w
    actuales = [elige(t0) for _ in range(partes)]
    for t in range(t0, t1 + 1):
        for j in range(partes):
            if t > t0 and (t - t0 - j * paso) % cada == 0:
                actuales[j] = elige(t)
            B[t] += actuales[j] / partes
    return B


def medir_notas(S, tr_list, k=10):
    """¿Qué tan parecidas son las notas de los primeros puestos? y ¿cuánto cambia el top de un día a otro?"""
    g1, g11, g20, sigue = [], [], [], []
    for a, b in tr_list:
        prev = None
        for t in range(a, b + 1):
            x = np.nan_to_num(S[t], nan=-1e3)
            x = x[x > -100]
            if len(x) < 25:
                continue
            o = np.sort(x)[::-1]
            sd = x.std() + 1e-12
            g1.append((o[0] - o[k - 1]) / sd)
            g11.append((o[k - 1] - o[k]) / sd)
            g20.append((o[k - 1] - o[19]) / sd)
            top = set(np.argsort(-np.nan_to_num(S[t], nan=-1e3))[:k])
            if prev is not None:
                sigue.append(len(top & prev) / k)
            prev = top
    if g1:
        print(f"\nNOTAS DE LA RED (en desviaciones del día): del 1.º al {k}.º hay {np.mean(g1):.2f}; "
              f"del {k}.º al {k + 1}.º solo {np.mean(g11):.3f}; del {k}.º al 20.º {np.mean(g20):.2f}. "
              f"De un día al otro siguen {np.mean(sigue):.0%} de las {k} primeras.")


def fases_caida(spy_c, entra=0.05, rebota=0.03):
    """Fase de cada día, con lo que se sabe ese día: 1 = en caída (SPY bajó 'entra' desde su máximo de
    3 meses), 2 = rebotando (ya subió 'rebota' desde el mínimo de la caída; dura hasta volver al máximo
    o 21 días), 0 = normal."""
    T = len(spy_c)
    fase = np.zeros(T, dtype=np.int8)
    estado, minimo, maximo, dias_reb = 0, 0.0, 0.0, 0
    for t in range(T):
        p = spy_c[t]
        alto = np.nanmax(spy_c[max(0, t - 62):t + 1])
        if estado == 0:
            if p <= alto * (1 - entra):
                estado, minimo, maximo = 1, p, alto
        elif estado == 1:
            minimo = min(minimo, p)
            if p >= minimo * (1 + rebota):
                estado, dias_reb = 2, 0
        elif estado == 2:
            dias_reb += 1
            if p <= minimo:                       # volvió a caer: otra vez en caída
                estado = 1
                minimo = p
            elif p >= maximo or dias_reb >= 21:
                estado = 0
        fase[t] = estado
    return fase


def red_duracion(spy_c, cada=63, semillas=3, horizonte=21, cerca=3):
    """Red que aprende cuánto le queda a la baja. Cada día, con lo que se sabe ese día (cuánto cayó desde
    el máximo, hace cuántos días fue el máximo, días seguidos cayendo, retornos, volatilidad, distancia a la
    media de 200), predice: (1) la probabilidad de que el fondo esté a 'cerca' días o menos y (2) cuántos
    días faltan para el fondo (de 0 a 'horizonte'). Se entrena paso a paso: solo con días cuyo futuro ya
    se conoce (sin mirar adelante) y se reentrena cada 'cada' días."""
    import torch
    import torch.nn as nn
    c = pd.Series(spy_c).ffill().bfill().values.astype(float)
    T = len(c)
    r = np.r_[0.0, np.diff(c) / c[:-1]]
    sr = pd.Series(r)
    alto = pd.Series(c).rolling(63, min_periods=1).max().values
    dias_alto = np.array([t - (max(0, t - 62) + int(np.argmax(c[max(0, t - 62):t + 1]))) for t in range(T)])
    racha = np.zeros(T)
    for t in range(1, T):
        racha[t] = racha[t - 1] + 1 if r[t] < 0 else 0
    m200 = pd.Series(c).rolling(200, min_periods=20).mean().values
    v21 = sr.rolling(21, min_periods=5).std().values
    v5 = sr.rolling(5, min_periods=2).std().values
    def ret(k):
        return np.r_[np.zeros(k), c[k:] / c[:-k] - 1]
    X = np.column_stack([c / alto - 1, dias_alto / 63, racha / 5, ret(1), ret(5), ret(10), ret(21),
                         c / m200 - 1, v21 * 16, v5 / (v21 + 1e-9)])
    X = np.nan_to_num(X)
    # lo que se quiere aprender: días hasta el mínimo de los próximos 'horizonte' días
    dias = np.full(T, np.nan)
    for t in range(T - horizonte):
        dias[t] = int(np.argmin(c[t:t + horizonte + 1]))
    y_cerca = (dias <= cerca).astype(float)
    p_fondo = np.full(T, np.nan)
    d_pred = np.full(T, np.nan)
    inicio = 504
    for t0 in range(inicio, T, cada):
        hasta = t0 - horizonte                     # solo días cuyo futuro ya pasó
        idx = np.arange(0, hasta)
        bajos = idx[X[idx, 0] <= -0.03]            # se enfoca en los días con baja de 3% o más
        if len(bajos) >= 60:
            idx = bajos
        mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-9
        xb = torch.tensor((X[idx] - mu) / sd, dtype=torch.float32)
        yb = torch.tensor(np.column_stack([y_cerca[idx], dias[idx] / horizonte]), dtype=torch.float32)
        xv = torch.tensor((X[t0:t0 + cada] - mu) / sd, dtype=torch.float32)
        ap, ad = 0.0, 0.0
        for s_ in range(semillas):
            torch.manual_seed(1000 + s_ + t0)
            net = nn.Sequential(nn.Linear(X.shape[1], 16), nn.Tanh(), nn.Linear(16, 2))
            opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=1e-3)
            for _ in range(300):
                o = net(xb)
                loss = (nn.functional.binary_cross_entropy_with_logits(o[:, 0], yb[:, 0])
                        + nn.functional.mse_loss(torch.sigmoid(o[:, 1]), yb[:, 1]))
                opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                o = net(xv)
                ap = ap + torch.sigmoid(o[:, 0]).numpy()
                ad = ad + torch.sigmoid(o[:, 1]).numpy() * horizonte
        p_fondo[t0:t0 + cada] = ap / semillas
        d_pred[t0:t0 + cada] = ad / semillas
    # qué tan bien aprende (solo días en caída de 5%)
    f = fases_caida(spy_c, 0.05, 0.03)
    ok = (f == 1) & ~np.isnan(p_fondo) & ~np.isnan(dias)
    if ok.sum() > 20:
        base = y_cerca[ok].mean()
        acierto = ((p_fondo[ok] >= 0.5) == (y_cerca[ok] == 1)).mean()
        err = np.abs(d_pred[ok] - dias[ok]).mean()
        err0 = np.abs(np.median(dias[ok]) - dias[ok]).mean()
        cor = np.corrcoef(d_pred[ok], dias[ok])[0, 1]
        print(f"\nRED DE DURACIÓN DE LA BAJA ({ok.sum()} días en caída, sin mirar adelante):")
        print(f"  ¿el fondo está a {cerca} días o menos? acierta {acierto:.0%} "
              f"(decir siempre lo más común acierta {max(base, 1 - base):.0%})")
        print(f"  días que faltan para el fondo: error medio {err:.1f} días (adivinar siempre la mediana: {err0:.1f})"
              f" · correlación {cor:.2f}")
    return p_fondo, d_pred


def estadisticas_caidas(spy_c, fechas=None):
    """Cuántos días seguidos cae SPY, cuánto duran las caídas y cuánto tarda en rebotar."""
    r = np.diff(spy_c) / spy_c[:-1]
    rachas, n = [], 0
    for x in r:
        if x < 0:
            n += 1
        elif n:
            rachas.append(n)
            n = 0
    rachas = np.array(rachas) if rachas else np.array([0])
    print("\nDÍAS SEGUIDOS QUE CAE SPY (10 años):")
    for k in range(1, 7):
        cuantas = (rachas == k).sum() if k < 6 else (rachas >= 6).sum()
        print(f"  {k}{'+' if k == 6 else ''} días: {cuantas} veces ({cuantas / len(rachas):.0%})")
    # probabilidad de que suba al día siguiente después de n días cayendo
    for k in range(1, 6):
        idx = [i for i in range(k, len(r) - 1) if all(r[i - j] < 0 for j in range(k))]
        if idx:
            sube = np.mean([r[i + 1] > 0 for i in idx])
            print(f"  después de {k} día(s) cayendo, al día siguiente sube el {sube:.0%} de las veces ({len(idx)} casos)")
    for entra in (0.05, 0.08, 0.10):
        f = fases_caida(spy_c, entra=entra)
        epis, t = [], 0
        while t < len(f):
            if f[t] == 1 and (t == 0 or f[t - 1] != 1):
                t0 = t
                while t < len(f) and f[t] == 1:
                    t += 1
                caida = t - t0
                ini = np.nanmax(spy_c[max(0, t0 - 62):t0 + 1])
                fondo = np.nanmin(spy_c[t0:t]) if t > t0 else spy_c[t0]
                # cuántos días hasta volver al máximo anterior
                vuelta = next((u - t for u in range(t, len(spy_c)) if spy_c[u] >= ini), None)
                epis.append((caida, fondo / ini - 1, vuelta))
            t += 1
        if epis:
            d = np.array([e[0] for e in epis]); p = np.array([e[1] for e in epis])
            v = np.array([e[2] for e in epis if e[2] is not None])
            print(f"  caídas de {entra:.0%} o más: {len(epis)} · duran (de la señal al rebote) mediana {np.median(d):.0f} días"
                  f" (máx {d.max()}) · bajan en total mediana {np.median(p):.1%} (peor {p.min():.1%})"
                  + (f" · vuelven al máximo en mediana {np.median(v):.0f} días más" if len(v) else ""))


def con_tope(W, tope=0.10):
    """Ninguna acción pasa de 'tope' del total; lo que sobra queda en efectivo."""
    W = W.copy()
    W[:, :-1] = np.minimum(W[:, :-1], tope)
    return W


def escalonada_stop(S, R, t0, t1, k=10, cada=21, partes=3, stop=None, sectores=None, max_sector=None):
    """Igual que base_escalonada, con stop loss opcional: si una acción de una cartera cae más de 'stop'
    (por ejemplo 0.15 = 15%) desde que esa cartera la compró, se vende y ese dinero queda en EFECTIVO
    hasta la próxima rotación de esa cartera. Sin mirar el futuro: el día t solo se conocen los precios
    de apertura hasta t (R[u] = apertura u / apertura u-1); la compra fue en la apertura t_s+1."""
    T, N = S.shape
    Rn = np.nan_to_num(R)
    B = np.zeros((T, N + 1), dtype=np.float32)
    paso = cada // partes
    actuales = [list(elegir(S[t0], k, sectores, max_sector)) for _ in range(partes)]
    valor = [np.ones(k) for _ in range(partes)]      # valor relativo de cada acción desde que se compró
    vivas = [np.ones(k, dtype=bool) for _ in range(partes)]
    compra = [t0] * partes
    for t in range(t0, t1 + 1):
        for j in range(partes):
            if t > t0 and (t - t0 - j * paso) % cada == 0:
                actuales[j] = list(elegir(S[t], k, sectores, max_sector))
                valor[j], vivas[j], compra[j] = np.ones(len(actuales[j])), np.ones(len(actuales[j]), dtype=bool), t
            elif stop and t >= compra[j] + 2:
                idx = np.array(actuales[j])
                valor[j] = valor[j] * (1 + Rn[t, idx])       # apertura de hoy / apertura de ayer
                vivas[j] &= valor[j] > 1 - stop
            for i, viva in zip(actuales[j], vivas[j]):
                if viva:
                    B[t, i] += 1.0 / (k * partes)
    return B


def escalonada_poda(S, R, spyR, t0, t1, k=10, cada=21, partes=3, q=0.2):
    """Como base_escalonada, pero PODA en cada caída del mercado: cuando SPY cae (día rojo y bajo su
    máximo de 21 días), en cada cartera se venden las acciones que más bajaron desde que empezó la caída
    (las peores 'q' de la cartera y solo si bajaron más que SPY). Una vez por caída (como mucho q·k por
    cartera). Lo podado queda fuera hasta que esa cartera rote. Sin mirar el futuro: solo aperturas hasta t."""
    T, N = S.shape
    Rn = np.nan_to_num(R)
    lvl = np.cumprod(1 + Rn, axis=0)
    spy_lvl = np.cumprod(1 + np.nan_to_num(spyR))
    B = np.zeros((T, N + 1), dtype=np.float32)
    paso = cada // partes
    actuales = [np.array(list(elegir(S[t0], k, None, None))) for _ in range(partes)]
    vivas = [np.ones(len(actuales[0]), dtype=bool) for _ in range(partes)]
    compra = [t0] * partes
    podadas = [0] * partes
    episodio = [-1] * partes
    cupo = max(1, int(round(q * k)))
    for t in range(t0, t1 + 1):
        ini = max(0, t - 20) + int(np.argmax(spy_lvl[max(0, t - 20):t + 1]))   # inicio de la caída actual
        en_caida = spyR[t] < 0 and spy_lvl[t] < spy_lvl[ini]
        for j in range(partes):
            if t > t0 and (t - t0 - j * paso) % cada == 0:
                actuales[j] = np.array(list(elegir(S[t], k, None, None)))
                vivas[j], compra[j] = np.ones(len(actuales[j]), dtype=bool), t
                podadas[j], episodio[j] = 0, -1
            elif en_caida and t >= compra[j] + 2 and len(actuales[j]):
                if episodio[j] != ini:
                    episodio[j], podadas[j] = ini, 0
                desde = max(ini, compra[j] + 1)
                if podadas[j] < cupo and t > desde:
                    idx = actuales[j]
                    caida = lvl[t, idx] / lvl[desde, idx] - 1
                    spy_c = spy_lvl[t] / spy_lvl[desde] - 1
                    cand = [i for i in np.argsort(caida) if vivas[j][i] and caida[i] < spy_c]
                    for i in cand[:cupo - podadas[j]]:
                        vivas[j][i] = False
                        podadas[j] += 1
            for i, viva in zip(actuales[j], vivas[j]):
                if viva:
                    B[t, i] += 1.0 / (k * partes)
    return B


TOPE = 0.15   # máximo por acción en el gestor; lo que sobra queda en SPY
BANDA = 0.02  # no se toca una acción si el cambio es menor a esto (2% del portafolio)


def con_banda(w, w_new):
    """Solo se mueven las acciones cuyo cambio supera la banda; el resto se queda como está.
    Lo que sobra o falta se ajusta con SPY (que no tiene costo de rotar entre acciones)."""
    import torch
    N = w.shape[0] - 1
    mover = (w_new[:N] - w[:N]).abs() >= BANDA
    acc = torch.where(mover, w_new[:N], w[:N])
    meta = w_new[:N].sum()                       # lo que la red quiere invertido en acciones
    if acc.sum() > 1e-6:
        acc = acc * (meta / acc.sum())           # no dejar plata ociosa en SPY por la banda
    acc = torch.clamp(acc, max=TOPE)             # el tope de 15% se respeta siempre
    return torch.cat([acc, (1.0 - acc.sum()).clamp(min=0.0).reshape(1)])


def banda_np(Wx, tr_list):
    """La misma banda aplicada al portafolio final (promedio de semillas), día a día."""
    W2 = Wx.copy()
    N = Wx.shape[1] - 1
    for a, b in tr_list:
        w = np.r_[np.zeros(N), 1.0]
        for t in range(a, b + 1):
            obj = Wx[t]
            mover = np.abs(obj[:N] - w[:N]) >= BANDA
            acc = np.where(mover, obj[:N], w[:N])
            if acc.sum() > 1e-6:
                acc = acc * (obj[:N].sum() / acc.sum())
            acc = np.minimum(acc, TOPE)
            w = np.r_[acc, max(0.0, 1.0 - acc.sum())]
            W2[t] = w
    return W2


SECTORES_G = None   # sector de cada acción para la base del gestor
MAX_SECTOR_G = None


def recorrer(net, Xn, S, M, R, spyR, t0, t1, w0, cost_bps, k=10):
    """Simula día a día de t0 a t1. Devuelve, para cada día, cuánto le ganó el gestor a la regla
    fija ('Todas juntas' escalonada) después de costos, además de la rotación y los pesos."""
    import torch
    N = Xn.shape[1]
    B = torch.from_numpy(base_escalonada(S.numpy(), t0, t1, k, sectores=SECTORES_G, max_sector=MAX_SECTOR_G))
    w = B[t0] if w0 is None else w0
    wb = B[t0] if w0 is None else w0
    exc, rot, pesos, objs = [], [], [], []
    for t in range(t0, t1 + 1):
        obj, vel = net(Xn[t], S[t], M[t] | (B[t, :N] > 0), w, B[t])
        acc = torch.clamp(obj[:N], max=TOPE)                     # tope por acción
        obj = torch.cat([acc, (1.0 - acc.sum()).reshape(1)])     # el resto va a SPY
        w_new = con_banda(w, w + vel * (obj - w))
        giro = (w_new - w).abs().sum()
        giro_b = (B[t] - wb).abs().sum()
        if t + 2 < len(spyR):
            ret = (w_new[:N] * R[t + 2]).sum() + w_new[N] * spyR[t + 2]
            ret_b = (B[t, :N] * R[t + 2]).sum() + B[t, N] * spyR[t + 2]
            exc.append((ret - cost_bps * 1e-4 * giro) - (ret_b - cost_bps * 1e-4 * giro_b))
            rot.append(giro)
        wb = B[t]
        pesos.append(w_new)
        objs.append(obj)
        w = w_new
    return exc, rot, pesos, objs


def gestor_walk_forward(F, R, spyR, S, tr_list, gap, args, fechas, tickers, precios):
    import torch
    T, N, nf = F.shape
    S_sin = S.copy()
    if FILTRO is not None and not args.sin_filtro:
        S = np.where(FILTRO, S, S - 9.0)         # las que no pasan los filtros quedan al fondo
    M = np.zeros((T, N), dtype=bool)
    orden = np.argsort(-S, axis=1)
    for t in range(T):
        M[t, orden[t, :args.candidatas]] = True
    Rt = torch.from_numpy(np.nan_to_num(R).astype(np.float32))
    St = torch.from_numpy(S.astype(np.float32))
    Mt = torch.from_numpy(M)
    sp = torch.from_numpy(spyR.astype(np.float32))
    val_len = int(TRAIN_DAYS * VAL_FRAC)
    W = np.full((T, N + 1), np.nan)
    print(f"\nGestor diario: cada día revisa las {args.candidatas} mejores de 'Todas juntas', decide el tamaño "
          f"de cada una (máx. {TOPE * 100:.0f}%; el resto en SPY; no mueve cambios menores a {BANDA * 100:.0f}%) y cuánto rotar, pagando {args.cost_bps:g} pb por cada operación.",
          flush=True)
    ultimo = None
    global SECTORES_G, MAX_SECTOR_G
    SECTORES_G, MAX_SECTOR_G = [SECTOR_DE.get(t) for t in tickers], args.max_sector
    VENT, N_VENT = 63, 12            # ventanas de entrenamiento: 12 por época, de 63 días cada una

    def nota(d):                      # le gana a la regla de forma pareja (no solo un día de suerte)
        return -d.mean() / (d.std() + 5e-4)

    for k, (a, b) in enumerate(tr_list, 1):
        t_fin = a - gap - 1
        t_ini = LOOKBACK + WARMUP     # TODO el historial disponible hasta ese momento (crece con el tiempo)
        v_ini = t_fin - val_len + 1
        fit_fin = v_ini - gap - 1
        mu = F[t_ini:t_fin + 1].reshape(-1, nf).mean(axis=0)
        sd = F[t_ini:t_fin + 1].reshape(-1, nf).std(axis=0) + 1e-8
        Xn = torch.from_numpy(np.clip((F - mu) / sd, -5, 5).astype(np.float32))
        w_spy = torch.zeros(N + 1)
        w_spy[N] = 1.0
        acum = np.zeros((b - a + 1, N + 1))
        for s in range(args.seeds):
            torch.manual_seed(SEMILLA0 + s)
            net = crear_gestor(nf)
            opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
            mejor, estado, malas = np.inf, None, 0
            t0_ = time.time()
            rng_s = np.random.default_rng(SEMILLA0 + s)
            for ep in range(args.epochs or 40):
                net.train()
                for ini in rng_s.integers(t_ini, fit_fin - VENT - 2, size=N_VENT):
                    ex, _, _, _ = recorrer(net, Xn, St, Mt, Rt, sp, int(ini), int(ini) + VENT, None,
                                           4 * args.cost_bps, args.k)
                    perdida = nota(torch.stack(ex))
                    opt.zero_grad()
                    perdida.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                net.eval()
                with torch.no_grad():
                    exv, _, _, _ = recorrer(net, Xn, St, Mt, Rt, sp, v_ini, t_fin, None, 4 * args.cost_bps, args.k)
                    vl = float(nota(torch.stack(exv)))
                if vl < mejor - 1e-4:
                    mejor, malas = vl, 0
                    estado = {kk: vv.clone() for kk, vv in net.state_dict().items()}
                else:
                    malas += 1
                    if malas >= 10:
                        break
            net.load_state_dict(estado)
            net.eval()
            with torch.no_grad():
                _, _, pesos, _ = recorrer(net, Xn, St, Mt, Rt, sp, a, b, w_spy, args.cost_bps, args.k)
            acum += torch.stack(pesos).numpy()
            print(f"  tramo {k}/{len(tr_list)} semilla {s}: {t_fin - t_ini + 1} días de historia, "
                  f"ventaja sobre la regla en validación {-mejor * np.sqrt(252):+.2f} (ratio anual), "
                  f"{time.time() - t0_:.0f}s", flush=True)
            ultimo = (net, Xn)
        W[a:b + 1] = acum / args.seeds
    W = banda_np(W, tr_list)          # promediar semillas crea cambios chicos: la banda los evita

    # ---- resultado con los pesos diarios (costos según lo que realmente rotó), en los MISMOS días ----
    def evaluar(Wx):
        netos, spys, por_tramo, giros, nacc, en_spy = [], [], [], [], [], []
        for a, b in tr_list:
            dias = np.arange(a, min(b, T - 3) + 1)
            w = Wx[dias]
            prev = np.vstack([np.r_[np.zeros(N), 1.0], w[:-1]])
            giro = np.abs(w - prev).sum(axis=1)
            ret = (w[:, :N] * np.nan_to_num(R[dias + 2])).sum(axis=1) + w[:, N] * spyR[dias + 2]
            neto = ret - args.cost_bps * 1e-4 * giro
            netos.append(neto)
            spys.append(spyR[dias + 2])
            por_tramo.append(float(np.prod(1 + neto) - 1))
            giros.append(giro)
            nacc.append((w[:, :N] > 0.01).sum(axis=1))
            en_spy.append(w[:, N])
        sn, ss = estadisticas(np.concatenate(netos)), estadisticas(np.concatenate(spys))
        ok, pos = veredicto(por_tramo, sn, ss)
        nt_, sp_ = np.concatenate(netos), np.concatenate(spys)
        extra = (np.concatenate(giros).mean() * 252, np.concatenate(nacc).mean(), np.concatenate(en_spy).mean(),
                 float(np.cov(nt_, sp_)[0, 1] / np.var(sp_, ddof=1)), float((nt_ > sp_).mean()),
                 *sobre_spy(netos, spys))
        return sn, ss, ok, pos, len(por_tramo), extra

    sectores = [SECTOR_DE.get(t) for t in tickers]
    filas = {}

    def llenar(nombre, fn):
        Wx = np.zeros((T, N + 1))
        for a, b in tr_list:
            Wx[a:b + 1] = fn(a, b)[a:b + 1]
        filas[nombre] = Wx

    llenar("escalonada sin filtro", lambda a, b: base_escalonada(S_sin, a, b, args.k))
    llenar("escalonada + filtro", lambda a, b: base_escalonada(S, a, b, args.k))
    llenar(f"esc. máx {args.max_sector}/sector + filtro",
           lambda a, b: base_escalonada(S, a, b, args.k, sectores=sectores, max_sector=args.max_sector))
    llenar("trimestral sin filtro", lambda a, b: base_trimestral(S_sin, a, b, args.k))
    # rebotes: la misma red ya aprende a 1, 3 y 5 días; ella decide qué acciones (p. ej. las que cayeron y
    # cree que rebotan) y cuánto; se prueba cada plazo y la tabla dice cuál sirve
    for h in (1, 3, 5):
        if h in PRED_RED:
            pr = np.nan_to_num(PRED_RED[h], nan=-9.0)
            llenar(f"rebote {h}d (solo)", lambda a, b, pr=pr, h=h: base_escalonada(pr, a, b, 5, cada=h, partes=h))
    for h in (21, 63):
        if h in PRED_RED:
            ph = np.nan_to_num(PRED_RED[h], nan=-9.0)
            llenar(f"red grande {h}d", lambda a, b, ph=ph, h=h: base_escalonada(ph, a, b, args.k, cada=h))
            if h == 21:
                llenar("red grande 21d banda 20", lambda a, b, ph=ph: escalonada_banda(ph, a, b, args.k, cada=21))
            if h == 21:
                # ideas a probar antes de pasarlas al paper trading: límite por sector y stop loss
                llenar("red grande 21d máx 3/sector",
                       lambda a, b, ph=ph: base_escalonada(ph, a, b, args.k, cada=21, sectores=sectores, max_sector=3))
                for st in (0.10, 0.15, 0.20):
                    llenar(f"red grande 21d stop {st * 100:.0f}%",
                           lambda a, b, ph=ph, st=st: escalonada_stop(ph, R, a, b, args.k, cada=21, stop=st))
                llenar("red grande 21d máx 3/sector + stop 15%",
                       lambda a, b, ph=ph: escalonada_stop(ph, R, a, b, args.k, cada=21, stop=0.15,
                                                           sectores=sectores, max_sector=3))
    # DOS REDES (calidad y crecimiento) + coordinador que reparte el dinero cada mes
    if 21 in PRED_CAL or 21 in PRED_CRE:
        Wc = np.zeros((T, N + 1))
        Wg = np.zeros((T, N + 1))
        for a, b in tr_list:
            # si en este tramo un carril no tuvo suficientes acciones para entrenar, queda vacío
            if 21 in PRED_CAL and (PRED_CAL[21][a] > -999).sum() >= args.k:
                Wc[a:b + 1] = base_escalonada(PRED_CAL[21], a, b, args.k, cada=21)[a:b + 1]
            if 21 in PRED_CRE and (PRED_CRE[21][a] > -999).sum() >= args.k:
                Wg[a:b + 1] = base_escalonada(PRED_CRE[21], a, b, args.k, cada=21)[a:b + 1]
        filas["red calidad 21d"] = Wc
        filas["red crecimiento 21d"] = Wg

        def ret_dia(Wx, t):
            return float((Wx[t, :N] * np.nan_to_num(R[t + 2])).sum() + Wx[t, N] * spyR[t + 2]) if t + 2 < T else 0.0

        dias_p = [t for a, b in tr_list for t in range(a, b + 1)]
        ex_c = {t: ret_dia(Wc, t) - spyR[t + 2] for t in dias_p if t + 2 < T}
        ex_g = {t: ret_dia(Wg, t) - spyR[t + 2] for t in dias_p if t + 2 < T}
        Wcoord = np.zeros((T, N + 1))
        reparto = []
        cuota = 0.5
        for i, t in enumerate(dias_p):
            if i % 21 == 0:
                # solo resultados ya conocidos: los últimos ~3 meses terminados antes de hoy
                prev = [u for u in dias_p[max(0, i - 63):max(0, i - 2)]]
                if prev:
                    sc = sum(ex_c.get(u, 0.0) for u in prev)
                    sg = sum(ex_g.get(u, 0.0) for u in prev)
                    cuota = float(np.clip(0.5 + 2.0 * (sc - sg), 0.2, 0.8))
                reparto.append(cuota)
            hay_c, hay_g = Wc[t, :N].sum() > 0, Wg[t, :N].sum() > 0
            if hay_c and hay_g:
                Wcoord[t] = cuota * Wc[t] + (1 - cuota) * Wg[t]
            elif hay_c or hay_g:                  # un solo carril disponible: todo a ese
                Wcoord[t] = Wc[t] if hay_c else Wg[t]
            else:
                Wcoord[t, N] = 1.0                # ninguno: queda en SPY
        filas["dos redes + coordinador"] = Wcoord
        print(f"  coordinador: en promedio {np.mean(reparto) * 100:.0f}% a calidad y "
              f"{(1 - np.mean(reparto)) * 100:.0f}% a crecimiento")

    # comparación: sin elegir nada (mide el sesgo de supervivencia en estos mismos días)
    Wt = np.zeros((T, N + 1))
    Wf = np.zeros((T, N + 1))
    for a, b in tr_list:
        Wt[a:b + 1, :N] = 1.0 / N
        if FILTRO is not None:
            m = FILTRO[a:b + 1].astype(float)
            Wf[a:b + 1, :N] = m / np.maximum(m.sum(axis=1, keepdims=True), 1)
    filas[f"las {N} iguales (sin elegir)"] = Wt
    if FILTRO is not None:
        filas["las que pasan filtros, iguales"] = Wf
    if EXPO is not None:                        # las mismas, invirtiendo menos cuando el mercado está mal
        for nom in [n for n in filas if n.startswith(("escalonada + filtro", "red grande", "dos redes"))]:
            filas[nom + " + mercado"] = filas[nom] * EXPO[:, None]
        # ideas 2 y 3: rotar menos (banda) y tope de 10% por acción, sobre lo actual (21d + mercado + rebotes)
        if "red grande 21d" in filas and "rebote 5d (solo)" in filas:
            ef = (1 - EXPO)[:, None]
            actual = filas["red grande 21d"] * EXPO[:, None] + filas["rebote 5d (solo)"] * ef
            filas["ACTUAL: 21d + mercado + rebotes"] = actual
            filas["actual + tope 10%"] = con_tope(actual)
            if "red grande 21d banda 20" in filas:
                banda_ = filas["red grande 21d banda 20"] * EXPO[:, None] + filas["rebote 5d (solo)"] * ef
                filas["actual con banda 20"] = banda_
                filas["actual con banda 20 + tope 10%"] = con_tope(banda_)
            # alertas como filtro: la red elige igual que siempre, pero no puede comprar las empresas
            # con más señales de peligro ese día (carteras y rebotes)
            if PELIGRO is not None and 21 in PRED_RED and 5 in PRED_RED:
                for q in (0.10, 0.20):
                    malas = PELIGRO >= 1 - q
                    ph = np.where(malas, -9.0, np.nan_to_num(PRED_RED[21], nan=-9.0))
                    p5 = np.where(malas, -9.0, np.nan_to_num(PRED_RED[5], nan=-9.0))
                    llenar("_c", lambda a, b, ph=ph: base_escalonada(ph, a, b, args.k, cada=21))
                    llenar("_r", lambda a, b, p5=p5: base_escalonada(p5, a, b, 5, cada=5, partes=5))
                    filas[f"actual sin el {q * 100:.0f}% más peligroso"] = (
                        filas.pop("_c") * EXPO[:, None] + filas.pop("_r") * ef)
            # refugios: en mercado débil, el efectivo libre va a lo que eligió la red de refugios
            # (en vez de los rebotes, o mitad y mitad). Las carteras de 21 días no cambian.
            if 21 in PRED_REF:
                pref = np.nan_to_num(PRED_REF[21], nan=-9.0)
                llenar(f"refugios {REFUGIO} 21d (solo)", lambda a, b: base_escalonada(pref, a, b, args.k, cada=21))
                ref_ = filas[f"refugios {REFUGIO} 21d (solo)"]
                base21 = filas["red grande 21d"] * EXPO[:, None]
                filas[f"actual con refugios {REFUGIO} en vez de rebotes"] = base21 + ref_ * ef
                filas[f"actual con mitad rebotes / mitad refugios {REFUGIO}"] = (
                    base21 + (filas["rebote 5d (solo)"] * 0.5 + ref_ * 0.5) * ef)
            # caídas: mientras SPY está en caída, la cuenta se refugia en SPY (no perder más que el mercado);
            # al rebotar, la red + rebotes aprovechan la subida
            if SPY_C is not None:
                estadisticas_caidas(SPY_C)
                spy_w = np.zeros_like(actual)
                spy_w[:, -1] = 1.0
                for entra, rebota in ((0.05, 0.03), (0.08, 0.05)):
                    f = fases_caida(SPY_C, entra, rebota)[:, None]
                    filas[f"caída {entra:.0%}→SPY, rebote {rebota:.0%}→actual"] = np.where(f == 1, spy_w, actual)
                f = fases_caida(SPY_C, 0.05, 0.03)[:, None]
                subida = filas["red grande 21d"] * 0.5 + filas["rebote 5d (solo)"] * 0.5
                filas["caída 5%→SPY, rebote 3%→mitad red/mitad rebotes"] = np.where(
                    f == 1, spy_w, np.where(f == 2, subida, actual))
                # la red de duración decide, en cada día de caída, si sigue bajando o si ya viene el fondo
                p_fondo, _ = red_duracion(SPY_C)
                sigue = ((f == 1) & (np.nan_to_num(p_fondo, nan=1.0)[:, None] < 0.5))
                fondo = ((f == 1) & (np.nan_to_num(p_fondo, nan=0.0)[:, None] >= 0.5))
                filas["red duración: sigue bajando→SPY, fondo→actual"] = np.where(sigue, spy_w, actual)
                filas["red duración: sigue bajando→mitad en efectivo"] = np.where(sigue, actual * 0.5, actual)
                filas["red duración: fondo→todo a rebotes"] = np.where(fondo, filas["rebote 5d (solo)"], actual)
                # red de causas: aprendió qué inició cada caída (todo el historial) → cuánto dura y cuánto baja
                if CAUSAS:
                    import causas_caida
                    pc = causas_caida.predicciones(3, SEMILLA_CAUSAS)
                    fe = pd.DatetimeIndex(SPY_FECHAS)
                    fe = fe.tz_localize(None) if fe.tz is not None else fe
                    pc.index = pd.DatetimeIndex(pc.index).tz_localize(None).normalize()
                    pc = pc.reindex(fe.normalize(), method="ffill")
                    en = (SPY_C / pd.Series(SPY_C).rolling(63, min_periods=1).max().values - 1 < 0)
                    dfo = np.where(en, np.nan_to_num(pc["dias"].values, nan=99.0), 99.0)
                    baja = np.where(en, np.nan_to_num(pc["falta"].values, nan=0.0), 0.0)
                    # umbrales fijos (no se eligen mirando los resultados): fondo a 2 días o menos; falta bajar 3% o más
                    cerca_ = (dfo <= 2.0)[:, None]
                    hondo_ = (baja <= -0.03)[:, None]
                    filas["causas: fondo cerca→todo a rebotes"] = np.where(cerca_, filas["rebote 5d (solo)"], actual)
                    filas["causas: va a bajar mucho→mitad en efectivo"] = np.where(hondo_ & ~cerca_, actual * 0.5, actual)
                    filas["causas: bajar mucho→mitad efectivo, fondo cerca→rebotes"] = np.where(
                        cerca_, filas["rebote 5d (solo)"], np.where(hondo_, actual * 0.5, actual))
            # tope por rubro sobre el total de la cuenta (carteras + rebotes juntos)
            # poda en las caídas: vender las que más bajan en cada caída del mercado (→ rebotes o efectivo)
            if 21 in PRED_RED:
                ph_ = np.nan_to_num(PRED_RED[21], nan=-9.0)
                for q in (0.2, 0.3):
                    llenar("_p", lambda a, b, q=q: escalonada_poda(ph_, R, spyR, a, b, args.k, cada=21, q=q))
                    Bp = filas.pop("_p")
                    libre = 1 - EXPO[:, None] * Bp[:, :-1].sum(1, keepdims=True)
                    filas[f"actual con poda {q * 100:.0f}% en caídas (→rebotes)"] = (
                        Bp * EXPO[:, None] + filas["rebote 5d (solo)"] * libre)
                    filas[f"actual con poda {q * 100:.0f}% en caídas (→efectivo)"] = (
                        Bp * EXPO[:, None] + filas["rebote 5d (solo)"] * ef)
            for tp in (0.40, 0.30):
                filas[f"actual con tope {tp * 100:.0f}% por sector"] = tope_sector(actual, sectores, tp)
            # ganarle más días a SPY: (1) lo que sobra del tope va a SPY; (2) rebotes que no repiten las
            # acciones de las carteras; (3) tope por tema (acciones que se mueven juntas), no por sector
            filas["actual tope 40% sector, sobrante a SPY"] = tope_sector(actual, sectores, 0.40, a_spy=True)
            if 5 in PRED_RED:
                p5n = np.nan_to_num(PRED_RED[5], nan=-9.0).copy()
                en_cart = filas["red grande 21d"][:, :-1] > 1e-6
                p5n[en_cart] = -9.0
                llenar("_rn", lambda a, b: base_escalonada(p5n, a, b, 5, cada=5, partes=5))
                act_nr = filas["red grande 21d"] * EXPO[:, None] + filas.pop("_rn") * ef
                filas["actual, rebotes sin repetir carteras (+ tope 40% sector)"] = tope_sector(act_nr, sectores, 0.40)
            else:
                act_nr = actual
            filas["actual con tope 40% por tema (sobrante a SPY)"] = tope_tema(actual, R, 0.40)
            filas["las tres juntas"] = tope_tema(tope_sector(act_nr, sectores, 0.40, a_spy=True), R, 0.40)
            # siempre sobre SPY: una red decide cada día cuánto en lo actual y cuánto en SPY
            uno_spy = np.zeros_like(actual); uno_spy[:, -1] = 1.0
            disp = np.zeros(T)
            if 21 in PRED_RED:
                p21 = np.nan_to_num(PRED_RED[21], nan=np.nan)
                with np.errstate(all="ignore"):
                    srt = -np.sort(-np.nan_to_num(p21, nan=-9.0), axis=1)
                    disp = np.nan_to_num(srt[:, :10].mean(1) - np.nanmedian(p21, axis=1))
            for cast in (3.0, 10.0):
                alfa = mezclador_sobre_spy(actual, R, spyR, tr_list, [EXPO, disp], castigo=cast)
                filas[f"mezcla red sobre SPY (castigo {cast:g}x)"] = alfa[:, None] * actual + (1 - alfa[:, None]) * uno_spy
            filas["referencia: mitad actual / mitad SPY fija"] = 0.5 * actual + 0.5 * uno_spy
            # revisión diaria: la red cambia solo las acciones que deja de elegir (sin rotar por calendario)
            if 21 in PRED_RED:
                p21d = np.nan_to_num(PRED_RED[21], nan=-9.0)
                llenar("_d", lambda a, b: revision_diaria(p21d, a, b, args.k, args.k))
                filas["revisión diaria (cambia solo lo que la red deja de elegir)"] = (
                    filas.pop("_d") * EXPO[:, None] + filas["rebote 5d (solo)"] * ef)
            # la red decide todo, cada día (sin filtros ni reglas): qué acciones, cuánto en cada una y en SPY
            if RED_DECIDE and 1 in PRED_RED:
                Wd = np.zeros((T, N + 1))
                for a_, b_ in tr_list:
                    Wd[a_:b_ + 1] = cuenta_red_decide(PRED_RED[1][a_:b_ + 1])
                dvd = np.concatenate([np.arange(a_, b_ + 1) for a_, b_ in tr_list])
                wa = Wd[dvd, :-1] / np.maximum(Wd[dvd, :-1].sum(1, keepdims=True), 1e-9)
                n_ef = 1 / np.maximum((wa ** 2).sum(1), 1e-9)
                print(f"\nLA RED DECIDE TODO: en promedio {Wd[dvd, -1].mean():.0%} en SPY (mín {Wd[dvd, -1].min():.0%}, "
                      f"máx {Wd[dvd, -1].max():.0%}); reparte en {n_ef.mean():.0f} acciones; "
                      f"cambia {np.abs(np.diff(Wd[dvd], axis=0)).sum(1).mean() / 2:.0%} de la cuenta por día")
                filas["LA RED DECIDE TODO (diario, sin reglas)"] = Wd
            # la red decide cuántas acciones (sus propios pesos, sin número fijo) + medición de sus notas
            dv = np.concatenate([np.arange(a_, b_ + 1) for a_, b_ in tr_list])
            if 21 in PRED_RED:
                medir_notas(PRED_RED[21], tr_list)
                llenar("_s", lambda a, b: cartera_red_decide(PRED_RED[21], a, b, 21, 3))
                Bs = filas.pop("_s")
                n_ef = 1 / np.maximum((Bs[:, :-1] ** 2).sum(1), 1e-9)
                print(f"  la red decide cuántas: en promedio reparte en {np.mean(n_ef[dv]):.0f} acciones "
                      f"(mín {np.min(n_ef[dv]):.0f}, máx {np.max(n_ef[dv]):.0f})")
                filas["la red decide cuántas (carteras)"] = Bs * EXPO[:, None] + filas["rebote 5d (solo)"] * ef
                if 5 in PRED_RED:
                    llenar("_s5", lambda a, b: cartera_red_decide(PRED_RED[5], a, b, 5, 5))
                    filas["la red decide cuántas (carteras y rebotes)"] = Bs * EXPO[:, None] + filas.pop("_s5") * ef
            # rebote real: listado propio de empresas de calidad que cayeron bajo su promedio de 200 días
            if "reb" in CARRIL_P and 5 in HORIZONTES and TENDENCIA is not None:
                S5r = CARRIL_P["reb"][:, :, HORIZONTES.index(5)]
                cand = PRECIO_OK & AL_DIA & CALIDAD & ~TENDENCIA
                S5r = np.where(cand & (S5r > -100), S5r, -1e3)
                print(f"  rebote real: en promedio hay {cand[dv].sum(1).mean():.0f} candidatas por día")
                llenar("_r", lambda a, b: rebote_listado(S5r, a, b, 5, 5, 5))
                filas["rebote real (calidad que cayó, 5 mejores)"] = (
                    filas["red grande 21d"] * EXPO[:, None] + filas.pop("_r") * ef)
                llenar("_r2", lambda a, b: cartera_red_decide(S5r, a, b, 5, 5))
                filas["rebote real, la red decide cuántas"] = (
                    filas["red grande 21d"] * EXPO[:, None] + filas.pop("_r2") * ef)
        # red de mercado (sociología económica) en vez de la regla fija, y el promedio de las dos
        if EXPO_RED is not None and "red grande 21d" in filas:
            for txt, ex in (("red mercado", EXPO_RED), ("regla + red mercado", (EXPO + EXPO_RED) / 2)):
                filas[f"21d + {txt}"] = filas["red grande 21d"] * ex[:, None]
                if "rebote 5d (solo)" in filas:
                    filas[f"21d + {txt} + rebote 5d (todo el efectivo)"] = (
                        filas["red grande 21d"] * ex[:, None] + filas["rebote 5d (solo)"] * (1 - ex)[:, None])
        # dos capas, cada una con su parte fija del dinero; el filtro de mercado se aplica a las dos
        if "red grande 21d" in filas and "rebote 5d (solo)" in filas:
            for p21 in (0.8, 0.7, 0.6, 0.5):
                filas[f"capas {p21 * 100:.0f}% 21d / {(1 - p21) * 100:.0f}% rebote 5d + mercado"] = (
                    (filas["red grande 21d"] * p21 + filas["rebote 5d (solo)"] * (1 - p21)) * EXPO[:, None])
        # lo actual + rebotes con parte del efectivo que deja el filtro de mercado (si se invierte todo, no hay)
        if "red grande 21d" in filas:
            efectivo = (1 - EXPO)[:, None]
            for h in (1, 3, 5):
                if f"rebote {h}d (solo)" in filas:
                    for frac, txt in ((0.25, "25%"), (1.0, "todo el")):
                        filas[f"21d + mercado + rebote {h}d ({txt} efectivo)"] = (
                            filas["red grande 21d"] * EXPO[:, None] + filas[f"rebote {h}d (solo)"] * efectivo * frac)
    con_sector = sum(x is not None for x in sectores)
    print("\n" + "=" * 78)
    print("RESULTADO GESTOR DIARIO (mismos días para todos; costo real de cada operación)")
    print("=" * 78)
    print(f"  {'':<32}{'neto/año':>10}{'Sharpe':>8}{'MaxDD':>8}{'tramos+':>9}  {'rota/año':>9}{'acciones':>9}{'en SPY':>7}{'beta':>6}{'gana días':>10}{'gana 21d':>9}{'peor vs SPY':>12}")
    res = {}
    filas_g = [("gestor red" + ("" if args.sin_filtro else " + filtro"), W)]
    if EXPO is not None:
        filas_g.append(("gestor + mercado", W * EXPO[:, None]))
    for nombre, Wx in filas_g + list(filas.items()):
        sn, ss, okx, pos, nt, (giro, nacc, enspy, bta, gd, g21, pvs) = evaluar(Wx)
        res[nombre] = (sn, okx)
        print(f"  {nombre:<32}{sn['ann'] * 100:>9.1f}%{sn['sharpe']:>8.2f}{sn['dd'] * 100:>7.1f}%{pos:>5}/{nt:<3}"
              f"  {giro * 100:>8.0f}%{nacc:>9.1f}{enspy * 100:>6.0f}%{bta:>6.2f}{gd * 100:>9.0f}%{g21 * 100:>8.0f}%{pvs * 100:>11.1f}%")
    print(f"  {'SPY':<32}{ss['ann'] * 100:>9.1f}%{ss['sharpe']:>8.2f}")
    print(f"  (sector conocido para {con_sector} de {N} acciones; sin sector no se limita)")
    clave_base = f"esc. máx {args.max_sector}/sector + filtro"
    g, bse = res[next(iter(res))][0], res[clave_base][0]
    ok = res[next(iter(res))][1] and g["sharpe"] > bse["sharpe"] + 0.05 and g["ann"] > bse["ann"] + 0.005
    print(f"  Veredicto: la red {'GOBIERNA MEJOR' if ok else 'todavía NO mejora'} que la regla fija ({clave_base}) "
          f"(debe ganarle a SPY, y a la base por al menos 0,5 puntos de retorno y 0,05 de Sharpe).")

    # ---- portafolio de hoy y ejemplos de depositar / retirar ----
    if ultimo is not None:
        net, Xn = ultimo
        with torch.no_grad():
            t_hoy = T - 1
            _, _, pesos, objs = recorrer(net, Xn, St, Mt, Rt, sp, tr_list[-1][0], t_hoy, w_spy, args.cost_bps, args.k)
        w_hoy, obj_hoy = pesos[-1].numpy(), objs[-1].numpy()
        nombres = list(tickers) + ["SPY"]
        px = np.r_[precios[-1], np.nan]
        print(f"\nPortafolio que la red tendría al {fechas[t_hoy].date()} (sobre 10.000 USD):")
        for i in np.argsort(-w_hoy)[:15]:
            if w_hoy[i] > 0.005:
                print(f"  {nombres[i]:<6} {w_hoy[i] * 100:5.1f}%  ({w_hoy[i] * 10000:,.0f} USD)")
        valores = {nombres[i]: w_hoy[i] * 10000 for i in range(N + 1) if w_hoy[i] > 0.005}
        obj = {nombres[i]: obj_hoy[i] for i in range(N + 1)}
        sc = {nombres[i]: (S[t_hoy, i] if i < N else 0.0) for i in range(N + 1)}
        pr = {nombres[i]: px[i] for i in range(N + 1)}
        for monto in (1000, -1000):
            print(f"\nSi {'depositas' if monto > 0 else 'retiras'} {abs(monto):,} USD:")
            for nom, usd, acc in repartir_flujo(valores, obj, monto, pr, sc):
                txt = f" (~{abs(acc):.2f} acciones)" if np.isfinite(acc) else ""
                print(f"  {'comprar' if usd > 0 else 'vender'} {nom:<6} {abs(usd):,.0f} USD{txt}")
    return ok


def repartir_flujo(valores, objetivo, monto, precios, puntaje):
    """Qué comprar al depositar o qué vender al retirar, con el menor costo futuro.
    - Depositar: el dinero va primero a lo que está por DEBAJO de su peso objetivo (se rellena sin
      vender nada, así no hay costo de rotar después).
    - Retirar: se vende primero lo que está por ENCIMA de su objetivo (igual habría que venderlo
      después); si no alcanza, lo de menor puntaje. Así no se rompe lo que más se espera que gane.
    No considera impuestos."""
    total = sum(valores.values()) + monto
    nombres = set(valores) | {k for k, v in objetivo.items() if v > 0.005}
    dif = {k: objetivo.get(k, 0.0) * total - valores.get(k, 0.0) for k in nombres}
    ordenes = {}
    if monto > 0:
        falta = {k: d for k, d in dif.items() if d > 0}
        tot = sum(falta.values())
        for k, d in falta.items():
            ordenes[k] = monto * d / tot if tot > monto else d
        resto = monto - sum(ordenes.values())
        if resto > 1:
            for k in nombres:
                ordenes[k] = ordenes.get(k, 0.0) + resto * objetivo.get(k, 0.0)
    else:
        retirar = -monto
        sobra = {k: -d for k, d in dif.items() if d < 0}
        for k in sorted(sobra, key=lambda x: puntaje.get(x, 0.0)):
            v = min(sobra[k], retirar)
            ordenes[k] = -v
            retirar -= v
            if retirar <= 0:
                break
        for k in sorted(valores, key=lambda x: puntaje.get(x, 0.0)):
            if retirar <= 0:
                break
            disp = valores[k] + ordenes.get(k, 0.0)
            v = min(disp, retirar)
            ordenes[k] = ordenes.get(k, 0.0) - v
            retirar -= v
    out = [(k, v, v / precios[k] if precios.get(k) and np.isfinite(precios[k]) else np.nan)
           for k, v in ordenes.items() if abs(v) >= 1]
    return sorted(out, key=lambda r: -abs(r[1]))


def sumar_predicciones(archivos):
    """Promedia predicciones de varias corridas (cada una con sus propias redes), alineando acciones y días
    con los datos de esta corrida. Promedio ponderado por cuántas redes trae cada archivo."""
    T, N = len(FECHAS_ACT), len(TICKERS_ACT)
    pos_t = {t: i for i, t in enumerate(TICKERS_ACT)}
    pos_f = {str(f.date()): i for i, f in enumerate(FECHAS_ACT)}
    acum, peso = None, None
    for arch in archivos:
        z = np.load(arch, allow_pickle=False)
        p, w = z["pred"], float(z["redes"])
        if acum is None:
            acum = np.zeros((T, N, p.shape[2]))
            peso = np.zeros((T, N, 1))
        it = [(i, pos_t[t]) for i, t in enumerate(z["acciones"]) if t in pos_t]
        jf = [(i, pos_f[f]) for i, f in enumerate(z["fechas"]) if f in pos_f]
        si, di = np.array([a for a, _ in it]), np.array([b for _, b in it])
        sf, df = np.array([a for a, _ in jf]), np.array([b for _, b in jf])
        bloque = p[np.ix_(sf, si)]
        ok = np.isfinite(bloque)
        acum[np.ix_(df, di)] += np.where(ok, bloque, 0) * w
        peso[np.ix_(df, di)] += ok[..., :1] * w
        print(f"  {arch}: {int(w)} redes, {len(si)} acciones y {len(sf)} días coinciden")
    out = np.where(peso > 0, acum / np.maximum(peso, 1e-9), np.nan)
    print(f"Predicciones combinadas: {int(sum(float(np.load(a)['redes']) for a in archivos))} redes en total")
    return out


def ejecutar(modelo, args, F, Y, R, spyR, tr_list, gap):
    epocas = args.epochs or (60 if modelo == "bloque" else 20)
    print(f"\nEntrenando modelo {modelo}...", flush=True)
    obj = args.objetivo if modelo == "bloque" else "ranking"
    print("Objetivo de entrenamiento: " + {"portafolio": "ganarle a SPY (portafolio)",
                                           "alfa": "ganarle a SPY descontando el riesgo (beta) de lo que elige"}
          .get(obj, "ordenar acciones"))
    if CONTINUA and modelo == "bloque":
        Wc = aprender_continuo(F, Y, R, spyR, tr_list, seed=SEMILLA0, objetivo=OBJ_CONTINUA, fechas=FECHAS_ACT)
        informe_continuo(Wc, R, spyR, tr_list, FECHAS_ACT)
        return []
    if getattr(args, "sumar_pred", None) and modelo == "bloque":
        pred = sumar_predicciones(args.sumar_pred.split(","))
    else:
        pred = correr_walk_forward(F, Y, tr_list, gap, args.seeds, epocas, modelo, args.frac, obj)
    if getattr(args, "guardar_pred", None) and modelo == "bloque":
        np.savez_compressed(args.guardar_pred, pred=pred.astype(np.float32), redes=args.seeds,
                            acciones=np.array(TICKERS_ACT), fechas=np.array([str(f.date()) for f in FECHAS_ACT]))
        print(f"Predicciones guardadas en {args.guardar_pred}")
    if modelo == "bloque":
        for hi, h in enumerate(HORIZONTES):
            PRED_RED[h] = pred[:, :, hi]
            if "cal" in CARRIL_P:
                PRED_CAL[h] = CARRIL_P["cal"][:, :, hi]
            if "cre" in CARRIL_P:
                PRED_CRE[h] = CARRIL_P["cre"][:, :, hi]
            if "ref" in CARRIL_P:
                PRED_REF[h] = CARRIL_P["ref"][:, :, hi]

    B = betas_rodantes(R, spyR)
    if GATES_LOG and GRUPOS:
        nombres = ["Soros/Dalio (precio y mercado)"] + list(GRUPOS)
        w = np.mean(GATES_LOG, axis=0)
        print("Peso medio que la red le dio a cada filosofía: " +
              " | ".join(f"{n} {x * 100:.0f}%" for n, x in zip(nombres, w)))
    print("\n" + "=" * 78)
    print(f"RESULTADOS modelo {modelo.upper()} (solo períodos de prueba; costo {args.cost_bps:g} pb por lado, "
          f"préstamo {args.borrow * 100:g}%/año, K={args.k} por lado)")
    print("=" * 78)
    pasan = []
    for hi, h in enumerate(HORIZONTES):
        ics = []
        for a, b in tr_list:
            for t in range(a, b + 1):
                if np.isfinite(Y[t, :, hi]).all() and np.isfinite(pred[t, :, hi]).all():
                    ics.append(spearman(pred[t, :, hi], Y[t, :, hi]))
        ics = np.array(ics)
        tstat = ics.mean() / ics.std(ddof=1) * np.sqrt(len(ics) / h) if len(ics) > 2 and ics.std() > 0 else np.nan
        print(f"\nHorizonte {h} día(s) | correlación de ranking (IC) medio {ics.mean():+.4f} (t≈{tstat:+.1f})")
        print(f"  {'modo':<18}{'bruto/año':>10}{'neto/año':>10}{'Sharpe':>8}{'MaxDD':>8}"
              f"{'tramos+':>9}{'SPY/año':>9}{'SPY Sh.':>8}  veredicto")
        for modo, nombre in (("pesos", "portafolio red"), ("long", "solo compras"), ("ls", "compras+cortos")):
            bruto, neto, spy, por_tramo = simular(
                pred[:, :, hi], R, spyR, h, modo, tr_list, args.k, args.cost_bps, args.borrow)
            sb, sn, ss = estadisticas(bruto), estadisticas(neto), estadisticas(spy)
            ok, pos = veredicto(por_tramo, sn, ss)
            if ok:
                pasan.append((h, nombre))
            print(f"  {nombre:<18}{sb['ann'] * 100:>9.1f}%{sn['ann'] * 100:>9.1f}%{sn['sharpe']:>8.2f}"
                  f"{sn['dd'] * 100:>7.1f}%{pos:>5}/{len(por_tramo):<3}{ss['ann'] * 100:>8.1f}%{ss['sharpe']:>8.2f}"
                  f"  {'PASA' if ok else 'no pasa'}")
            if modo == "ls":
                por_ls = por_tramo

        # --- cada filosofía SOLA y todas JUNTAS (sin red): compra las K con mejor puntaje ---
        if GRUPOS:
            print(f"  Filosofías sin red (compra las {args.k} con mejor puntaje de esa filosofía):")
            puntajes = {g: F[:, :, ix].mean(axis=2) for g, ix in GRUPOS.items()}
            puntajes["Todas juntas (se suman)"] = np.mean(list(puntajes.values()), axis=0)
            ruido = 1e-9 * np.random.default_rng(0).random(F.shape[:2])

            # pesos que se ajustan solos: al empezar cada tramo, más peso a la filosofía que mejor le
            # ganó a SPY en el último año (solo con resultados ya conocidos ese día)
            solas = {g: v for g, v in puntajes.items() if not g.startswith("Todas")}
            adapt = np.zeros(F.shape[:2])
            pesos_tr = []
            for a, b in tr_list:
                ventana = [(a - 252, a - h - 2)]
                sh = []
                for g, sc in solas.items():
                    _, nt, sp_, _ = simular(sc + ruido, R, spyR, h, "long", ventana, args.k, args.cost_bps, args.borrow)
                    ex = nt - sp_
                    sh.append(ex.mean() / (ex.std() + 1e-9) * np.sqrt(252))
                wg = np.exp(2.0 * (np.array(sh) - np.max(sh)))
                wg /= wg.sum()
                pesos_tr.append(wg)
                adapt[a:b + 1] = sum(w * sc[a:b + 1] for w, sc in zip(wg, solas.values()))
            puntajes["Pesos que se ajustan"] = adapt

            def fila(nombre, bruto, neto, spy, por_tramo, marca=True):
                sb, sn, ss = estadisticas(bruto), estadisticas(neto), estadisticas(spy)
                ok, pos = veredicto(por_tramo, sn, ss)
                print(f"  {nombre[:18]:<18}{sb['ann'] * 100:>9.1f}%{sn['ann'] * 100:>9.1f}%{sn['sharpe']:>8.2f}"
                      f"{sn['dd'] * 100:>7.1f}%{pos:>5}/{len(por_tramo):<3}{ss['ann'] * 100:>8.1f}%{ss['sharpe']:>8.2f}"
                      f"  {('pasaría' if ok else 'no pasa') if marca else ''}")
                return sn

            for g, sc in puntajes.items():
                fila(g, *simular(sc + ruido, R, spyR, h, "long", tr_list, args.k, args.cost_bps, args.borrow))
            print("    pesos usados en cada tramo (" + ", ".join(g.split("/")[0] for g in solas) + "): " +
                  " | ".join("/".join(f"{x * 100:.0f}" for x in w) for w in pesos_tr))

            # comparaciones para saber si el mérito es de las filosofías o de las acciones elegidas
            print(f"  Comparación (¿cualquier grupo de estas {F.shape[1]} acciones le habría ganado a SPY?):")
            fila(f"las {F.shape[1]} iguales", *simular(ruido, R, spyR, h, "todas", tr_list, args.k, args.cost_bps, 0.0))
            azar = []
            for i in range(20):
                rnd = np.random.default_rng(100 + i).random(F.shape[:2])
                _, nt, sp_, pt = simular(rnd, R, spyR, h, "long", tr_list, args.k, args.cost_bps, 0.0)
                azar.append((estadisticas(nt), sum(x > 0 for x in pt)))
            print(f"  {str(args.k) + ' al azar (x20)':<18}{'':>10}{np.mean([a[0]['ann'] for a in azar]) * 100:>9.1f}%"
                  f"{np.mean([a[0]['sharpe'] for a in azar]):>8.2f}{np.mean([a[0]['dd'] for a in azar]) * 100:>7.1f}%"
                  f"  (promedio de 20 sorteos; el mejor: {max(a[0]['ann'] for a in azar) * 100:.1f}%/año)")

        # --- ¿de dónde sale la pérdida? Cada pierna por separado (retorno bruto de la canasta) ---
        ph = pred[:, :, hi]
        bl, _, sp, _ = simular(ph, R, spyR, h, "long", tr_list, args.k, 0.0, 0.0)
        bs, _, _, _ = simular(ph, R, spyR, h, "short", tr_list, args.k, 0.0, 0.0)
        beta = lambda x: float(np.cov(x, sp)[0, 1] / np.var(sp, ddof=1))
        print(f"  piernas (bruto): comprada top{args.k} {estadisticas(bl)['ann'] * 100:+.1f}%/año (beta {beta(bl):.2f}) | "
              f"vendida bottom{args.k} {estadisticas(bs)['ann'] * 100:+.1f}%/año (beta {beta(bs):.2f}) | "
              f"SPY {estadisticas(sp)['ann'] * 100:+.1f}%/año")
        print("    (si la vendida rinde MÁS que la comprada, la red está ordenando al revés)")

        # --- señal invertida (informativa; ver nota) ---
        inv = -ph
        causal = ph.copy()
        for i, (a, b) in enumerate(tr_list):
            if i > 0 and por_ls[i - 1] < 0:      # el tramo anterior perdió: este se opera al revés
                causal[a:b + 1] = -causal[a:b + 1]
        for etiqueta, pr in (("cortos INVERTIDO*", inv), ("ls signo tramo prev", causal)):
            bruto, neto, spy, por_tramo = simular(pr, R, spyR, h, "ls", tr_list, args.k, args.cost_bps, args.borrow)
            sb, sn, ss = estadisticas(bruto), estadisticas(neto), estadisticas(spy)
            ok, pos = veredicto(por_tramo, sn, ss)
            print(f"  {etiqueta:<18}{sb['ann'] * 100:>9.1f}%{sn['ann'] * 100:>9.1f}%{sn['sharpe']:>8.2f}"
                  f"{sn['dd'] * 100:>7.1f}%{pos:>5}/{len(por_tramo):<3}{ss['ann'] * 100:>8.1f}%{ss['sharpe']:>8.2f}"
                  f"  {'pasaría' if ok else 'no pasa'}")
        print("    * el signo se invirtió mirando estos mismos resultados: solo orienta, no vale como prueba.")
        print("      'signo tramo prev' decide el signo de cada tramo con el tramo anterior (sin mirar adelante).")

        # --- neutral al mercado: el beta total de compras + ventas es cero ---
        print("  Neutral al mercado (beta ~0, así el alza o baja del mercado no decide el resultado):")
        bruto, neto, spy, por_n = simular(ph, R, spyR, h, "lsn", tr_list, args.k, args.cost_bps, args.borrow, beta=B)
        causal_n = ph.copy()
        for i, (a, b) in enumerate(tr_list):
            if i > 0 and por_n[i - 1] < 0:
                causal_n[a:b + 1] = -causal_n[a:b + 1]
        for etiqueta, pr in (("neutral", ph), ("neutral INVERTIDO*", -ph), ("neutral signo prev", causal_n)):
            bruto, neto, spy, por_tramo = simular(pr, R, spyR, h, "lsn", tr_list, args.k,
                                                  args.cost_bps, args.borrow, beta=B)
            sb, sn, ss = estadisticas(bruto), estadisticas(neto), estadisticas(spy)
            ok, pos = veredicto(por_tramo, sn, ss)
            if etiqueta == "neutral" and ok:
                pasan.append((h, "compras+cortos neutral"))
            bt = float(np.cov(neto, spy)[0, 1] / np.var(spy, ddof=1))
            print(f"  {etiqueta:<18}{sb['ann'] * 100:>9.1f}%{sn['ann'] * 100:>9.1f}%{sn['sharpe']:>8.2f}"
                  f"{sn['dd'] * 100:>7.1f}%{pos:>5}/{len(por_tramo):<3}  beta real {bt:+.2f}"
                  f"  {'PASA' if ok and etiqueta == 'neutral' else ('pasaría' if ok else 'no pasa')}")

    return pasan


def resumen(pasan, n_modelos):
    print("\n" + "-" * 78)
    print("Vara: ganancia neta positiva en la mayoría de los tramos, retorno anual neto > 0 y")
    print("Sharpe mayor que el de comprar SPY en los mismos días.")
    if pasan:
        print("Configuraciones que pasan: " + ", ".join(f"modelo {m}, {n} a {h}d" for m, h, n in pasan))
        print(f"OJO: se probaron {3 * len(HORIZONTES) * n_modelos} combinaciones sobre los mismos datos; elegir la mejor infla el")
        print("resultado. Además la lista de acciones son las del S&P 500 de HOY (sesgo de")
        print("supervivencia: las que salieron del índice no están). Si pasa, confirmar en paper trading antes de usar dinero real.")
    else:
        print("Ninguna configuración pasa la vara: con estos datos no hay evidencia de ventaja real.")


if __name__ == "__main__":
    main()
