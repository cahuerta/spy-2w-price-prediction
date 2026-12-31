"""
operar_paper.py — Paper trading (dinero ficticio en Alpaca) de la estrategia que pasó la prueba:
"Todas juntas" ESCALONADA: el dinero en 3 carteras de 10 acciones; cada una rota cada 3 meses, pero
en meses distintos (cartera 1: ene/abr/jul/oct; cartera 2: feb/may/ago/nov; cartera 3: mar/jun/sep/dic).
Así cada mes rota un tercio, que es la versión que mejor salió en la prueba.

Cada día hábil:
  1. Arma el ranking "Todas juntas" (Buffett/Munger, Graham, Lynch, Kiyosaki y Musk, a partes
     iguales) entre las 150 acciones más líquidas del S&P 500, con cifras de la SEC ya publicadas.
  2. Muestra el portafolio actual de la cuenta paper, el ranking de hoy y cuánto le va contra SPY.
  3. Calcula qué tiene cada cartera: las 10 mejores del ranking del día en que le tocó rotar
     (se recalcula con los datos que existían ese día, así no hace falta guardar nada).
  4. El primer día hábil de cada mes, si la cuenta no tiene acciones o si se pide "forzar": ajusta
     la cuenta a la suma de las 3 carteras (deja 1% en efectivo para costos).

Usa las mismas llaves de Alpaca (las de paper trading, que empiezan con PK). Nunca opera dinero real:
el cliente se crea siempre con paper=True.
"""

import argparse
import os
import sys
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import validar_red as vr

K = 10                 # acciones en el portafolio
LIQUIDAS = 150         # universo: las más líquidas del S&P 500
EFECTIVO = 0.01        # parte que se deja sin invertir
PARTES = 3             # carteras escalonadas
MAX_SECTOR = 3         # máximo de acciones del mismo sector en cada cartera
MIN_ORDEN = 25.0       # no se mandan órdenes menores a esto (USD)
EFECTIVO_MAX = 0.03    # si el efectivo libre pasa del 3% de la cuenta, se invierte ese día aunque no toque rotar


def ranking_hoy():
    tickers = vr.obtener_universo("sp500")
    df = vr.descargar_alpaca(1.6, "paper_barras.csv", True, tickers + [vr.BENCH], raw=True)
    p = vr.a_paneles(df)
    p, buenos = vr.limpiar(p)
    c, v = p["close"], p["volume"]
    liq = (c[buenos] * v[buenos]).iloc[-252:].mean()
    liq = liq[c[buenos].iloc[-1] >= 10].sort_values(ascending=False)
    elegidas = list(liq.index[:LIQUIDAS])
    print(f"Universo: las {len(elegidas)} más líquidas del último año (precio >= 10 USD).")

    fund = vr.descargar_fundamentales(elegidas, "paper_sec.json", True)
    fechas = c.index
    Ff, grupos = vr.panel_fundamentales(fund, elegidas, fechas, c)
    puntajes = {g: Ff[-1][:, ix].mean(axis=1) for g, ix in grupos.items()}
    serie = np.mean([Ff[:, :, ix].mean(axis=2) for ix in grupos.values()], axis=0)   # [días, acciones]
    tabla = pd.DataFrame(puntajes, index=elegidas)
    tabla["Todas juntas"] = serie[-1]
    tabla["precio"] = c[elegidas].iloc[-1].values
    serie = pd.DataFrame(serie, index=fechas, columns=elegidas)
    return tabla.sort_values("Todas juntas", ascending=False), fechas[-1], c[vr.BENCH], serie


def carteras(serie):
    """Para cada cartera: el mes en que rotó por última vez y sus 10 acciones (ranking del último
    cierre antes de ese día)."""
    hoy = pd.Timestamp(datetime.now(vr.timezone.utc)).tz_convert("America/New_York").tz_localize(None).normalize()
    fechas = serie.index
    out = []
    for j in range(PARTES):
        mes = hoy.to_period("M")
        while (mes.month - 1) % PARTES != j:
            mes -= 1
        previas = fechas[fechas < mes.start_time]
        d = previas[-1]
        fila = serie.loc[d]
        idx = vr.elegir(fila.values, K, [vr.SECTOR_DE.get(t) for t in fila.index], MAX_SECTOR)
        out.append((j + 1, mes, d, list(fila.index[idx])))
    return out


def es_inicio_mes(ultima_sesion):
    hoy = pd.Timestamp(datetime.now(vr.timezone.utc)).tz_convert("America/New_York").tz_localize(None).normalize()
    return ultima_sesion.to_period("M") != hoy.to_period("M")


ANCLA = "2026-12-01"   # primer día del paper trading de la red (desde aquí se cuentan los días)
CADA = 21              # cada cartera rota cada 21 días hábiles; hay 3, desfasadas 7 días
PARTES_R, K_R, CADA_R = 5, 5, 5   # rebotes: 5 partes de 5 acciones; cada parte se mantiene 5 días (rota una por día)
USO_EFECTIVO = 1.0     # parte del efectivo libre (lo que el filtro de mercado no invierte) que va a rebotes
REG = {}              # lo que pasó en esta corrida (se guarda en la bitácora de la página)


def plan_red():
    """Calendario de la red: cuántos días hábiles van desde el ancla, qué cartera rota hoy y la
    exposición del filtro de mercado. Solo baja SPY y VIXY (rápido)."""
    df = vr.descargar_alpaca(2.0, "paper_spy.csv", True, [vr.BENCH])
    c = vr.a_paneles(df)["close"]
    expo = vr.exposicion(c[vr.BENCH], c["VIXY"] if "VIXY" in c.columns else None)
    pasadas = c.index[c.index >= pd.Timestamp(ANCLA)]
    n_hoy = len(pasadas)                         # hoy es la sesión número n_hoy (0 = primer día)
    rota_hoy = [j for j in range(PARTES) if n_hoy == 0 or (n_hoy - 7 * j) % CADA == 0]
    ult = {}
    for j in range(PARTES):
        n = n_hoy
        while n > 0 and (n - 7 * j) % CADA != 0:
            n -= 1
        ult[j] = n                               # sesión de su última rotación (0 = el ancla)
    # fecha de los datos con que decidió cada cartera: el cierre anterior a esa sesión
    sesiones = list(pasadas) + [None]            # None = hoy (aún sin barra)
    previo = {}
    for j, n in ult.items():
        if sesiones[n] is None:
            previo[j] = c.index[-1]
        else:
            pos = c.index.get_loc(sesiones[n])
            previo[j] = c.index[max(pos - 1, 0)]
    return n_hoy, rota_hoy, previo, ult, float(expo[-1]), float(expo[-2]), c[vr.BENCH]


def objetivo_red(previo, expo_hoy, recalcular, guardadas, rebotes_calc, rebotes_guardados):
    """Pesos objetivo de las dos redes:
    - Carteras 21 días: 3 carteras de 10 acciones, cada una con 1/3 de lo que el filtro de mercado deja
      invertir. Igual que en la validación, cada cartera mantiene sus acciones hasta su propia rotación: solo
      se recalculan las de 'recalcular'; las demás quedan con las guardadas en la bitácora.
    - Rebotes 5 días (pronóstico a 5 días de la misma red): usan el efectivo libre (1 - exposición) x
      USO_EFECTIVO, en 5 partes de 5 acciones; cada parte se mantiene 5 días y cada día rota una.
      'rebotes_calc' = partes que se eligen hoy; 'rebotes_guardados' = {parte: (sesión, fecha, acciones)}."""
    calc = {j: d for j, d in previo.items() if j in recalcular or j not in guardadas}
    elegidas = {j: guardadas[j] for j in previo if j not in calc}
    reb = {j: v for j, v in rebotes_guardados.items() if j not in rebotes_calc}
    if calc or rebotes_calc:
        import torch
        if not os.path.exists("modelo_red.pt"):
            sys.exit("No hay modelo entrenado (modelo_red.pt). Corre primero 'Entrenar red (producción)'.")
        ck = torch.load("modelo_red.pt", weights_only=False)
        REG["modelo"] = str(ck["entrenado_hasta"])
        print(f"Modelo: entrenado con datos hasta {ck['entrenado_hasta']} ({len(ck['estados'])} redes, "
              f"{len(ck['acciones'])} acciones).")
        a = vr.crear_parser().parse_args(["--years", "3", "--refresh", "--sin-noticias", "--feed", "sip", "--horizontes",
                                          ",".join(str(h) for h in ck["horizontes"])]
                                         + (["--alertas"] if ck.get("alertas") else []))   # la capa de alertas
        p, tk, F, Y, R, spyR, fechas = vr.preparar(a)
        if calc:
            filas = {j: fechas.get_loc(d) if d in fechas else len(fechas) - 1 for j, d in calc.items()}
            nombres, sc = vr.puntajes_red(ck, F, tk, list(filas.values()))
            for (j, fila), puntos in zip(filas.items(), sc):
                elegidas[j] = (fechas[fila].date(), [nombres[i] for i in np.argsort(-puntos)[:K]])
        if rebotes_calc:
            nombres, sc = vr.puntajes_red(ck, F, tk, [len(fechas) - 1], h=CADA_R)
            top = [nombres[i] for i in np.argsort(-sc[0])[:K_R]]
            for j, n in rebotes_calc.items():
                reb[j] = (n, fechas[-1].date(), top)
    objetivo, carts = {}, []
    for j in sorted(elegidas):
        d, top = elegidas[j]
        carts.append((j + 1, d, list(top)))
        for t in top:
            objetivo[t] = objetivo.get(t, 0.0) + expo_hoy / (K * PARTES)
    libre = (1.0 - expo_hoy) * USO_EFECTIVO
    if libre > 0:
        for j in sorted(reb):
            for t in reb[j][2]:
                objetivo[t] = objetivo.get(t, 0.0) + libre / (K_R * PARTES_R)
    return tope_por_sector(objetivo), carts, reb


# Red viva: la red que aprende cada día maneja el 50% de ESTA MISMA cuenta. Apagada hasta que la prueba dé
# resultado (poner True para activarla). Lee sus pesos de red_viva.json (rama 'red-viva').
MITAD_RED_VIVA = False
PARTE_RED_VIVA = 0.50


def pesos_red_viva(archivo="red_viva.json", max_dias=4):
    """Los pesos que la red viva quiere hoy ({acción: peso}, SPY incluido), o None si no hay o están viejos."""
    try:
        d = json.load(open(archivo))
        h = d["hoy"]
        if (datetime.now(timezone.utc).date() - datetime.fromisoformat(h["fecha"]).date()).days > max_dias:
            print("Red viva: sus pesos están viejos; hoy no se usan.")
            return None
        w = dict(h["acciones"])
        w[vr.BENCH] = w.get(vr.BENCH, 0.0) + float(h["spy"])
        tot = sum(w.values())
        return {k: v / tot for k, v in w.items() if v > 0} if tot > 0 else None
    except Exception as e:  # noqa: BLE001
        print("Red viva: no hay pesos para hoy:", e)
        return None


TOPE_SECTOR = None   # sin tope por sector: el de 40% dio resultado mixto (perdió en la validación del 24-dic) y dejaba efectivo parado


def tope_por_sector(objetivo, tope=TOPE_SECTOR):
    """Igual que vr.tope_sector en la validación: si un sector pasa del tope, se baja a ese tope y lo que
    sobra se reparte, en la misma proporción, entre las acciones que ya se tienen de los otros sectores
    (sin elegir acciones nuevas). Si no hay otras, queda en efectivo."""
    if not objetivo or tope is None:
        return objetivo
    if not vr.SECTOR_DE:
        try:
            vr.obtener_universo(vr.crear_parser().parse_args([]).universo)   # llena el sector de cada acción
        except Exception as e:  # noqa: BLE001
            print(f"No pude leer los sectores ({e}): va sin tope por sector.")
            return objetivo
    tk = list(objetivo)
    sec = [vr.SECTOR_DE.get(t) for t in tk]
    W = np.array([[objetivo[t] for t in tk] + [0.0]])
    W = vr.tope_sector(W, sec, tope)
    nuevo = {t: float(W[0, i]) for i, t in enumerate(tk) if W[0, i] > 0}
    antes = {}
    for t, s_ in zip(tk, sec):
        antes[s_ or "?"] = antes.get(s_ or "?", 0.0) + objetivo[t]
    pasados = {s_: v for s_, v in antes.items() if v > tope + 1e-6}
    if pasados:
        print("Tope por sector (" + f"{tope:.0%}): " + ", ".join(f"{s_} {v:.0%} -> {tope:.0%}" for s_, v in pasados.items()))
    return nuevo


def main():
    try:
        correr()
    finally:
        if REG.get("estrategia") == "red":
            try:
                publicar_registro()
            except Exception as e:  # noqa: BLE001  (la página nunca debe frenar la operación)
                print(f"\nNo se pudo actualizar la página de seguimiento: {e}")


def correr():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--forzar", action="store_true", help="rebalancear hoy aunque no sea inicio de trimestre")
    ap.add_argument("--solo-mostrar", action="store_true", help="no mandar órdenes, solo mostrar qué haría")
    ap.add_argument("--estrategia", choices=["red", "regla"], default="red",
                    help="red: red grande 21d + filtro de mercado (la validada); regla: 'Todas juntas' escalonada")
    args = ap.parse_args()

    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    if not key or not secret:
        sys.exit("Faltan ALPACA_API_KEY y ALPACA_SECRET_KEY.")
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest

    cli = TradingClient(key, secret, paper=True)          # siempre cuenta de práctica
    cuenta = cli.get_account()
    equity = float(cuenta.equity)
    posiciones = {ps.symbol: float(ps.market_value) for ps in cli.get_all_positions()}
    abierto = cli.get_clock().is_open
    pendientes = cli.get_orders()          # órdenes abiertas (aún sin ejecutar)

    if args.estrategia == "red":
        n_hoy, rota_hoy, previo, ult, expo_hoy, expo_ayer, spy = plan_red()
        # rotaciones que tocaban y no se hicieron (p. ej. GitHub corrió tarde y no se mandó nada): se hacen ahora
        hechas = rotaciones_hechas()
        atrasadas = [j for j in range(PARTES) if posiciones and j not in rota_hoy and ult[j] > hechas.get(str(j), 0)]
        rotan = sorted(set(rota_hoy) | set(atrasadas))
        # rebotes: solo si queda efectivo libre; cada día rota UNA parte, como en la validación. Si hay varias
        # atrasadas (GitHub no corrió algún día), se renueva solo la más antigua: renovarlas todas el mismo día
        # las dejaría con las mismas acciones (pasó el 18-dic). Las partes que aún no existen se llenan todas.
        reb_guard = rebotes_guardados()
        reb_toca = {}
        if expo_hoy < 1 and USO_EFECTIVO > 0:
            vencidas = []
            for j in range(PARTES_R):
                ult_r = n_hoy - ((n_hoy - j) % CADA_R)
                if j not in reb_guard or args.forzar:
                    reb_toca[j] = ult_r
                elif reb_guard[j][0] < ult_r:
                    vencidas.append((reb_guard[j][0], j, ult_r))
            if vencidas:
                _, j, ult_r = min(vencidas)        # la que lleva más tiempo sin renovarse
                reb_toca[j] = ult_r
        motivo = ("forzado" if args.forzar else "cuenta sin acciones" if not posiciones else
                  f"rota la cartera {', '.join(str(j + 1) for j in rotan)}"
                  + (" (pendiente de un día anterior)" if atrasadas else "") if rotan else
                  "cambió el filtro de mercado" if expo_hoy != expo_ayer else "")
        if reb_toca and not args.forzar:
            motivo = (motivo + " + " if motivo else "") + (
                f"rebotes: rota la parte {', '.join(str(j + 1) for j in sorted(reb_toca))}")
        # efectivo parado (p. ej. lo dejó el tope por sector o compras chicas que no se hicieron): se invierte
        # en las mismas acciones que ya corresponde tener, sin cambiar ninguna
        sobra = float(cuenta.cash) / equity - EFECTIVO if equity else 0.0
        invertir_libre = posiciones and sobra > EFECTIVO_MAX
        if MITAD_RED_VIVA and pesos_red_viva() is not None:
            motivo = (motivo + " + " if motivo else "") + "la red viva decide su mitad de hoy"
        if invertir_libre:
            motivo = (motivo + " + " if motivo else "") + f"invertir efectivo libre ({sobra * 100:.0f}% de la cuenta)"
        REG.update(estrategia="red", dia=n_hoy, expo=expo_hoy, spy=spy, rota_hoy=[j + 1 for j in rotan],
                   abierto=abierto, ult={str(j): ult[j] for j in range(PARTES)},
                   proxima={j + 1: ((-(n_hoy - 7 * j)) % CADA) or CADA for j in range(PARTES)})
        print("\n" + "=" * 70)
        print(f"PAPER TRADING — carteras 21d + rebotes 5d con el efectivo libre — día hábil {n_hoy} desde {ANCLA}")
        print("=" * 70)
        print(f"Cuenta paper: {equity:,.2f} USD | efectivo {float(cuenta.cash):,.2f} USD | "
              f"mercado {'ABIERTO' if abierto else 'cerrado'} | filtro de mercado: invertir {expo_hoy * 100:.0f}%")
        for j in range(PARTES):
            print(f"  Cartera {j + 1}: decide con datos del {previo[j].date()}"
                  + ("  <- rota hoy" if j in rota_hoy else "  <- rotación pendiente: se hace hoy" if j in atrasadas else ""))
        print("\nPosiciones actuales:")
        for sym, mv in sorted(posiciones.items(), key=lambda x: -x[1]):
            print(f"  {sym:<6} {mv:>11,.2f} USD ({mv / equity * 100:4.1f}%)")
        if not posiciones:
            print("  (ninguna)")
        libre = (1 - expo_hoy) * USO_EFECTIVO
        print(f"  Rebotes: {libre * 100:.0f}% de la cuenta (efectivo libre)"
              + (f"; hoy se eligen las partes {', '.join(str(j + 1) for j in sorted(reb_toca))}" if reb_toca else ""))
        if not motivo:
            print("\nHoy no toca operar (ninguna cartera rota, no hay rebotes que renovar y el filtro de mercado no cambió).")
            REG["rotaciones_ok"] = True
            return
        if pendientes and not args.forzar:
            print(f"\nHay {len(pendientes)} órdenes pendientes; no se recalcula hoy.")
            return
        print(f"\n¿Ajustar hoy? SÍ ({motivo}). Calculando con la red...")
        # cada cartera mantiene sus acciones hasta su propia rotación (como en la validación); se recalculan
        # todas solo si la cuenta está vacía o se fuerza
        guardadas = {c["n"] - 1: (c["datos"], c["acciones"]) for c in carteras_guardadas()}
        recalcular = set(range(PARTES)) if (args.forzar or not posiciones) else set(rotan)
        if guardadas and recalcular != set(range(PARTES)):
            print("Carteras que se recalculan hoy: " + (", ".join(str(j + 1) for j in sorted(recalcular)) or "ninguna")
                  + " (las demás mantienen sus acciones hasta su rotación)")
        reb_vivos = reb_guard if expo_hoy < 1 else {}       # con el mercado sano no hay rebotes
        objetivo, carts, reb = objetivo_red(previo, expo_hoy, recalcular, guardadas, reb_toca, reb_vivos)
        if MITAD_RED_VIVA:
            wv = pesos_red_viva()
            if wv:
                # una sola cuenta: 50% lo decide el sistema actual y 50% la red viva; una sola tanda de órdenes
                tot_a = sum(objetivo.values()) or 1.0
                mezcla = {k: (1 - PARTE_RED_VIVA) * v for k, v in objetivo.items()}
                for k, v in wv.items():
                    mezcla[k] = mezcla.get(k, 0.0) + PARTE_RED_VIVA * v * tot_a
                objetivo = mezcla
                REG["red_viva"] = wv
                print(f"\nRed viva: maneja el {PARTE_RED_VIVA * 100:.0f}% de la cuenta ({len(wv)} posiciones).")
        REG["motivo"] = motivo
        REG["carteras"] = [{"n": j, "datos": str(d), "acciones": list(accs)} for j, d, accs in carts]
        REG["rebotes"] = [{"p": j + 1, "n": n, "datos": str(d), "acciones": list(accs)}
                          for j, (n, d, accs) in sorted(reb.items())]
        if reb:
            print(f"\nRebotes (cada parte {libre / PARTES_R * 100:.1f}% de la cuenta, se mantiene {CADA_R} días):")
            for j, (n, d, accs) in sorted(reb.items()):
                print(f"  Parte {j + 1} (datos del {d}): {', '.join(accs)}")
        print("\nCarteras (cada una con 1/3 del dinero invertido):")
        for j, d, accs in carts:
            print(f"  Cartera {j} (datos del {d}): {', '.join(accs)}")
        print("\nPeso objetivo de cada acción:")
        for a_, w in sorted(objetivo.items(), key=lambda x: -x[1]):
            print(f"  {a_:<6} {w * 100:4.1f}%  ahora {posiciones.get(a_, 0.0) / equity * 100:4.1f}%")
        toca = True
        return ejecutar_ordenes(args, cli, equity, posiciones, objetivo, pendientes, abierto,
                                MarketOrderRequest, OrderSide, TimeInForce,
                                efectivo=float(cuenta.cash) if invertir_libre else None)

    tabla, ultima, spy, serie = ranking_hoy()
    carts = carteras(serie)
    objetivo = {}
    for _, _, _, accs in carts:
        for a in accs:
            objetivo[a] = objetivo.get(a, 0.0) + 1.0 / (K * PARTES)
    top = list(objetivo)

    print("\n" + "=" * 70)
    print(f"PAPER TRADING — 'Todas juntas' escalonada — datos al {ultima.date()}")
    print("=" * 70)
    print(f"Cuenta paper: {equity:,.2f} USD | efectivo {float(cuenta.cash):,.2f} USD | "
          f"mercado {'ABIERTO' if abierto else 'cerrado'}")
    try:
        from alpaca.trading.requests import GetPortfolioHistoryRequest
        hist = cli.get_portfolio_history(GetPortfolioHistoryRequest(period="1A", timeframe="1D"))
    except Exception:  # noqa: BLE001
        hist = None
    if hist is not None and hist.equity and len([e for e in hist.equity if e]) > 1:
        eq = [e for e in hist.equity if e]
        ts = [pd.Timestamp(t, unit="s").normalize() for t, e in zip(hist.timestamp, hist.equity) if e]
        spy_ini = spy.asof(ts[0])
        print(f"Desde {ts[0].date()}: cuenta {(eq[-1] / eq[0] - 1) * 100:+.2f}% | "
              f"SPY {(spy.iloc[-1] / spy_ini - 1) * 100:+.2f}% (mismo período)")

    print("\nPosiciones actuales:")
    if posiciones:
        for sym, mv in sorted(posiciones.items(), key=lambda x: -x[1]):
            marca = "" if sym in top else "   <- ya no está en ninguna cartera"
            print(f"  {sym:<6} {mv:>11,.2f} USD ({mv / equity * 100:4.1f}%){marca}")
    else:
        print("  (ninguna)")

    print("\nCarteras (cada una con 1/3 del dinero):")
    for j, mes, d, accs in carts:
        print(f"  Cartera {j}: rotó en {mes} (ranking del {d.date()}): {', '.join(accs)}")
    print("\nPeso objetivo de cada acción (suma de las 3 carteras):")
    for a, w in sorted(objetivo.items(), key=lambda x: -x[1]):
        print(f"  {a:<6} {w * 100:4.1f}%  ahora {posiciones.get(a, 0.0) / equity * 100:4.1f}%")
    print(f"\nRanking 'Todas juntas' de hoy (top {K + 5}; puntaje de -0.5 a +0.5):")
    cols = [c for c in tabla.columns if c not in ("precio",)]
    print("  " + "símbolo".ljust(8) + "".join(c.split("/")[0][:9].rjust(10) for c in cols))
    for sym, fila in tabla.head(K + 5).iterrows():
        print("  " + sym.ljust(8) + "".join(f"{fila[c]:>10.2f}" for c in cols) + f"  {vr.SECTOR_DE.get(sym, '?'):<4}"
              + ("  *" if sym in top else ""))

    toca = args.forzar or not posiciones or es_inicio_mes(ultima)
    print(f"\n¿Ajustar hoy? {'SÍ' if toca else 'no'} "
          f"({'forzado' if args.forzar else 'cuenta sin acciones' if not posiciones else 'primer día hábil del mes' if toca else 'se ajusta el primer día hábil de cada mes'})")
    if not toca:
        return
    ejecutar_ordenes(args, cli, equity, posiciones, objetivo, pendientes, abierto,
                     MarketOrderRequest, OrderSide, TimeInForce)


def ejecutar_ordenes(args, cli, equity, posiciones, objetivo, pendientes, abierto,
                     MarketOrderRequest, OrderSide, TimeInForce, efectivo=None):
    """'efectivo' (si viene): hay efectivo parado; se completan TODAS las compras que faltan (sin el
    margen del 1%), repartiendo solo el efectivo que hay, para no endeudarse."""
    invertible = equity * (1 - EFECTIVO)
    ordenes = []
    for sym, mv in posiciones.items():
        if sym not in objetivo:
            ordenes.append((sym, -mv, "cerrar"))
    compras_chicas = []
    for sym, w in objetivo.items():
        dif = invertible * w - posiciones.get(sym, 0.0)
        # solo se corrigen diferencias que valgan la pena (>1% de la cuenta) o acciones nuevas
        if abs(dif) >= max(MIN_ORDEN, 0.01 * equity) or (sym not in posiciones and dif >= MIN_ORDEN):
            ordenes.append((sym, dif, "ajustar"))
        elif efectivo is not None and dif >= MIN_ORDEN:
            compras_chicas.append((sym, dif, "ajustar"))
    if efectivo is not None:
        ordenes += compras_chicas
        ventas = sum(-m for _, m, _ in ordenes if m < 0)
        compras = sum(m for _, m, _ in ordenes if m > 0)
        disponible = efectivo + ventas - EFECTIVO * equity
        if compras > disponible > 0:
            f = disponible / compras
            ordenes = [(sym, m * f if m > 0 else m, t) for sym, m, t in ordenes]
            ordenes = [o for o in ordenes if o[1] < 0 or o[1] >= MIN_ORDEN]
    ordenes.sort(key=lambda o: o[1])                   # primero ventas, después compras

    print("\nÓrdenes:")
    for sym, monto, tipo in ordenes:
        print(f"  {'vender' if monto < 0 else 'comprar'} {sym:<6} {abs(monto):>10,.2f} USD ({tipo})")
    if not ordenes:
        print("  (nada que hacer, ya está balanceado)")
    if pendientes:
        print(f"\nHay {len(pendientes)} órdenes pendientes de una corrida anterior; no se mandan más hoy.")
        return
    if args.solo_mostrar:
        print("\nNo se mandaron órdenes (solo mostrar).")
        return
    if not abierto:
        # GitHub a veces corre horas tarde, con la bolsa cerrada: Alpaca deja las órdenes en cola y las
        # ejecuta en la próxima apertura (así no se pierde una rotación)
        print("\nBolsa cerrada: las órdenes quedan en cola y se ejecutan en la próxima apertura.")
    errores = 0
    for sym, monto, tipo in ordenes:
        try:
            if tipo == "cerrar":
                cli.close_position(sym)
            else:
                cli.submit_order(MarketOrderRequest(
                    symbol=sym, notional=round(abs(monto), 2),
                    side=OrderSide.BUY if monto > 0 else OrderSide.SELL, time_in_force=TimeInForce.DAY))
            print(f"  enviada: {sym}")
            REG.setdefault("ordenes", []).append(
                {"accion": sym, "lado": "compra" if monto > 0 else "venta", "monto": round(abs(monto), 2),
                 "tipo": "salir" if tipo == "cerrar" else "ajustar", "motivo": REG.get("motivo", "")})
        except Exception as e:  # noqa: BLE001
            errores += 1
            print(f"  ERROR en {sym}: {e}")
    REG["rotaciones_ok"] = errores == 0      # si algo falló, la próxima corrida lo reintenta


CARPETA = "registro"   # rama 'registro' (la publica GitHub Pages): index.html + bitacora.json + datos.json


def carteras_guardadas():
    """Acciones de cada cartera tal como quedaron en su última rotación (bitácora)."""
    import json
    try:
        return json.load(open(os.path.join(CARPETA, "bitacora.json"))).get("carteras", [])
    except Exception:  # noqa: BLE001
        return []


def rebotes_guardados():
    """Partes de rebotes vigentes (bitácora): {parte: (sesión en que se eligió, fecha de datos, acciones)}."""
    import json
    try:
        r = json.load(open(os.path.join(CARPETA, "bitacora.json"))).get("rebotes", [])
        return {x["p"] - 1: (x["n"], x["datos"], x["acciones"]) for x in r}
    except Exception:  # noqa: BLE001
        return {}


def rotaciones_hechas():
    """Última rotación ejecutada de cada cartera (sesión desde el ancla), guardada en la bitácora."""
    import json
    ruta = os.path.join(CARPETA, "bitacora.json")
    try:
        return json.load(open(ruta)).get("rotaciones", {})
    except Exception:  # noqa: BLE001
        return {}


def _num(x):
    return None if x is None else round(float(x), 4)


def publicar_registro():
    """Guarda lo de hoy en la bitácora (nunca se borra) y arma datos.json para la página: valor de la
    cuenta día a día contra el mismo dinero en SPY, posiciones con precio de compra y ganancia, acciones
    ya vendidas con su resultado, carteras y próximas rotaciones."""
    import json
    import requests
    from alpaca.common.enums import Sort
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import QueryOrderStatus
    from alpaca.trading.requests import GetOrdersRequest, GetPortfolioHistoryRequest

    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_SECRET_KEY")
    cli = TradingClient(key, secret, paper=True)
    if REG.get("ordenes") and REG.get("abierto"):   # esperar a que se completen las compras/ventas recién enviadas
        import time
        for _ in range(18):
            if not cli.get_orders():
                break
            time.sleep(10)
    nyc = pd.Timestamp(datetime.now(vr.timezone.utc)).tz_convert("America/New_York")
    hoy = str(nyc.date())
    os.makedirs(CARPETA, exist_ok=True)
    ruta_b = os.path.join(CARPETA, "bitacora.json")
    bit = json.load(open(ruta_b)) if os.path.exists(ruta_b) else {"dias": {}, "carteras": [], "operaciones": {}}

    # --- bitácora del día (varias corridas al día se juntan en una sola entrada) ---
    ent = bit["dias"].setdefault(hoy, {"ordenes": []})
    ent.update({k: REG[k] for k in ("dia", "expo", "rota_hoy") if k in REG})
    if REG.get("ordenes"):
        ent["ordenes"] += REG["ordenes"]
    if REG.get("motivo") and (REG.get("ordenes") or not ent.get("motivo")):
        ent["motivo"] = REG["motivo"]
    if REG.get("carteras") and REG.get("rotaciones_ok"):   # solo si las órdenes se mandaron de verdad
        bit["carteras"], bit["carteras_desde"] = REG["carteras"], hoy
        bit["rebotes"] = REG.get("rebotes", [])
    if REG.get("modelo"):
        bit["modelo"] = REG["modelo"]
    if REG.get("red_viva") and REG.get("rotaciones_ok") and not bit.get("red_viva_desde"):
        bit["red_viva_desde"] = hoy                      # desde aquí la cuenta es 50% actual + 50% red viva
    if REG.get("rotaciones_ok") and REG.get("ult"):      # cada cartera queda al día con su última rotación
        bit["rotaciones"] = dict(REG["ult"])

    # --- operaciones ejecutadas (se acumulan por id, así no se pierden aunque Alpaca limite la consulta) ---
    desde = max(pd.Timestamp(ANCLA), pd.Timestamp(nyc.date()) - pd.Timedelta(days=45))
    for o in cli.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, after=desde, limit=500,
                                             direction=Sort.ASC)):
        if o.filled_at is None or not o.filled_qty or float(o.filled_qty) == 0:
            continue
        bit["operaciones"][str(o.id)] = {
            "f": str(pd.Timestamp(o.filled_at).tz_convert("America/New_York").date()), "t": str(o.filled_at),
            "accion": o.symbol, "lado": "compra" if o.side.value == "buy" else "venta",
            "cant": float(o.filled_qty), "precio": float(o.filled_avg_price)}
    with open(ruta_b, "w") as f:
        json.dump(bit, f, ensure_ascii=False, indent=1)

    # --- ganancia ya realizada (acciones vendidas), costo promedio ---
    abiertas, cerradas, realizada = {}, [], 0.0
    for op in sorted(bit["operaciones"].values(), key=lambda x: x["t"]):
        a = abiertas.setdefault(op["accion"], {"cant": 0.0, "costo": 0.0, "desde": op["f"], "invertido": 0.0,
                                               "vendido": 0.0, "cant_v": 0.0, "gan": 0.0})
        q, p = op["cant"], op["precio"]
        if op["lado"] == "compra":
            if a["cant"] <= 1e-9:
                a.update(desde=op["f"])
            a["cant"] += q
            a["costo"] += q * p
            a["invertido"] += q * p
        else:
            prom = a["costo"] / a["cant"] if a["cant"] > 1e-9 else p
            g = q * (p - prom)
            a["gan"] += g
            realizada += g
            a["vendido"] += q * p
            a["cant_v"] += q
            a["cant"] -= q
            a["costo"] -= q * prom
            if a["cant"] <= 1e-6:
                cerradas.append({"accion": op["accion"], "desde": a["desde"], "hasta": op["f"],
                                 "compra": round(a["invertido"] / max(a["cant_v"], 1e-9), 4),
                                 "venta": round(a["vendido"] / a["cant_v"], 4), "ganancia": round(a["gan"], 2),
                                 "pct": round(a["gan"] / a["invertido"] * 100, 2) if a["invertido"] else 0.0})
                del abiertas[op["accion"]]

    # --- aportes y retiros de dinero (para comparar justo con SPY) ---
    flujos = {}
    try:
        r = requests.get("https://paper-api.alpaca.markets/v2/account/activities",
                         params={"activity_types": "CSD,CSW", "after": ANCLA},
                         headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}, timeout=30)
        for a in r.json() if r.ok else []:
            d = str(a.get("date", ""))[:10]
            flujos[d] = flujos.get(d, 0.0) + float(a.get("net_amount", 0))
    except Exception as e:  # noqa: BLE001
        print(f"  (no se pudieron leer aportes/retiros: {e})")

    # --- valor de la cuenta día a día vs el mismo dinero en SPY ---
    cuenta = cli.get_account()
    h = cli.get_portfolio_history(GetPortfolioHistoryRequest(period="1A", timeframe="1D"))
    serie = {}
    for t, e in zip(h.timestamp or [], h.equity or []):
        if e:
            d = pd.Timestamp(t, unit="s", tz="UTC").tz_convert("America/New_York").date()
            if str(d) >= ANCLA:
                serie[str(d)] = float(e)
    serie[hoy] = float(cuenta.equity)
    spy = REG["spy"].copy()
    spy.index = pd.to_datetime(spy.index).tz_localize(None).normalize()
    try:
        r = requests.get("https://data.alpaca.markets/v2/stocks/SPY/trades/latest", params={"feed": "iex"},
                         headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}, timeout=30)
        if r.ok:
            spy.loc[pd.Timestamp(hoy)] = float(r.json()["trade"]["p"])
            spy = spy[~spy.index.duplicated(keep="last")].sort_index()
    except Exception:  # noqa: BLE001
        pass
    historia, spy_eq, aportes, ant = [], None, None, None
    for d in sorted(serie):
        px = float(spy.asof(pd.Timestamp(d)))
        if spy_eq is None:
            spy_eq, aportes = serie[d], serie[d]
        else:
            fl = flujos.get(d, 0.0)
            spy_eq = spy_eq * px / ant + fl
            aportes += fl
        ant = px
        historia.append({"f": d, "cuenta": round(serie[d], 2), "spy": round(spy_eq, 2),
                         "aportes": round(aportes, 2), "spy_px": round(px, 2)})

    # --- posiciones de hoy ---
    en_cartera = {}
    for c in bit["carteras"]:
        for a in c["acciones"]:
            en_cartera.setdefault(a, []).append(c["n"])
    posiciones = [{"accion": p.symbol, "cant": _num(p.qty), "compra": _num(p.avg_entry_price),
                   "actual": _num(p.current_price), "valor": _num(p.market_value), "costo": _num(p.cost_basis),
                   "ganancia": _num(p.unrealized_pl), "pct": round(float(p.unrealized_plpc) * 100, 2),
                   "hoy_pct": round(float(p.change_today or 0) * 100, 2),
                   "desde": abiertas.get(p.symbol, {}).get("desde"), "carteras": en_cartera.get(p.symbol, [])}
                  for p in cli.get_all_positions()]
    posiciones.sort(key=lambda x: -(x["valor"] or 0))

    hab = pd.bdate_range(pd.Timestamp(hoy) + pd.Timedelta(days=1), periods=CADA + 2)
    proxima = {str(j): {"dias": n, "fecha": str(hab[n - 1].date())} for j, n in REG.get("proxima", {}).items()}
    datos = {"actualizado": str(pd.Timestamp(datetime.now(vr.timezone.utc)).tz_convert("America/Santiago")
                                .strftime("%Y-%m-%d %H:%M")) + " (hora Chile)",
             "inicio": ANCLA, "dia": REG.get("dia"), "expo": REG.get("expo"), "modelo": bit.get("modelo"),
             "efectivo": round(float(cuenta.cash), 2), "realizada": round(realizada, 2),
             "carteras": bit["carteras"], "carteras_desde": bit.get("carteras_desde"), "proxima": proxima,
             "rebotes": bit.get("rebotes", []), "uso_efectivo": USO_EFECTIVO,
             "red_viva_desde": bit.get("red_viva_desde"),
             "historia": historia, "posiciones": posiciones, "cerradas": cerradas[::-1],
             "bitacora": [dict(f=d, **v) for d, v in sorted(bit["dias"].items(), reverse=True)]}
    with open(os.path.join(CARPETA, "datos.json"), "w") as f:
        json.dump(datos, f, ensure_ascii=False)
    print(f"\nPágina de seguimiento actualizada ({len(historia)} días, {len(posiciones)} posiciones, "
          f"{len(cerradas)} vendidas).")


if __name__ == "__main__":
    main()
