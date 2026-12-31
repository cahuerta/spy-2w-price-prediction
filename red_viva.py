"""Red viva: la red continua conectada a una cuenta de práctica PROPIA (su 50% del capital).

- Nace una sola vez (--nacer): aprende con toda la historia y vive día a día por ella hasta hoy.
- Después, cada día: aprende de lo que ya pasó (aciertos, errores y caídas), duerme y repasa su memoria,
  crece y poda, y decide la cuenta de hoy.
- Guarda su estado (red, neuronas vivas, memoria y lo que tiene) en red_viva.pt para seguir mañana.
- Escribe red_viva.json para la página (áreas, neuronas, crecimientos, podas y su resultado).
- Solo manda órdenes con --operar y si existen las llaves de su propia cuenta (ALPACA2_API_KEY y
  ALPACA2_SECRET_KEY). Sin eso, solo aprende y muestra lo que haría.
"""
import argparse
import json
import os
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import validar_red as vr

ESTADO = "red_viva.pt"
PAGINA = "red_viva.json"
OPCIONES = ["--sin-noticias", "--feed", "sip", "--alertas", "--sobre-spy", "--macro", "todo", "--historico",
            "--continua", "--objetivo-continua", "rico", "--neuronas", "64"]


def preparar(years):
    a = vr.crear_parser().parse_args(["--years", str(years), "--refresh"] + OPCIONES)
    p, tk, F, Y, R, spyR, fechas = vr.preparar(a)
    return tk, F, Y, R, spyR, fechas


def operar(w_hoy, tk, umbral=0.005):
    """Lleva la cuenta propia de la red a los pesos de hoy (solo con --operar y llaves propias)."""
    key, secret = os.getenv("ALPACA2_API_KEY"), os.getenv("ALPACA2_SECRET_KEY")
    if not key or not secret:
        print("Sin llaves de la cuenta propia de la red (ALPACA2_*): no se mandan órdenes.")
        return
    from alpaca.trading.client import TradingClient
    from alpaca.trading.enums import OrderSide, TimeInForce
    from alpaca.trading.requests import MarketOrderRequest
    cli = TradingClient(key, secret, paper=True)          # siempre cuenta de práctica
    if not cli.get_clock().is_open:
        print("Mercado cerrado: no se opera.")
        return
    cuenta = cli.get_account()
    equity = float(cuenta.equity)
    tiene = {p.symbol: float(p.market_value) for p in cli.get_all_positions()}
    objetivo = {s: float(w) for s, w in zip(list(tk) + [vr.BENCH], w_hoy) if w > 0.002}
    ordenes = [(s, -v) for s, v in tiene.items() if s not in objetivo]
    ordenes += [(s, equity * 0.99 * w - tiene.get(s, 0.0)) for s, w in objetivo.items()]
    ordenes = [(s, d) for s, d in ordenes if abs(d) >= max(25.0, umbral * equity)]
    for s, d in sorted(ordenes, key=lambda o: o[1]):     # primero ventas, después compras
        try:
            if d < 0 and s in tiene and abs(d) >= tiene[s] * 0.98:
                cli.close_position(s)
            else:
                cli.submit_order(MarketOrderRequest(symbol=s, notional=round(abs(d), 2),
                                                    side=OrderSide.BUY if d > 0 else OrderSide.SELL,
                                                    time_in_force=TimeInForce.DAY))
            print(f"  {'compra' if d > 0 else 'venta'} {s}: ${abs(d):,.0f}")
        except Exception as e:  # noqa: BLE001
            print(f"  {s}: no se pudo ({e})")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nacer", action="store_true", help="nace: aprende con toda la historia (10 años)")
    ap.add_argument("--operar", action="store_true", help="mandar órdenes a su cuenta propia")
    a = ap.parse_args()
    import torch
    estado = None
    if not a.nacer:
        if not os.path.exists(ESTADO):
            sys.exit("La red todavía no nace (falta red_viva.pt). Corre primero con --nacer.")
        estado = torch.load(ESTADO, weights_only=False)
    tk, F, Y, R, spyR, fechas = preparar(10 if a.nacer else 3)
    T = len(fechas)
    if estado is None:
        p0 = max(vr.LOOKBACK + 300, T // 3)             # infancia con el primer tercio; después vive día a día
    else:
        p0 = int(np.searchsorted(pd.DatetimeIndex(fechas), pd.Timestamp(estado["ultimo"]), side="right"))
        if p0 >= T:
            print("No hay días nuevos: nada que aprender hoy.")
            return
    W = vr.aprender_continuo(F, Y, R, spyR, [(p0, T - 1)], seed=vr.SEMILLA0, objetivo="rico",
                             fechas=fechas, estado=estado, tickers=tk, archivo=PAGINA)
    torch.save(vr.ESTADO_RED, ESTADO)
    w_hoy = W[T - 1]
    orden = np.argsort(-w_hoy[:-1])
    print(f"\nRED VIVA — cuenta de hoy ({fechas[-1].date()}): {w_hoy[-1] * 100:.0f}% en SPY")
    for i in orden[:15]:
        if w_hoy[i] < 0.005:
            break
        print(f"  {tk[i]:6} {w_hoy[i] * 100:5.1f}%")
    try:
        d = json.load(open(PAGINA))
    except Exception:  # noqa: BLE001
        d = {}
    d["hoy"] = {"fecha": str(fechas[-1].date()), "spy": round(float(w_hoy[-1]), 4),
                "acciones": {tk[i]: round(float(w_hoy[i]), 4) for i in orden[:30] if w_hoy[i] >= 0.005}}
    d["actualizado"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    json.dump(d, open(PAGINA, "w"), ensure_ascii=False)
    if a.operar:
        operar(w_hoy, tk)


if __name__ == "__main__":
    main()
