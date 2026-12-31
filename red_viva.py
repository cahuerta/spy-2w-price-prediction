"""Red viva: la red continua que maneja el 50% de la MISMA cuenta (el otro 50% sigue con el sistema actual).

- Nace una sola vez (--nacer): aprende con toda la historia y vive día a día por ella hasta hoy.
- Después, cada día: aprende de lo que ya pasó (aciertos, errores y caídas), duerme y repasa su memoria,
  crece y poda, y decide la cuenta de hoy.
- Guarda su estado (red, neuronas vivas, memoria y lo que tiene) en red_viva.pt para seguir mañana.
- Escribe red_viva.json para la página (áreas, neuronas, crecimientos, podas y su resultado).
- No manda órdenes: deja sus pesos de hoy en red_viva.json y la corrida diaria de la cuenta (operar_paper.py)
  junta las dos mitades en una sola tanda de órdenes (cuando MITAD_RED_VIVA esté activado).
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


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nacer", action="store_true", help="nace: aprende con toda la historia (10 años)")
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
                "acciones": {tk[i]: round(float(w_hoy[i]), 5) for i in orden if w_hoy[i] >= 0.001}}
    d["actualizado"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    # curva de su mitad: lo que habría ganado cada día con sus propias decisiones (con comisiones), contra SPY
    curva = d.get("curva", [])
    ult_c = curva[-1]["fecha"] if curva else str(fechas[p0].date())
    Rn = np.nan_to_num(R)
    giro = np.r_[0.0, np.abs(np.diff(W, axis=0)).sum(1)]
    for t in range(max(p0 - 1, 1), T - 2):
        f_ = str(fechas[t + 2].date())
        if f_ <= ult_c:
            continue
        r_red = float((W[t, :-1] * Rn[t + 2]).sum() + W[t, -1] * spyR[t + 2] - 5e-4 * giro[t])
        curva.append({"fecha": f_, "red": round(r_red, 6), "spy": round(float(spyR[t + 2]), 6)})
    d["curva"] = curva[-1500:]
    if a.nacer or "nacio" not in d:
        d["nacio"] = str(fechas[-1].date())
    json.dump(d, open(PAGINA, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
