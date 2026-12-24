"""Red de causas de caída (lógica inversa): en vez de buscar qué hace subir, aprende QUÉ INICIÓ cada caída
del mercado y, con esa huella, cuánto va a durar y cuánto va a bajar.

- Usa todo el historial de SPY desde 1993 (Yahoo), todas las caídas, de cualquier tamaño.
- Una caída empieza el día después del último máximo (de 3 meses). Su huella se toma ese día:
  cuánto cayó SPY, el volumen, el miedo (VIX), el crédito (HYG vs LQD), tasas (TLT), dólar (UUP),
  qué sector partió y cuántos sectores cayeron, de dónde venía (subida previa, distancia a la media de 200)
  y el calendario (mes del trimestre, día del mes, día de la semana).
- Cada día de la caída la red ve la huella del inicio + cómo va (días desde el máximo, cuánto lleva) y
  predice: días que faltan para el fondo (próximos 21 días) y cuánto falta por bajar.
- Sin mirar adelante: se entrena solo con días cuyo futuro ya pasó y se reentrena cada año.

Solo:  python causas_caida.py --semillas 3 --base 0
"""
import argparse
import time

import numpy as np
import pandas as pd

SECTORES = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB"]
OTROS = ["SPY", "^VIX", "HYG", "LQD", "TLT", "UUP"]
HORIZONTE = 21


def bajar(desde="1993-01-01"):
    import yfinance as yf
    for intento in range(4):
        try:
            d = yf.download(OTROS + SECTORES, start=desde, auto_adjust=True, progress=False, threads=False)
            if d is not None and len(d) > 1000:
                return d["Close"], d["Volume"]["SPY"]
        except Exception as e:
            print("  Yahoo falló:", e)
        time.sleep(10 * (intento + 1))
    raise RuntimeError("no pude bajar el historial de Yahoo")


def huellas(cierre, vol):
    c = cierre["SPY"].ffill()
    fechas = c.index
    T = len(c)
    ret = cierre.pct_change(fill_method=None)
    r = ret.fillna(0.0)
    cv = c.values
    alto = c.rolling(63, min_periods=1).max().values
    pico = np.array([max(0, t - 62) + int(np.argmax(cv[max(0, t - 62):t + 1])) for t in range(T)])
    dd = cv / alto - 1
    vol_rel = (vol / vol.rolling(20, min_periods=5).mean()).fillna(1.0).values
    vix = cierre["^VIX"].ffill()
    vix_d = vix.pct_change(fill_method=None).fillna(0.0).values
    vix_n = (vix / vix.rolling(63, min_periods=10).mean()).fillna(1.0).values
    credito = (r["HYG"] - r["LQD"]).values
    m200 = (c / c.rolling(200, min_periods=50).mean() - 1).fillna(0.0).values
    sube63 = (c / c.shift(63) - 1).fillna(0.0).values
    rs = r[SECTORES].values
    hay_sec = ~ret[SECTORES].isna().values
    # huella de inicio: el día siguiente al máximo
    def huella(i):
        lider = np.zeros(len(SECTORES))
        if hay_sec[i].any():
            lider[int(np.argmin(np.where(hay_sec[i], rs[i], 9)))] = 1
        caidos = (rs[i][hay_sec[i]] < 0).mean() if hay_sec[i].any() else 0.5
        f = fechas[i]
        return np.r_[r["SPY"].values[i] * 50, np.log(vol_rel[i]), vix_d[i] * 5, vix_n[i] - 1, credito[i] * 100,
                     r["TLT"].values[i] * 50, r["UUP"].values[i] * 100, caidos, lider,
                     sube63[max(0, i - 1)] * 5, m200[max(0, i - 1)] * 5,
                     (f.month - 1) % 3 / 2, f.day / 31, f.weekday() / 4]
    nh = len(huella(min(T - 1, 300)))
    H = np.zeros((T, nh))
    estado = np.zeros((T, 6))
    for t in range(T):
        en_caida = dd[t] < 0
        if en_caida:
            i = min(pico[t] + 1, t)
            H[t] = huella(i)
        estado[t] = [en_caida, (t - pico[t]) / 21, dd[t] * 10, vix_n[t] - 1, credito[t] * 100, r["SPY"].values[t] * 50]
    X = np.nan_to_num(np.column_stack([H, estado]))
    dias = np.full(T, np.nan)
    falta = np.full(T, np.nan)
    for t in range(T - HORIZONTE):
        ven = cv[t:t + HORIZONTE + 1]
        dias[t] = int(np.argmin(ven))
        falta[t] = ven.min() / cv[t] - 1
    return fechas, X, dias, falta, dd


def red(fechas, X, dias, falta, dd, semillas=3, base=0, cada=252, inicio=1260):
    import torch
    import torch.nn as nn
    T = len(X)
    pd_dias = np.full(T, np.nan)
    pd_falta = np.full(T, np.nan)
    for t0 in range(inicio, T, cada):
        idx = np.arange(0, t0 - HORIZONTE)
        idx = idx[dd[idx] < 0]                     # aprende de todos los días de caída, de cualquier tamaño
        mu, sd = X[idx].mean(0), X[idx].std(0) + 1e-9
        xb = torch.tensor((X[idx] - mu) / sd, dtype=torch.float32)
        yb = torch.tensor(np.column_stack([dias[idx] / HORIZONTE, falta[idx] * 10]), dtype=torch.float32)
        xv = torch.tensor((X[t0:t0 + cada] - mu) / sd, dtype=torch.float32)
        a1, a2 = 0.0, 0.0
        for s_ in range(semillas):
            torch.manual_seed(base * 100 + s_ * 7 + t0)
            net = nn.Sequential(nn.Linear(X.shape[1], 32), nn.Tanh(), nn.Dropout(0.1), nn.Linear(32, 16), nn.Tanh(),
                                nn.Linear(16, 2))
            opt = torch.optim.Adam(net.parameters(), lr=0.005, weight_decay=1e-3)
            for _ in range(400):
                net.train()
                o = net(xb)
                loss = nn.functional.mse_loss(torch.sigmoid(o[:, 0]), yb[:, 0]) + nn.functional.mse_loss(o[:, 1], yb[:, 1])
                opt.zero_grad(); loss.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                o = net(xv)
                a1 = a1 + torch.sigmoid(o[:, 0]).numpy() * HORIZONTE
                a2 = a2 + o[:, 1].numpy() / 10
        pd_dias[t0:t0 + cada] = a1 / semillas
        pd_falta[t0:t0 + cada] = a2 / semillas
    return pd_dias, pd_falta


def informe(fechas, dias, falta, dd, pd_dias, pd_falta, desde=None):
    ok = (dd < 0) & ~np.isnan(pd_dias) & ~np.isnan(dias)
    if desde is not None:
        ok &= np.asarray(fechas >= pd.Timestamp(desde))
    n = int(ok.sum())
    if n < 50:
        print("  muy pocos días para medir"); return
    e = np.abs(pd_dias[ok] - dias[ok]).mean()
    e0 = np.abs(np.median(dias[ok]) - dias[ok]).mean()
    cd = np.corrcoef(pd_dias[ok], dias[ok])[0, 1]
    f = np.abs(pd_falta[ok] - falta[ok]).mean()
    f0 = np.abs(np.median(falta[ok]) - falta[ok]).mean()
    cf = np.corrcoef(pd_falta[ok], falta[ok])[0, 1]
    # ¿sirve para separar? caídas que predice profundas vs suaves
    q = np.quantile(pd_falta[ok], [0.2, 0.8])
    hondo = falta[ok][pd_falta[ok] <= q[0]].mean()
    suave = falta[ok][pd_falta[ok] >= q[1]].mean()
    cerca = dias[ok][pd_dias[ok] <= np.quantile(pd_dias[ok], 0.2)].mean()
    lejos = dias[ok][pd_dias[ok] >= np.quantile(pd_dias[ok], 0.8)].mean()
    print(f"  {n} días en caída · {'desde ' + desde if desde else 'todo el historial probado'}")
    print(f"  días que faltan al fondo: error {e:.1f} (adivinar la mediana: {e0:.1f}) · correlación {cd:.2f}")
    print(f"     cuando dice 'fondo cerca' faltaban en promedio {cerca:.1f} días; cuando dice 'lejos', {lejos:.1f}")
    print(f"  cuánto falta por bajar: error {f:.2%} (adivinar la mediana: {f0:.2%}) · correlación {cf:.2f}")
    print(f"     cuando dice 'va a bajar mucho' bajó {hondo:.2%} más; cuando dice 'poco', {suave:.2%}")


def predicciones(semillas=3, base=0):
    """Para validar_red: predicción por fecha (días al fondo y cuánto falta por bajar)."""
    cierre, vol = bajar()
    fechas, X, dias, falta, dd = huellas(cierre, vol)
    pdias, pfalta = red(fechas, X, dias, falta, dd, semillas, base)
    print("\nRED DE CAUSAS DE CAÍDA (lógica inversa: qué inició la caída → cuánto dura y cuánto baja)")
    informe(fechas, dias, falta, dd, pdias, pfalta)
    informe(fechas, dias, falta, dd, pdias, pfalta, desde="2016-01-01")
    return pd.DataFrame({"dias": pdias, "falta": pfalta, "dd": dd}, index=fechas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, default=3)
    ap.add_argument("--base", type=int, default=0)
    a = ap.parse_args()
    predicciones(a.semillas, a.base)
