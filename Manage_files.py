import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy import constants as const

T_laser = 25 # temperature of laser
c = const.c # velocità della luce
h = const.h # costante di plank
e = const.e # carica dell'elettrone

def read_c_v_p(path):
    df = pd.read_csv(
        path,
        comment="#",
        sep=r"\s+",
        header=None,
        skipinitialspace=True,
    )

    def to_float_col(col):
        if col.dtype == object:
            col = col.astype(str).str.replace(",", ".", regex=False)
        return pd.to_numeric(col, errors="coerce")

    Current = to_float_col(df[0]).to_numpy(dtype=float)
    Voltage = to_float_col(df[1]).to_numpy(dtype=float)
    Power = to_float_col(df[2]).to_numpy(dtype=float)

    valid = np.isfinite(Current) & np.isfinite(Voltage) & np.isfinite(Power)
    return Current[valid], Power[valid], Voltage[valid]


def read_wad(path):
    match = re.search(r"(\d+)\s*C", os.path.basename(path))
    temp_C = int(match.group(1)) if match else None

    header_row = None
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for idx, line in enumerate(f):
            if line.strip().startswith("Frequency"):
                header_row = idx
                break

    if header_row is None:
        raise ValueError(f"Intestazione 'Frequency...' non trovata in {path}")

    df = pd.read_csv(path, sep="\t", skiprows=header_row)

    freq_THz = df.iloc[:, 0].to_numpy(dtype=float)
    wl_nm = df.iloc[:, 1].to_numpy(dtype=float)
    power_mW = df.iloc[:, 2].to_numpy(dtype=float)

    return temp_C, freq_THz, wl_nm, power_mW


#punto 1
def extract_theshold_paramiters(P,I,I_min,I_max):
    P = np.asarray(P)
    I = np.asarray(I)
    mask = (I >= I_min) & (I<=I_max)
    I_fit = I[mask]
    P_fit = P[mask]
    m, q = np.polyfit(I_fit, P_fit, 1)

    eta_s = m
    I_th = -q / m

    return I_th, eta_s, m, q



#punto 2
def Wall_Plug_Efficiency(I, P, V):
    P = np.asarray(P)
    I = np.asarray(I)
    V = np.asarray(V)

    eta_wp = (P * 1e-6) / ((I * 1e-3) * V)

    return eta_wp


def Differential_Quantum_Efficiency(eta_s, wavelength_nm):
    """
    Calcola la Differential Quantum Efficiency (eta_d).

    Parametri:
    - eta_s: slope efficiency estratta dal fit (in uW/mA)
    - wavelength_nm: lunghezza d'onda del laser (in nanometri, es. 850 o 1550)
    """

    # Conversioni unità di misura
    # 1 uW / 1 mA = (1e-6 W) / (1e-3 A) = 1e-3 W/A
    eta_s_WA = eta_s * 1e-3
    wavelength_m = wavelength_nm * 1e-9

    # Energia del fotone: E_ph = h * nu = (h * c) / lambda
    E_photon = (h * c) / wavelength_m

    # Calcolo di eta_d
    eta_d = eta_s_WA * (e / E_photon)

    print(f"Differential Quantum Efficiency (eta_d): {eta_d:.4f} ({eta_d * 100:.2f}%)")
    return eta_d


def estrai_resistenza_serie(V, I_mA, I_min, I_max):
    V = np.asarray(V)
    I_A = np.asarray(I_mA) * 1e-3  # Converte mA in Ampere

    # Seleziona solo i punti sopra soglia
    mask = (I_mA >= I_min) & (I_mA <= I_max)

    # Fit lineare V = R_s * I + V_0
    R_s, V_0 = np.polyfit(I_A[mask], V[mask], 1)

    print(f"Resistenza serie (R_s): {R_s:.2f} Ohm")
    return R_s, V_0

def analizza_spettro(freq_or_wl, power, in_db=False, window_pts=5, guard_width=0.03):
    """
    Estrae frequenza (o lunghezza d'onda) centrale e SMSR da una traccia spettrale.

    Parametri:
    - freq_or_wl: array 1D delle frequenze (es. Hz o THz) o lunghezze d'onda (es. nm)
    - power: array 1D della potenza ottica (in dBm/dB se in_db=True, altrimenti lineare)
    - in_db: True se power è in dBm/dB, False se power è lineare (es. mW o uW)
    - window_pts: quanti punti a sinistra e a destra del massimo usare per il fit parabolico
    - guard_width: larghezza (sullo stesso asse di freq_or_wl) da escludere attorno al picco
                  principale quando si cerca il modo laterale. Se None, usa il 2% dell'asse.
    """
    x = np.asarray(freq_or_wl, dtype=float)
    y = np.asarray(power, dtype=float)

    # Ordina per x crescente (utile se l'asse è in lunghezza d'onda o frequenza decrescente)
    order = np.argsort(x)
    x = x[order]
    y = y[order]

    # 1. Trova il massimo grezzo e ritaglia la finestra attorno al picco
    idx_max = int(np.argmax(y))
    i_start = max(0, idx_max - window_pts)
    i_end = min(len(x), idx_max + window_pts + 1)

    x_win = x[i_start:i_end]
    y_win = y[i_start:i_end]

    # Se power è lineare, il fit parabolico funziona bene sul logaritmo per picchi stretti,
    # oppure direttamente su y_win se i punti sono molto vicini al vertice.
    y_fit_target = y_win if in_db else np.log10(np.maximum(y_win, 1e-30))

    # Fit parabolico: y = a * x^2 + b * x + c
    if len(x_win) >= 3:
        a, b, c_coef = np.polyfit(x_win, y_fit_target, 2)
        if a < 0:
            x_center = -b / (2.0 * a)
            # Limita il vertice all'interno della finestra per evitare estrapolazioni strane
            if not (x_win[0] <= x_center <= x_win[-1]):
                x_center = x[idx_max]
            peak_val_fit = a * (x_center ** 2) + b * x_center + c_coef
            p_main = peak_val_fit if in_db else (10.0 ** peak_val_fit)
        else:
            x_center = x[idx_max]
            p_main = y[idx_max]
    else:
        x_center = x[idx_max]
        p_main = y[idx_max]

    # 2. Escludi la zona del picco principale per trovare il modo laterale più alto
    if guard_width is None:
        guard_width = 0.02 * (x[-1] - x[0])

    side_mask = np.abs(x - x_center) > guard_width

    if np.any(side_mask):
        p_side = float(np.max(y[side_mask]))
        if in_db:
            smsr_db = float(p_main - p_side)
        else:
            smsr_db = float(10.0 * np.log10(max(p_main, 1e-30) / max(p_side, 1e-30)))
    else:
        p_side = np.nan
        smsr_db = np.nan

    return {
        "center": float(x_center),
        "p_main": float(p_main),
        "p_side": p_side,
        "smsr_db": smsr_db,
    }



def analizza_freq_vs_T(T, nu_center_Hz):
    """
    Plotta la frequenza centrale vs temperatura, esegue il fit lineare per estrarre dnu/dT
    e lo converte in dlambda/dT.

    Parametri:
    - T: array delle temperature (in °C o K)
    - nu_center_Hz: array delle frequenze centrali estratte al punto 4 (in Hz)
    """
    T = np.asarray(T, dtype=float)
    nu = np.asarray(nu_center_Hz, dtype=float)



    # 1. Fit lineare: nu(T) = dnu_dT * T + nu_0
    dnu_dT, intercetta = np.polyfit(T, nu, 1)  # in Hz/K

    # Valore medio della frequenza centrale (e lunghezza d'onda corrispondente) per la conversione
    nu_media = np.mean(nu)
    lambda_media_m = c / nu_media

    # 2. Conversione da dnu/dT [Hz/K] a dlambda/dT [m/K] -> poi in [nm/K]
    dlambda_dT_m = -(c / (nu_media ** 2)) * dnu_dT
    dlambda_dT_nm = dlambda_dT_m * 1e9  # 1 m = 1e9 nm

    # Stampa risultati
    print(f"dnu/dT     = {dnu_dT / 1e9:.3f} GHz/K  ({dnu_dT:.3e} Hz/K)")
    print(f"dlambda/dT = {dlambda_dT_nm:.4f} nm/K  ({dlambda_dT_nm * 1e3:.2f} pm/K)")

    # 3. Plot di verifica della linearità
    T_fit = np.linspace(np.min(T), np.max(T), 100)
    nu_fit = dnu_dT * T_fit + intercetta

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(T, nu / 1e12, "o", markersize=6, label="Dati sperimentali")
    ax.plot(
        T_fit,
        nu_fit / 1e12,
        "--",
        linewidth=2,
        label=f"Fit: d$\\nu$/dT = {dnu_dT / 1e9:.2f} GHz/K\n(d$\\lambda$/dT = {dlambda_dT_nm:.3f} nm/K)",
    )

    ax.set_xlabel("Temperatura T [°C o K]")
    ax.set_ylabel("Frequenza centrale $\\nu$ [THz]")
    ax.set_title("Dipendenza della frequenza centrale dalla temperatura")
    ax.legend()
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("frequenza_vs_Temperatura.png")
    plt.show()

    return dnu_dT, dlambda_dT_nm




def confronta_datasheet(misure, datasheet):
    print("\n=== PUNTO 6: CONFRONTO CON DATASHEET (AA1406-194200-100) ===")
    for nome, val_mis, val_ds, unita in misure:
        if val_ds is None:
            print(f"{nome:18s}: Misurato = {val_mis:.4f} {unita} | Datasheet = N/D")
            continue
        diff = val_mis - val_ds
        rel = (diff / abs(val_ds)) * 100.0 if val_ds != 0 else np.nan
        print(
            f"{nome:18s}: Mis = {val_mis:10.4f} {unita:8s} | "
            f"DS = {val_ds:10.4f} {unita:8s} | "
            f"Diff = {diff:+10.4f} {unita:8s} ({rel:+6.2f}%)"
        )