import glob
import os
import numpy as np

from Manage_files import *
from Plot import *


def trova_cartella_dati():
    candidati = [
        "Data/Data",
        "/Data/Data",
        "/home/francesco/PycharmProjects/Laser characterization/Data/Data",
    ]
    for c in candidati:
        if os.path.isdir(c):
            return c
    raise FileNotFoundError("Cartella dati non trovata. Controlla il percorso.")


def main():
    base_dir = trova_cartella_dati()
    cvp_path = os.path.join(base_dir, "laser current-voltage-power.txt")
    spectra_dir = os.path.join(base_dir, "laser spectra")

    # --- Lettura dati I-V-P a T = 25 °C ---
    I_mA, P_uW, V_V = read_c_v_p(cvp_path)

    # Imposta l'intervallo di corrente sopra soglia per il fit lineare
    # (controlla i valori di I_mA e adatta I_min / I_max se necessario)
    I_min_fit = 50.0
    I_max_fit = np.max(I_mA)

    # --- Punto 1: Curva P-I, soglia I_th e slope efficiency eta_s ---
    I_th, eta_s, m_PI, q_PI = extract_theshold_paramiters(P_uW, I_mA, I_min_fit, I_max_fit)
    print(f"I_th = {I_th:.2f} mA")
    print(f"eta_s = {eta_s:.4f} uW/mA")

    mask_pi = (I_mA >= I_min_fit) & (I_mA <= I_max_fit)
    I_fit_pi = I_mA[mask_pi]
    P_fit_pi = m_PI * I_fit_pi + q_PI
    plot_PI_1d(P_uW, I_mA, I_fit=I_fit_pi, P_fit=P_fit_pi, I_th=I_th)

    # --- Punto 2: Wall-plug efficiency e differential quantum efficiency ---
    eta_wp = Wall_Plug_Efficiency(I_mA, P_uW, V_V)
    plot_wp_I(eta_wp, I_mA)

    # --- Punto 3: Curva I-V e resistenza serie R_s ---
    R_s, V_0 = estrai_resistenza_serie(V_V, I_mA, I_min_fit, I_max_fit)
    mask_iv = (I_mA >= I_min_fit) & (I_mA <= I_max_fit)
    I_fit_iv = I_mA[mask_iv]
    V_fit_iv = R_s * (I_fit_iv * 1e-3) + V_0
    plot_V_I(V_V, I_mA, I_fit=I_fit_iv, V_fit=V_fit_iv, R_s=R_s)

    # --- Punto 4: Analisi degli spettri (.wad) da 24 a 34 °C ---
    wad_files = sorted(glob.glob(os.path.join(spectra_dir, "Trace_*C_*.wad")))
    if not wad_files:
        raise FileNotFoundError(f"Nessun file .wad trovato in {spectra_dir}")

    risultati_spettri = []
    for path in wad_files:
        T_C, freq_THz, wl_nm, power_mW = read_wad(path)
        res = analizza_spettro(freq_THz, power_mW, in_db=False, window_pts=5)
        res["T_C"] = T_C
        res["wl_at_peak_nm"] = float(np.interp(res["center"], np.sort(freq_THz), wl_nm[np.argsort(freq_THz)]))
        res["freq_THz"] = freq_THz
        res["power_mW"] = power_mW
        risultati_spettri.append(res)

    # Ordina per temperatura crescente
    risultati_spettri.sort(key=lambda d: d["T_C"])

    print("\n--- Riepilogo spettri ---")
    for r in risultati_spettri:
        print(
            f"T = {r['T_C']} °C | nu_0 = {r['center']:.6f} THz | "
            f"lambda_0 = {r['wl_at_peak_nm']:.4f} nm | SMSR = {r['smsr_db']:.2f} dB"
        )

    # Plot dello spettro a 25 °C (se presente) e calcolo di eta_d a 25 °C
    res_25C = next((r for r in risultati_spettri if r["T_C"] == 25), risultati_spettri[0])
    plot_spettro(
        res_25C["freq_THz"],
        res_25C["power_mW"],
        res_25C,
        xlabel="Frequenza [THz]",
        titolo=f"Spettro a {res_25C['T_C']} °C",
    )

    eta_d = Differential_Quantum_Efficiency(eta_s, res_25C["wl_at_peak_nm"])

    # --- Punto 5: Frequenza centrale vs Temperatura ---
    T_arr = np.array([r["T_C"] for r in risultati_spettri], dtype=float)
    nu_Hz_arr = np.array([r["center"] for r in risultati_spettri], dtype=float) * 1e12

    dnu_dT, dlambda_dT_nm = analizza_freq_vs_T(T_arr, nu_Hz_arr)

    # --- Punto 6: Valori chiave pronti per il confronto con il datasheet ---
    print("\n--- Valori da confrontare con il datasheet ---")
    print(f"I_th (25 °C): {I_th:.2f} mA")
    print(f"eta_s (25 °C): {eta_s:.4f} uW/mA ({eta_s * 1e-3:.4f} mW/mA)")
    print(f"eta_d (25 °C): {eta_d:.4f}")
    print(f"Frequenza a 25 °C: {res_25C['center']:.6f} THz ({res_25C['wl_at_peak_nm']:.4f} nm)")
    print(f"SMSR a 25 °C: {res_25C['smsr_db']:.2f} dB")
    print(f"dnu/dT: {dnu_dT / 1e9:.3f} GHz/K | dlambda/dT: {dlambda_dT_nm * 1e3:.2f} pm/K")

    confronto_ds = [
        ("I_th", I_th, 50.0, "mA"),
        ("eta_s", eta_s * 1e-3, None, "mW/mA"),  # ~0.25-0.30 mW/mA da grafico Pop vs Ild
        ("dnu/dT", dnu_dT / 1e9, -12.5, "GHz/K"),
        ("dlambda/dT", dlambda_dT_nm * 1e3, 100.0, "pm/K"),
        ("SMSR (25 °C)", res_25C["smsr_db"], 30.0, "dB"),
        ("Frequenza (25 °C)", res_25C["center"], 194.200, "THz"),
        ("Lunghezza d'onda", res_25C["wl_at_peak_nm"], const.c / (194.200e12) * 1e9, "nm"),
    ]
    confronta_datasheet(confronto_ds, None)
if __name__ == "__main__":
    main()