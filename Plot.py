import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm


def plot_PI_1d(P, I, I_fit=None, P_fit=None, I_th=None):
    P = np.asarray(P)
    I = np.asarray(I)

    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Scala lineare
    ax_lin.plot(I, P, "o-", markersize=4, label="Dati P(I)")
    if I_fit is not None and P_fit is not None:
        ax_lin.plot(I_fit, P_fit, "--", linewidth=2, label="Fit lineare sopra soglia")
    if I_th is not None:
        ax_lin.axvline(I_th, color="gray", linestyle=":", label=rf"$I_{{th}}$ = {I_th:.2f} mA")
    ax_lin.set_xlabel("Corrente I [mA]")
    ax_lin.set_ylabel(r"Potenza P [$\mu$W]")
    ax_lin.set_title("Curva P-I (scala lineare)")
    ax_lin.legend()
    ax_lin.grid(True, alpha=0.4)

    # Scala semilogaritmica (I lineare, P logaritmica)
    mask_pos = P > 0
    ax_log.semilogy(I[mask_pos], P[mask_pos], "o-", markersize=4, label="Dati P(I)")
    if I_th is not None:
        ax_log.axvline(I_th, color="gray", linestyle=":", label=rf"$I_{{th}}$ = {I_th:.2f} mA")
    ax_log.set_xlabel("Corrente I [mA]")
    ax_log.set_ylabel(r"Potenza P [$\mu$W] (scala log)")
    ax_log.set_title("Curva P-I (scala semilogaritmica)")
    ax_log.legend()
    ax_log.grid(True, which="both", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("plot_PI.png")
    plt.show()
    return ax_lin, ax_log


def plot_wp_I(wp, I):
    wp = np.asarray(wp)
    I = np.asarray(I)

    # 1. Trova il punto massimo e la corrente corrispondente
    idx_max = np.nanargmax(wp)  # Posizione del valore più alto
    wp_max = wp[idx_max]  # Valore massimo di eta_wp
    I_opt = I[idx_max]  # Corrente corrispondente

    print(f"Wall-Plug Efficiency massima: {wp_max:.4f} ({wp_max * 100:.2f}%)")
    print(f"Corrente ottimale (I_opt): {I_opt:.2f} mA")

    # 2. Grafico singolo (scala lineare)
    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(I, wp, "o-", markersize=4, label=r"Dati $\eta_{wp}(I)$")

    # Evidenzia il punto massimo con un pallino rosso
    ax.plot(
        I_opt,
        wp_max,
        "ro",
        markersize=8,
        label=f"Max: {wp_max * 100:.1f}% a {I_opt:.1f} mA",
    )

    ax.set_xlabel("I [mA]")
    ax.set_ylabel(r"Wall-Plug Efficiency $\eta_{wp}$")
    ax.set_title("Wall-Plug Efficiency rispetto a I")
    ax.legend()
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("plot_wp_I.png")
    plt.show()
    return wp_max, I_opt, idx_max

def plot_V_I(V, I, I_fit=None, V_fit=None, R_s=None):
    V = np.asarray(V)
    I = np.asarray(I)

    fig, ax = plt.subplots(figsize=(7, 4.5))

    ax.plot(I, V, "o-", markersize=4, label="Dati V(I)")
    if I_fit is not None and V_fit is not None:
        label_fit = f"Fit sopra soglia ($R_s$ = {R_s:.2f} $\\Omega$)" if R_s is not None else "Fit sopra soglia"
        ax.plot(I_fit, V_fit, "--", linewidth=2, label=label_fit)

    ax.set_xlabel("Corrente I [mA]")
    ax.set_ylabel("Tensione V [V]")
    ax.set_title("Curva I-V")
    ax.legend()
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("plot_V_I.png")
    plt.show()
    return ax


def plot_spettro(x, power_mW, res_spettro, xlabel="Frequenza [THz]", titolo="Spettro ottico"):
    x = np.asarray(x, dtype=float)
    p_dbm = 10.0 * np.log10(np.maximum(np.asarray(power_mW, dtype=float), 1e-30))
    p_main_dbm = 10.0 * np.log10(max(res_spettro["p_main"], 1e-30))
    p_side_dbm = 10.0 * np.log10(max(res_spettro["p_side"], 1e-30))

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(x, p_dbm, linewidth=1.2, label="Spettro")
    ax.plot(res_spettro["center"], p_main_dbm, "ro", markersize=6, label=f"Picco ({res_spettro['center']:.4f})")
    ax.axhline(p_side_dbm, color="orange", linestyle="--", linewidth=1.2,
               label=f"Modo laterale max (SMSR = {res_spettro['smsr_db']:.1f} dB)")

    ax.set_xlabel(xlabel)
    ax.set_ylabel("Potenza [dBm]")
    ax.set_title(titolo)
    ax.legend()
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    plt.savefig("plot_spettro.png")
    plt.show()
    return ax