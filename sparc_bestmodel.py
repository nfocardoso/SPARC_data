"""
EMSTI BEST MODEL – BLOCO 3
Lei final (aditiva) + comparação inequívoca com Newton

Requisitos:
    - mass_df: tabela SPARC mass-model (colunas: ID, R_kpc, Vobs, e_Vobs, Vgas, Vdisk, Vbul)
    - sparc_df: tabela global SPARC (não é essencial aqui, mas mantemos por consistência)

Resultado:
    - impressão das estatísticas globais e por galáxia
    - gráfico da forma média do 'missing mass' em V^2(r)
    - gráfico RAR definitivo com a lei EMSTI aditiva
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.size": 12,
    "figure.figsize": (9, 7),
    "axes.grid": True
})

# -------------------------------------------------------------
# 1. PARÂMETROS DO MODELO FINAL
#    (fixados pela tua exploração anterior)
# -------------------------------------------------------------

GAMMA_EMSTI = 600.0   # [km^2 s^-2 kpc^-1]
L_EMSTI     = 3.5     # [kpc]
SIGMA_SYS   = 9.0     # [km/s] erro sistemático partilhado

# -------------------------------------------------------------
# 2. FUNÇÕES BÁSICAS
# -------------------------------------------------------------

def emsti_velocity_additive(Vbar, r, Gamma=GAMMA_EMSTI, L=L_EMSTI):
    """
    Lei EMSTI aditiva final:

        V_EMSTI^2 = Vbar^2 + Gamma * r * (1 - exp(-r / L))

    onde:
        Vbar  — velocidade bariônica (gas+disco+bojo) [km/s]
        r     — raio [kpc]
        Gamma — parâmetro de força entrópica [km^2 s^-2 kpc^-1]
        L     — escala de transição [kpc]
    """
    r = np.asarray(r, dtype=float)
    Vbar = np.asarray(Vbar, dtype=float)

    term = Gamma * r * (1.0 - np.exp(-r / L))
    Vsq  = np.maximum(Vbar**2 + term, 0.0)
    return np.sqrt(Vsq)


def compute_chi2(Vobs, Verr, Vmodel, sigma_sys=SIGMA_SYS):
    """
    χ² com erro total:

        σ_tot^2 = e_Vobs^2 + σ_sys^2

    devolve:
        chi2, dof
    """
    Vobs   = np.asarray(Vobs,   dtype=float)
    Verr   = np.asarray(Verr,   dtype=float)
    Vmodel = np.asarray(Vmodel, dtype=float)

    sigma = np.sqrt(Verr**2 + sigma_sys**2)

    mask = np.isfinite(Vobs) & np.isfinite(Vmodel) & np.isfinite(sigma) & (sigma > 0)
    n = mask.sum()
    if n < 3:
        return np.nan, 0

    res  = (Vobs[mask] - Vmodel[mask]) / sigma[mask]
    chi2 = np.sum(res**2)
    dof  = n - 1
    return chi2, dof


def make_vbar(df):
    """Velocidade bariônica (Newton) a partir das colunas do mass_df."""
    Vgas  = df["Vgas"].to_numpy()
    Vdisk = df["Vdisk"].to_numpy()
    Vbul  = df["Vbul"].to_numpy()
    V2    = np.maximum(Vgas**2 + Vdisk**2 + Vbul**2, 0.0)
    return np.sqrt(V2)


# -------------------------------------------------------------
# 3. ANÁLISE GLOBAL: NEWTON vs EMSTI (lei aditiva)
# -------------------------------------------------------------

def run_emsti_bestmodel(mass_df, sparc_df):
    galaxies = sorted(mass_df["ID"].unique())

    total_chi2_newt  = 0.0
    total_chi2_emsti = 0.0
    total_dof        = 0

    per_gal_results = []

    # Para RAR
    rar_gbar  = []
    rar_gobs  = []
    rar_gemst = []

    # Constantes para conversão
    kpc_to_m = 3.085677581e19
    km_to_m  = 1.0e3

    print("📦 A preparar dados para o BEST MODEL...")
    for gal in galaxies:
        df = mass_df[mass_df["ID"] == gal].sort_values("R_kpc")
        if df.empty:
            continue

        r     = df["R_kpc"].to_numpy()
        Vobs  = df["Vobs"].to_numpy()
        Verr  = df["e_Vobs"].to_numpy()
        Vbar  = make_vbar(df)
        Vem   = emsti_velocity_additive(Vbar, r, GAMMA_EMSTI, L_EMSTI)

        # Máscara de pontos válidos
        mask = (r > 0) & np.isfinite(r) & np.isfinite(Vobs) & np.isfinite(Vbar) & np.isfinite(Vem)
        if mask.sum() < 3:
            continue

        r_m     = r[mask] * kpc_to_m
        Vobs_m  = Vobs[mask] * km_to_m
        Vbar_m  = Vbar[mask] * km_to_m
        Vem_m   = Vem[mask]  * km_to_m

        # g(r)
        gbar = Vbar_m**2 / r_m
        gobs = Vobs_m**2 / r_m
        gem  = Vem_m**2   / r_m

        rar_gbar.append(gbar)
        rar_gobs.append(gobs)
        rar_gemst.append(gem)

        # χ² por galáxia
        chi2_N, dof = compute_chi2(Vobs[mask], Verr[mask], Vbar[mask], SIGMA_SYS)
        chi2_E, _   = compute_chi2(Vobs[mask], Verr[mask], Vem[mask],  SIGMA_SYS)

        if dof <= 0:
            continue

        total_chi2_newt  += chi2_N
        total_chi2_emsti += chi2_E
        total_dof        += dof

        per_gal_results.append({
            "Galaxy": gal,
            "chi2r_Newton": chi2_N / dof,
            "chi2r_EMSTI":  chi2_E / dof,
            "EMSTI_better": chi2_E < chi2_N
        })

    # ---- Estatísticas globais ----
    n_data = total_dof + len(galaxies)  # aprox #pontos, não crítico para AIC diff
    k_newt = 1       # parâmetro livre global: σ_sys
    k_emst = 3       # Γ, L, σ_sys

    AIC_newt = total_chi2_newt  + 2 * k_newt
    AIC_emst = total_chi2_emsti + 2 * k_emst

    BIC_newt = total_chi2_newt  + k_newt * np.log(n_data)
    BIC_emst = total_chi2_emsti + k_emst * np.log(n_data)

    chi2r_newt = total_chi2_newt  / total_dof
    chi2r_emst = total_chi2_emsti / total_dof

    df_gal = pd.DataFrame(per_gal_results)

    print("\n==================================================")
    print(" COMPARAÇÃO GLOBAL – BEST MODEL EMSTI (ADITIVO) ")
    print("==================================================")
    print(f"N galáxias              : {len(df_gal)}")
    print(f"σ_sys (partilhado)     : {SIGMA_SYS:.1f} km/s")
    print(f"Parâmetros EMSTI       : Γ={GAMMA_EMSTI:.1f} km²/s²/kpc, L={L_EMSTI:.2f} kpc\n")

    print(f"χ²_total  Newton       : {total_chi2_newt:10.1f}")
    print(f"χ²_total  EMSTI        : {total_chi2_emsti:10.1f}")
    print(f"χ²_red    Newton       : {chi2r_newt:10.2f}")
    print(f"χ²_red    EMSTI        : {chi2r_emst:10.2f}\n")

    print(f"AIC Newton              : {AIC_newt:10.1f}")
    print(f"AIC EMSTI               : {AIC_emst:10.1f}")
    print(f"ΔAIC (EMSTI - Newton)   : {AIC_emst - AIC_newt:10.1f}")

    print(f"BIC Newton              : {BIC_newt:10.1f}")
    print(f"BIC EMSTI               : {BIC_emst:10.1f}")
    print(f"ΔBIC (EMSTI - Newton)   : {BIC_emst - BIC_newt:10.1f}\n")

    frac_win = df_gal["EMSTI_better"].mean()
    print(f"EMSTI melhor em         : {df_gal['EMSTI_better'].sum()} "
          f"({100*frac_win:.1f}%) das galáxias")
    print(f"⟨χ²_red⟩ Newton          : {df_gal['chi2r_Newton'].mean():.2f}")
    print(f"⟨χ²_red⟩ EMSTI           : {df_gal['chi2r_EMSTI'].mean():.2f}")

    # Concat RAR arrays
    rar = {
        "g_bar":  np.concatenate(rar_gbar),
        "g_obs":  np.concatenate(rar_gobs),
        "g_emst": np.concatenate(rar_gemst)
    }

    return df_gal, rar


# -------------------------------------------------------------
# 4. FORMA MÉDIA DO "MISSING MASS" EM V^2(r)
# -------------------------------------------------------------

def plot_missing_mass_shape(mass_df):
    """
    Plota a forma média de:

        ΔV^2(r) = V_obs^2 - V_bar^2

    agregando todas as galáxias, e sobrepõe a lei EMSTI aditiva.
    """
    all_r   = []
    all_dv2 = []

    for gal in sorted(mass_df["ID"].unique()):
        df   = mass_df[mass_df["ID"] == gal].sort_values("R_kpc")
        if df.empty:
            continue

        r    = df["R_kpc"].to_numpy()
        Vobs = df["Vobs"].to_numpy()
        Vbar = make_vbar(df)

        mask = (r > 0) & np.isfinite(r) & np.isfinite(Vobs) & np.isfinite(Vbar)
        if mask.sum() < 3:
            continue

        r    = r[mask]
        dv2  = Vobs[mask]**2 - Vbar[mask]**2

        all_r.append(r)
        all_dv2.append(dv2)

    r_all   = np.concatenate(all_r)
    dv2_all = np.concatenate(all_dv2)

    # ordenar e suavizar (mediana móvel)
    idx      = np.argsort(r_all)
    r_sorted = r_all[idx]
    dv2_sorted = dv2_all[idx]

    window = max(30, len(r_sorted)//100)  # janela adaptativa
    r_smooth   = pd.Series(r_sorted).rolling(window, center=True).median().to_numpy()
    dv2_smooth = pd.Series(dv2_sorted).rolling(window, center=True).median().to_numpy()

    # linha EMSTI teórica para comparação (usar Vbar~0 para ver só o termo extra)
    r_line = np.linspace(0.1, r_sorted.max(), 200)
    dv2_emsti = GAMMA_EMSTI * r_line * (1.0 - np.exp(-r_line / L_EMSTI))

    plt.figure(figsize=(10, 4))
    plt.plot(r_smooth, dv2_smooth, "k-", lw=2.5, label="Missing $V^2$ (dados suavizados)")
    plt.plot(r_line, dv2_emsti, "r--", lw=2.5,
             label=f"EMSTI (Γ={GAMMA_EMSTI:.0f}, L={L_EMSTI:.1f})")

    plt.xlabel("r [kpc]")
    plt.ylabel(r"$V_{\rm obs}^2 - V_{\rm bar}^2\ \,[{\rm km^2\,s^{-2}}]$")
    plt.title("Forma média do 'Missing Mass' em $V^2(r)$")
    plt.legend()
    plt.tight_layout()
    plt.show()


# -------------------------------------------------------------
# 5. RAR DEFINITIVO
# -------------------------------------------------------------

def plot_definitive_rar(rar):
    g_bar  = rar["g_bar"]
    g_obs  = rar["g_obs"]
    g_emst = rar["g_emst"]

    mask = (g_bar > 0) & (g_obs > 0) & (g_emst > 0)
    g_bar, g_obs, g_emst = g_bar[mask], g_obs[mask], g_emst[mask]

    log_gbar = np.log10(g_bar)
    log_gobs = np.log10(g_obs)
    log_gem  = np.log10(g_emst)

    plt.figure(figsize=(7, 7))

    # pontos SPARC
    plt.scatter(log_gbar, log_gobs, s=5, alpha=0.25,
                color="steelblue", label="SPARC")

    # linha Newton 1:1
    x = np.linspace(log_gbar.min()-0.1, log_gbar.max()+0.1, 100)
    plt.plot(x, x, "k--", lw=1.0, label="Newton (sem DM)")

    # linha EMSTI (mediana por bin em g_bar)
    bins = np.linspace(log_gbar.min(), log_gbar.max(), 40)
    centers = 0.5 * (bins[:-1] + bins[1:])
    med = []

    for i in range(len(bins)-1):
        m = (log_gbar >= bins[i]) & (log_gbar < bins[i+1])
        med.append(np.median(log_gem[m]) if m.sum() >= 5 else np.nan)

    med = np.array(med)
    m_valid = np.isfinite(med)
    plt.plot(centers[m_valid], med[m_valid], color="red", lw=3,
             label="EMSTI best (lei aditiva)")

    plt.xlabel(r"$\log g_{\rm bar}\ [{\rm m\,s^{-2}}]$")
    plt.ylabel(r"$\log g_{\rm obs}\ [{\rm m\,s^{-2}}]$")
    plt.title("RAR — EMSTI best model (lei aditiva)")
    plt.xlim(-12.5, -8.0)
    plt.ylim(-12.5, -8.0)
    plt.legend()
    plt.tight_layout()
    plt.show()


# -------------------------------------------------------------
# 6. EXECUÇÃO DO BEST MODEL
# -------------------------------------------------------------

def run_best_model_analysis(mass_df, sparc_df):
    """
    Executa a análise completa do Best Model EMSTI:
    - Calcula estatísticas comparativas Newton vs EMSTI
    - Plota forma do missing mass
    - Plota RAR definitivo
    """
    df_gal_best, rar_best = run_emsti_bestmodel(mass_df, sparc_df)
    plot_missing_mass_shape(mass_df)
    plot_definitive_rar(rar_best)

    print("\n💾 df_gal_best contém os χ²_red por galáxia "
          "e um flag EMSTI_better para análise detalhada.")

    return df_gal_best, rar_best


if __name__ == "__main__":
    print("❌ Carregue primeiro os dados usando sparc_opener.py")
    print("Depois importe este módulo e execute:")
    print("  from sparc_bestmodel import run_best_model_analysis")
    print("  df_gal, rar = run_best_model_analysis(mass_df, sparc_df)")
