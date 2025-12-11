"""
EMSTI vs Newton - TESTER UNIVERSAL

Testa modelos EMSTI contra Newton usando dados SPARC.
Requer: mass_df, sparc_df carregados pelo opener universal.

Funcionalidades:
- Fair test global com σ_sys partilhado
- Testes em sub-amostras (dwarfs/giants, LSB/HSB)
- Jackknife para robustez
- Battle of Ansätze (comparação de diferentes formas funcionais)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import minimize

plt.rcParams.update({
    "font.size": 12,
    "figure.figsize": (10, 6)
})

# =============================================================================
# 1. HELPERS: VETORES GLOBAIS E CLASSIFICAÇÃO
# =============================================================================

def build_subsamples(mass_df, sparc_df):
    """
    Classifica galáxias em:
      - dwarfs: Vmax < 80 km/s
      - giants: Vmax >= 80 km/s
      - low-SB / high-SB: split pela mediana de SBdisk (magnitudes)
    Retorna dict com listas de IDs.
    """
    # Vmax por galáxia
    vmax_dict = (
        mass_df.groupby("ID")["Vobs"]
        .max()
        .to_dict()
    )

    # SBdisk por galáxia (usa SBeff como fallback)
    sb_dict = {}
    for _, row in sparc_df.iterrows():
        gal = row["Galaxy"]
        if np.isfinite(row.get("SBdisk", np.nan)) and row["SBdisk"] > 0:
            sb_dict[gal] = row["SBdisk"]
        elif np.isfinite(row.get("SBeff", np.nan)) and row["SBeff"] > 0:
            sb_dict[gal] = row["SBeff"]

    # Mediana de SB para split LSB/HSB (maior mag => mais LSB)
    all_sb = np.array(list(sb_dict.values()))
    sb_med = np.nanmedian(all_sb)

    dwarfs, giants, low_sb, high_sb = [], [], [], []

    for gal_id in mass_df["ID"].unique():
        vmax = vmax_dict.get(gal_id, np.nan)
        sb = sb_dict.get(gal_id, np.nan)

        if np.isfinite(vmax):
            if vmax < 80:
                dwarfs.append(gal_id)
            else:
                giants.append(gal_id)

        if np.isfinite(sb):
            if sb > sb_med:
                low_sb.append(gal_id)
            else:
                high_sb.append(gal_id)

    subs = {
        "Dwarfs (Vmax<80)": dwarfs,
        "Giants (Vmax≥80)": giants,
        "Low-SB": low_sb,
        "High-SB": high_sb,
    }
    return subs


def get_all_data_vectors(mass_df, sparc_df, ids=None):
    """
    Constrói vetores globais:
      Vobs, Verr, Vbar, r(kpc), Rdisk(kpc)
    Se ids for None -> usa todas as galáxias.
    """
    if ids is None:
        ids = mass_df["ID"].unique()

    all_Vobs, all_Verr, all_Vbar, all_r, all_Rd = [], [], [], [], []

    ids = list(ids)
    print(f"📦 A preparar vetores para {len(ids)} galáxias...")

    for gal in ids:
        df = mass_df[mass_df["ID"] == gal].sort_values("R_kpc")
        if df.empty:
            continue

        row = sparc_df[sparc_df["Galaxy"] == gal]
        if not row.empty and np.isfinite(row.iloc[0]["Rdisk"]) and row.iloc[0]["Rdisk"] > 0:
            Rd = float(row.iloc[0]["Rdisk"])
        else:
            Rd = 1.0

        r = df["R_kpc"].to_numpy()
        Vobs = df["Vobs"].to_numpy()
        Verr = df["e_Vobs"].to_numpy()
        # "Baryonic" com weights (podes ajustar se quiseres)
        Vbar_sq = np.maximum(
            df["Vgas"].to_numpy() ** 2 +
            0.5 * df["Vdisk"].to_numpy() ** 2 +
            0.7 * df["Vbul"].to_numpy() ** 2,
            0.0
        )
        Vbar = np.sqrt(Vbar_sq)

        mask = (r > 0) & (Vobs > 0) & (Vbar > 0) & np.isfinite(Verr)
        if not np.any(mask):
            continue

        all_Vobs.extend(Vobs[mask])
        all_Verr.extend(Verr[mask])
        all_Vbar.extend(Vbar[mask])
        all_r.extend(r[mask])
        all_Rd.extend([Rd] * mask.sum())

    Vobs = np.array(all_Vobs, dtype=float)
    Verr = np.array(all_Verr, dtype=float)
    Vbar = np.array(all_Vbar, dtype=float)
    r = np.array(all_r, dtype=float)
    Rd = np.array(all_Rd, dtype=float)

    print(f"📊 Total de pontos de dados válidos: {len(Vobs)}")
    return Vobs, Verr, Vbar, r, Rd


# =============================================================================
# 2. MODELOS E χ² GLOBAIS
# =============================================================================

def calc_global_chi2_newton(Vobs, Verr, Vbar, sigma_sys):
    sigma_tot = np.sqrt(Verr**2 + sigma_sys**2)
    res = (Vobs - Vbar) / sigma_tot
    chi2 = np.sum(res**2)
    return chi2, len(res)


def emsti_multiplicative(Vbar, r, Rd, eta, beta):
    """
    EMSTI estilo MOND/inércia modificada:
      V^2 = Vbar^2 * [1 + (1/eta -1)(1 - exp(-(r/Rd)^beta))]
    """
    x = (r / Rd) ** beta
    boost = 1.0 + (1.0 / eta - 1.0) * (1.0 - np.exp(-x))
    Vem = Vbar * np.sqrt(np.maximum(boost, 0.0))
    return Vem


def calc_global_chi2_emsti_mult(Vobs, Verr, Vbar, r, Rd, eta, beta, sigma_sys):
    Vem = emsti_multiplicative(Vbar, r, Rd, eta, beta)
    sigma_tot = np.sqrt(Verr**2 + sigma_sys**2)
    res = (Vobs - Vem) / sigma_tot
    chi2 = np.sum(res**2)
    return chi2


def emsti_additive(Vbar, r, Gamma):
    """
    Modelo aditivo simples:
      V^2 = Vbar^2 + Gamma * r
    Gamma em [km^2/s^2 / kpc].
    """
    Vsq = Vbar**2 + Gamma * r
    return np.sqrt(np.maximum(Vsq, 0.0))


def emsti_additive_damped(Vbar, r, Gamma, L):
    """
    Modelo aditivo amortecido:
      V^2 = Vbar^2 + Gamma * r * (1 - exp(-r/L))
    """
    term = Gamma * r * (1.0 - np.exp(-r / L))
    Vsq = Vbar**2 + term
    return np.sqrt(np.maximum(Vsq, 0.0))


# =============================================================================
# 3. FAIR TEST GLOBAL: NEWTON vs EMSTI (σ_sys PARTILHADO)
# =============================================================================

def fair_test_full(mass_df, sparc_df,
                   sigma_grid=np.linspace(0.5, 10.0, 15),
                   eta_grid=np.linspace(0.5, 0.95, 10),
                   beta_grid=np.linspace(0.5, 3.0, 10)):
    """
    Fair test na amostra completa:
      - σ_sys partilhado
      - Newton vs EMSTI multiplicativo
      - devolve DataFrame com ΔAIC(σ_sys)
      - gera gráfico
    """
    Vobs, Verr, Vbar, r, Rd = get_all_data_vectors(mass_df, sparc_df)
    n_data = len(Vobs)

    print("\n⚔️  FAIR TEST GLOBAL – Newton vs EMSTI (σ_sys partilhado)")
    print(f"   Pontos de dados: {n_data}")
    print(f"{'σ_sys':>6} | {'χ²(Newt)':>12} | {'χ²(EMSTI)':>12} | {'ΔAIC':>10} | Vencedor")
    print("-" * 70)

    rows = []

    for sigma in sigma_grid:
        # Newton (sem parâmetros livres extra)
        chi2_newt, _ = calc_global_chi2_newton(Vobs, Verr, Vbar, sigma)
        aic_newt = chi2_newt  # k=0

        # EMSTI: procurar melhor (eta,beta) para este σ_sys
        best_chi2 = np.inf
        best_eta, best_beta = None, None

        for eta in eta_grid:
            for beta in beta_grid:
                chi2_E = calc_global_chi2_emsti_mult(Vobs, Verr, Vbar, r, Rd,
                                                     eta, beta, sigma)
                if chi2_E < best_chi2:
                    best_chi2 = chi2_E
                    best_eta, best_beta = eta, beta

        k_emsti = 2
        aic_emsti = best_chi2 + 2 * k_emsti
        delta_aic = aic_emsti - aic_newt

        if delta_aic < -10:
            winner = "EMSTI"
        elif delta_aic > 10:
            winner = "Newton"
        else:
            winner = "Inconclusivo"

        print(f"{sigma:6.2f} | {chi2_newt:12.1f} | {best_chi2:12.1f} | {delta_aic:10.1f} | {winner}")

        rows.append({
            "sigma_sys": sigma,
            "chi2_newton": chi2_newt,
            "chi2_emsti": best_chi2,
            "eta_best": best_eta,
            "beta_best": best_beta,
            "AIC_newton": aic_newt,
            "AIC_emsti": aic_emsti,
            "delta_AIC": delta_aic,
            "n_data": n_data
        })

    df = pd.DataFrame(rows)

    # Plot ΔAIC vs σ_sys
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhline(0, color="black", linewidth=1)
    ax.fill_between(df["sigma_sys"], -10, 10,
                    color="lightgray", alpha=0.5,
                    label="Zona inconclusiva (|ΔAIC|<10)")
    ax.plot(df["sigma_sys"], df["delta_AIC"],
            "o-", lw=3, color="tab:blue",
            label="ΔAIC = AIC_EMSTI - AIC_Newton")

    ax.set_xlabel(r"$\sigma_{\rm sys}$ assumido [km/s]")
    ax.set_ylabel(r"$\Delta$AIC")
    ax.set_title("EMSTI vs Newton com σ_sys partilhado")
    ax.text(df["sigma_sys"].min(), df["delta_AIC"].min()*1.05,
            "ΔAIC < 0 → EMSTI preferido", color="red", fontsize=11)
    ax.text(df["sigma_sys"].min(), df["delta_AIC"].max()*0.85,
            "ΔAIC > 0 → Newton preferido", color="blue", fontsize=11)
    ax.grid(True, alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.show()

    return df


# =============================================================================
# 4. FAIR TEST EM SUB-AMOSTRAS
# =============================================================================

def fair_test_subset(mass_df, sparc_df, ids, sigma_grid, eta_grid, beta_grid):
    Vobs, Verr, Vbar, r, Rd = get_all_data_vectors(mass_df, sparc_df, ids=ids)

    rows = []
    for sigma in sigma_grid:
        chi2_newt, _ = calc_global_chi2_newton(Vobs, Verr, Vbar, sigma)
        aic_newt = chi2_newt

        best_chi2 = np.inf
        for eta in eta_grid:
            for beta in beta_grid:
                chi2_E = calc_global_chi2_emsti_mult(Vobs, Verr, Vbar, r, Rd,
                                                     eta, beta, sigma)
                if chi2_E < best_chi2:
                    best_chi2 = chi2_E
        aic_emsti = best_chi2 + 4  # 2 params

        rows.append({
            "sigma_sys": sigma,
            "chi2_newton": chi2_newt,
            "chi2_emsti": best_chi2,
            "delta_AIC": aic_emsti - aic_newt
        })
    return pd.DataFrame(rows)


def fair_test_subsamples(mass_df, sparc_df,
                         sigma_grid=np.linspace(0.5, 10.0, 15),
                         eta_grid=np.linspace(0.5, 0.95, 10),
                         beta_grid=np.linspace(0.5, 3.0, 10)):
    subs = build_subsamples(mass_df, sparc_df)

    results = {}
    for name, ids in subs.items():
        print(f"\n====== SUB-AMOSTRA: {name} (N_gal={len(ids)}) ======")
        df_sub = fair_test_subset(mass_df, sparc_df, ids,
                                  sigma_grid, eta_grid, beta_grid)
        results[name] = df_sub

    # Plot conjunto
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhline(0, color="black", linewidth=1)
    ax.fill_between(sigma_grid, -10, 10, color="lightgray", alpha=0.5,
                    label="Zona inconclusiva (|ΔAIC|<10)")

    colors = {
        "Dwarfs (Vmax<80)": "tab:orange",
        "Giants (Vmax≥80)": "tab:blue",
        "Low-SB": "tab:green",
        "High-SB": "tab:red"
    }

    for name, df_sub in results.items():
        ax.plot(df_sub["sigma_sys"], df_sub["delta_AIC"],
                "o-", lw=2, label=name, color=colors.get(name, None))

    ax.set_xlabel(r"$\sigma_{\rm sys}$ assumido [km/s]")
    ax.set_ylabel(r"$\Delta$AIC = AIC_{\rm EMSTI} - AIC_{\rm Newt}$")
    ax.set_title("EMSTI vs Newton com σ_sys partilhado – Sub-amostras")
    ax.grid(True, alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.show()

    return results


# =============================================================================
# 5. JACKKNIFE FAIR TEST
# =============================================================================

def jackknife_fair_test(mass_df, sparc_df,
                        n_remove=20,
                        n_trials=10,
                        sigma_grid=np.linspace(0.5, 10.0, 15),
                        eta_grid=np.linspace(0.5, 0.95, 10),
                        beta_grid=np.linspace(0.5, 3.0, 10),
                        seed=42):
    rng = np.random.default_rng(seed)
    all_ids = mass_df["ID"].unique()
    n_tot = len(all_ids)

    print("\n🧪 JACKKNIFE FAIR TEST")
    print(f"   Galáxias totais: {n_tot}")
    print(f"   Trials: {n_trials}, remover {n_remove} gal/trial")

    delta_matrix = []

    for t in range(n_trials):
        keep_ids = rng.choice(all_ids, size=n_tot - n_remove, replace=False)
        print(f"\nTrial {t+1}/{n_trials}: a usar {len(keep_ids)} galáxias...")
        Vobs, Verr, Vbar, r, Rd = get_all_data_vectors(mass_df, sparc_df,
                                                       ids=keep_ids)

        deltas = []
        for sigma in sigma_grid:
            chi2_newt, _ = calc_global_chi2_newton(Vobs, Verr, Vbar, sigma)
            aic_newt = chi2_newt
            best_chi2 = np.inf
            for eta in eta_grid:
                for beta in beta_grid:
                    chi2_E = calc_global_chi2_emsti_mult(Vobs, Verr, Vbar, r, Rd,
                                                         eta, beta, sigma)
                    if chi2_E < best_chi2:
                        best_chi2 = chi2_E
            aic_emsti = best_chi2 + 4
            deltas.append(aic_emsti - aic_newt)
        delta_matrix.append(deltas)

    delta_matrix = np.array(delta_matrix)  # shape: [trials, len(sigma_grid)]

    # Estatísticas por sigma
    median = np.median(delta_matrix, axis=0)
    p16 = np.percentile(delta_matrix, 16, axis=0)
    p84 = np.percentile(delta_matrix, 84, axis=0)

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axhline(0, color="black", linewidth=1)
    ax.fill_between(sigma_grid, -10, 10, color="lightgray", alpha=0.5,
                    label="Zona inconclusiva (|ΔAIC|<10)")

    ax.fill_between(sigma_grid, p16, p84, color="tab:blue", alpha=0.2,
                    label="68% jackknife envelope")
    ax.plot(sigma_grid, median, "o-", lw=3, color="tab:blue",
            label="Mediana ΔAIC (EMSTI - Newton)")

    ax.set_xlabel(r"$\sigma_{\rm sys}$ assumido [km/s]")
    ax.set_ylabel(r"$\Delta$AIC")
    ax.set_title("Jackknife da decisão EMSTI vs Newton")
    ax.grid(True, alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.show()

    return sigma_grid, median, p16, p84


# =============================================================================
# 6. BATTLE OF ANSÄTZE (FORMA DO TERMO EM V^2)
# =============================================================================

def fit_model_generic(model_func, Vobs, Verr, Vbar, r,
                      sigma_sys, x0, bounds=None):
    sigma_tot = np.sqrt(Verr**2 + sigma_sys**2)

    def loss(p):
        if bounds is not None:
            for val, (lo, hi) in zip(p, bounds):
                if (lo is not None and val < lo) or (hi is not None and val > hi):
                    return np.inf
        Vpred = model_func(Vbar, r, *p)
        res = (Vobs - Vpred) / sigma_tot
        return np.sum(res**2)

    res = minimize(loss, x0, method="Nelder-Mead", tol=1e-4)
    return res.fun, res.x


def run_battle_of_ansatze(mass_df, sparc_df, sigma_sys=5.0):
    Vobs, Verr, Vbar, r, Rd = get_all_data_vectors(mass_df, sparc_df)
    n_data = len(Vobs)

    print(f"\n🥊 BATALHA DE ANSÄTZE (σ_sys = {sigma_sys:.1f} km/s)")
    print(f"   Pontos de dados: {n_data}")
    print(f"{'Modelo':<24} | {'Parâmetros':<30} | {'χ²':>10} | {'AIC':>10} | {'ΔAIC vs Mult':>13}")
    print("-" * 90)

    # 1) Multiplicativo
    def mult_wrap(Vbar, r, eta, beta):
        return emsti_multiplicative(Vbar, r, Rd, eta, beta)

    chi2_mult, p_mult = fit_model_generic(
        mult_wrap, Vobs, Verr, Vbar, r,
        sigma_sys, x0=[0.8, 2.0],
        bounds=[(0.1, 1.0), (0.1, 50.0)]
    )
    aic_mult = chi2_mult + 2 * 2
    print(f"{'Multiplicativo':<24} | η={p_mult[0]:.3f}, β={p_mult[1]:.2f}{'':<16} | "
          f"{chi2_mult:10.1f} | {aic_mult:10.1f} | {'(ref)':>13}")

    # 2) Aditivo simples
    chi2_add, p_add = fit_model_generic(
        lambda Vbar, r, Gamma: emsti_additive(Vbar, r, Gamma),
        Vobs, Verr, Vbar, r,
        sigma_sys, x0=[500.0],
        bounds=[(0.0, None)]
    )
    aic_add = chi2_add + 2 * 1
    delta_add = aic_add - aic_mult
    print(f"{'Aditivo linear':<24} | Γ={p_add[0]:.1f}{'':<24} | "
          f"{chi2_add:10.1f} | {aic_add:10.1f} | {delta_add:13.1f}")

    # 3) Aditivo amortecido
    chi2_damp, p_damp = fit_model_generic(
        lambda Vbar, r, Gamma, L: emsti_additive_damped(Vbar, r, Gamma, L),
        Vobs, Verr, Vbar, r,
        sigma_sys, x0=[3000.0, 10.0],
        bounds=[(0.0, None), (0.1, None)]
    )
    aic_damp = chi2_damp + 2 * 2
    delta_damp = aic_damp - aic_mult
    print(f"{'Aditivo amortecido':<24} | Γ={p_damp[0]:.1f}, L={p_damp[1]:.2f}{'':<10} | "
          f"{chi2_damp:10.1f} | {aic_damp:10.1f} | {delta_damp:13.1f}")

    print("-" * 90)

    # ----- Gráfico do "missing V^2" médio -----
    idx = np.argsort(r)
    r_sorted = r[idx]
    missing_v2 = (Vobs**2 - Vbar**2)[idx]

    window = 200
    r_smooth = pd.Series(r_sorted).rolling(window).median()
    v2_smooth = pd.Series(missing_v2).rolling(window).median()

    r_line = np.linspace(0.1, 30.0, 200)
    v2_add = p_add[0] * r_line
    v2_damp = p_damp[0] * r_line * (1.0 - np.exp(-r_line / p_damp[1]))

    plt.figure(figsize=(10, 6))
    plt.plot(r_smooth, v2_smooth, "k-", lw=3, label="Missing $V^2$ (dados suavizados)")
    plt.plot(r_line, v2_add, "r--", lw=2,
             label=f"Aditivo linear: Γ·r (Γ={p_add[0]:.0f})")
    plt.plot(r_line, v2_damp, "g--", lw=2,
             label=f"Aditivo amortecido: Γ r (1-e^(-r/L))")

    plt.xlabel("r [kpc]")
    plt.ylabel(r"$V_{\rm obs}^2 - V_{\rm bar}^2$  [km$^2$/s$^2$]")
    plt.title("Forma média do 'Missing Mass' em V²(r)")
    plt.ylim(-1000, 10000)
    plt.xlim(0, 30)
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return {
        "multiplicative": {"chi2": chi2_mult, "aic": aic_mult, "params": p_mult},
        "additive": {"chi2": chi2_add, "aic": aic_add, "params": p_add,
                     "delta_aic": delta_add},
        "additive_damped": {"chi2": chi2_damp, "aic": aic_damp, "params": p_damp,
                            "delta_aic": delta_damp},
    }


# =============================================================================
# 7. "MAIN" DO TESTER UNIVERSAL
# =============================================================================

def run_emsti_tester_universal(mass_df, sparc_df):
    """
    Bloco único de demonstração:
      1) Fair test global (σ_sys partilhado).
      2) Fair test em sub-amostras.
      3) Jackknife.
      4) Battle of Ansätze (forma do termo em V²).
    """
    sigma_grid = np.linspace(0.5, 10.0, 15)
    eta_grid = np.linspace(0.5, 0.95, 10)
    beta_grid = np.linspace(0.5, 3.0, 10)

    print("⚙️  A correr EMSTI TESTER UNIVERSAL...\n")

    # 1) Fair test global
    df_fair = fair_test_full(mass_df, sparc_df,
                             sigma_grid=sigma_grid,
                             eta_grid=eta_grid,
                             beta_grid=beta_grid)

    # 2) Sub-amostras
    subs_results = fair_test_subsamples(mass_df, sparc_df,
                                        sigma_grid=sigma_grid,
                                        eta_grid=eta_grid,
                                        beta_grid=beta_grid)

    # 3) Jackknife (podes reduzir trials se estiver lento)
    sigma_jk, median_jk, p16_jk, p84_jk = jackknife_fair_test(
        mass_df, sparc_df,
        n_remove=20, n_trials=10,
        sigma_grid=sigma_grid,
        eta_grid=eta_grid,
        beta_grid=beta_grid,
        seed=42
    )

    # 4) Battle of Ansätze (usa σ_sys "doce" = 5 km/s)
    battle_out = run_battle_of_ansatze(mass_df, sparc_df, sigma_sys=5.0)

    print("\n✅ EMSTI TESTER UNIVERSAL concluído.")
    return {
        "fair_full": df_fair,
        "fair_subsamples": subs_results,
        "jackknife": {
            "sigma_grid": sigma_jk,
            "median": median_jk,
            "p16": p16_jk,
            "p84": p84_jk,
        },
        "battle": battle_out,
    }


if __name__ == "__main__":
    print("❌ Carregue primeiro os dados usando sparc_opener.py")
    print("Depois importe este módulo e execute:")
    print("  from sparc_tester import run_emsti_tester_universal")
    print("  results = run_emsti_tester_universal(mass_df, sparc_df)")
