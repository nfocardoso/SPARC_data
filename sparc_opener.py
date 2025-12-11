"""
SPARC DATA OPENER - Carregamento Universal de 7 Ficheiros (txt + zip)

Este script descompacta arquivos ZIP e carrega todos os ficheiros de dados SPARC,
incluindo:
- SPARC_Lelli2016c.mrt.txt (dados principais das galáxias)
- MassModels_Lelli2016c.mrt.txt (modelos de massa)
- Bulges.mrt.txt (dados de bojos)
- wise_ii.table1.txt (dados WISE)
- Arquivos individuais extraídos dos ZIPs (curvas de rotação, densidades, perfis)
"""

import os
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

# =============================================================================
# 0. CONFIGURAÇÃO
# =============================================================================

BASE_DIR = Path("SPARC_Definitive_Test").expanduser()

print(f"[BASE_DIR] {BASE_DIR.resolve()}")
print("Conteúdo inicial:")
for p in sorted(BASE_DIR.iterdir()):
    print("  ", p.name)

# =============================================================================
# 1. DESCOMPACTAR TODOS OS .zip
# =============================================================================

def unzip_all(base_dir: Path):
    zips = list(base_dir.glob("*.zip"))
    if not zips:
        print("\n[ZIP] Nenhum .zip encontrado.")
        return

    print("\n[ZIP] Encontrados os seguintes .zip:")
    for z in zips:
        print("  -", z.name)

    for z in zips:
        target = base_dir
        print(f"[ZIP] A extrair {z.name} -> {target}")
        with zipfile.ZipFile(z, "r") as zf:
            zf.extractall(target)

unzip_all(BASE_DIR)

print("\nConteúdo após unzip:")
for p in sorted(BASE_DIR.iterdir()):
    print("  ", p.name)

# =============================================================================
# 2. DETEÇÃO GENÉRICA DA PRIMEIRA LINHA DE DADOS
# =============================================================================

def detect_data_start(path: Path, validator):
    """
    Percorre o ficheiro linha a linha e encontra o índice (0-based)
    da primeira linha que passa no 'validator(line)'.
    """
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if validator(stripped):
                return i
    raise RuntimeError(f"Não encontrei início de dados em {path.name}")


# --- Validadores específicos --- #

def is_sparc_summary_line(line: str) -> bool:
    # Ex: "CamB 10 3.36 0.26 2 65.0 5.0 ..."
    parts = line.split()
    if len(parts) < 5:
        return False
    try:
        int(parts[1])         # T
        float(parts[2])       # D
        float(parts[3])       # e_D
        int(parts[4])         # f_D
        return True
    except Exception:
        return False


def is_massmodels_line(line: str) -> bool:
    # Ex: "CamB 3.36 0.16 1.99 1.5 1.86 3.75 0.0 30.32 0.0"
    parts = line.split()
    if len(parts) < 8:
        return False
    try:
        float(parts[1])   # D_Mpc
        float(parts[2])   # R_kpc
        float(parts[3])   # Vobs
        float(parts[4])   # e_Vobs
        return True
    except Exception:
        return False


def is_bulges_line(line: str) -> bool:
    parts = line.split()
    if len(parts) != 2:
        return False
    try:
        float(parts[1])
        return True
    except Exception:
        return False


def is_wise_line(line: str) -> bool:
    parts = line.split()
    if len(parts) < 3:
        return False
    try:
        float(parts[1])   # logL
        float(parts[2])   # logM
        return True
    except Exception:
        return False

# =============================================================================
# 3. LOADERS PARA CADA FICHEIRO BASE
# =============================================================================

def load_sparc_summary(path: Path) -> pd.DataFrame:
    """
    Versão via whitespace (robusta) em vez de fixed-width.
    Reconstrói 'Ref' juntando todas as colunas extra.
    """
    start_idx = detect_data_start(path, is_sparc_summary_line)
    print(f"[SPARC] primeira linha de dados: {start_idx}")

    # Lê tudo como whitespace; refs podem criar colunas extra
    df_raw = pd.read_table(
        path,
        sep=r"\s+",
        header=None,
        skiprows=start_idx,
        engine="python",
        comment=None,
    )

    # Os primeiros 18 campos são bem definidos; o resto é 'Ref'
    base_cols = [
        "Galaxy", "T", "D", "e_D", "f_D",
        "Inc", "e_Inc", "L36", "e_L36",
        "Reff", "SBeff", "Rdisk", "SBdisk",
        "MHI", "RHI", "Vflat", "e_Vflat", "Q",
    ]

    if df_raw.shape[1] < len(base_cols):
        raise RuntimeError(
            f"SPARC: esperava pelo menos {len(base_cols)} colunas, "
            f"mas só encontrei {df_raw.shape[1]}"
        )

    df_base = df_raw.iloc[:, :len(base_cols)].copy()
    df_base.columns = base_cols

    # Tudo o que vem depois é parte da referência (Ref)
    if df_raw.shape[1] > len(base_cols):
        ref_part = df_raw.iloc[:, len(base_cols):].astype(str)
        df_base["Ref"] = ref_part.apply(
            lambda row: " ".join(v for v in row if v.lower() != "nan").strip(),
            axis=1,
        )
    else:
        df_base["Ref"] = ""

    # Limpar tipos
    df_base["Galaxy"] = df_base["Galaxy"].astype(str).str.strip()
    for c in [
        "T", "D", "e_D", "f_D", "Inc", "e_Inc",
        "L36", "e_L36", "Reff", "SBeff", "Rdisk",
        "SBdisk", "MHI", "RHI", "Vflat", "e_Vflat", "Q",
    ]:
        df_base[c] = pd.to_numeric(df_base[c], errors="coerce")

    print(f"[SPARC] shape: {df_base.shape}")
    return df_base


def load_massmodels(path: Path) -> pd.DataFrame:
    start_idx = detect_data_start(path, is_massmodels_line)
    print(f"[MassModels] primeira linha de dados: {start_idx}")

    names = [
        "ID", "D_Mpc", "R_kpc", "Vobs", "e_Vobs",
        "Vgas", "Vdisk", "Vbul", "SBdisk", "SBbul",
    ]

    df = pd.read_table(
        path,
        sep=r"\s+",
        header=None,
        names=names,
        skiprows=start_idx,
        engine="python",
    )

    df["ID"] = df["ID"].astype(str).str.strip()
    for c in names[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    print(f"[MassModels] shape: {df.shape}")
    return df


def load_bulges(path: Path) -> pd.DataFrame:
    start_idx = detect_data_start(path, is_bulges_line)
    print(f"[Bulges] primeira linha de dados: {start_idx}")

    df = pd.read_table(
        path,
        sep=r"\s+",
        header=None,
        names=["Galaxy", "Lbul"],
        skiprows=start_idx,
        engine="python",
    )

    df["Galaxy"] = df["Galaxy"].astype(str).str.strip()
    df["Lbul"] = pd.to_numeric(df["Lbul"], errors="coerce")

    print(f"[Bulges] shape: {df.shape}")
    return df


def load_wise(path: Path) -> pd.DataFrame:
    start_idx = detect_data_start(path, is_wise_line)
    print(f"[WISE] primeira linha de dados: {start_idx}")

    df = pd.read_table(
        path,
        sep=r"\s+",
        header=None,
        names=["Galaxy", "logL", "logM", "e_M", "color", "ML"],
        skiprows=start_idx,
        engine="python",
    )

    df["Galaxy"] = df["Galaxy"].astype(str).str.strip()
    for c in ["logL", "logM", "e_M", "color", "ML"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    print(f"[WISE] shape: {df.shape}")
    return df

# =============================================================================
# 4. EXECUTAR LOADERS
# =============================================================================

def load_all_data():
    """Carrega todos os ficheiros de dados e retorna dicionário com DataFrames."""
    sparc_path  = BASE_DIR / "SPARC_Lelli2016c.mrt.txt"
    mass_path   = BASE_DIR / "MassModels_Lelli2016c.mrt.txt"
    bulges_path = BASE_DIR / "Bulges.mrt.txt"
    wise_path   = BASE_DIR / "wise_ii.table1.txt"

    print("\n[LOAD] A carregar SPARC summary…")
    sparc_df = load_sparc_summary(sparc_path)
    print(sparc_df.head(), "\n")

    print("[LOAD] A carregar MassModels…")
    mass_df = load_massmodels(mass_path)
    print(mass_df.head(), "\n")

    print("[LOAD] A carregar Bulges…")
    bulges_df = load_bulges(bulges_path)
    print(bulges_df.head(), "\n")

    print("[LOAD] A carregar WISE…")
    wise_df = load_wise(wise_path)
    print(wise_df.head(), "\n")

    # =============================================================================
    # 5. VALIDAÇÕES RÁPIDAS
    # =============================================================================

    print("Nº de galáxias em SPARC summary:", sparc_df["Galaxy"].nunique())
    print("Nº de galáxias em MassModels:", mass_df["ID"].nunique())
    print("Nº de galáxias em Bulges:", bulges_df["Galaxy"].nunique())
    print("Nº de galáxias em WISE:", wise_df["Galaxy"].nunique())

    print("\nExemplo de join rápido SPARC + MassModels para 'CamB':")
    g = "CamB"
    print("SPARC row:\n", sparc_df[sparc_df["Galaxy"] == g])
    print("\nMassModels:\n", mass_df[mass_df["ID"] == g].head())

    # =============================================================================
    # 6. VALIDAR FICHEIROS INDIVIDUAIS (ROTATION CURVES, DENSIDADES, SFB)
    # =============================================================================

    def show_head_text(path: Path, n: int = 10):
        print("\n" + "═" * 80)
        print("📄", path.name)
        print("═" * 80)
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= n:
                    break
                print(line.rstrip())

    # Ficheiros de curvas de rotação (_rotmod.dat)
    rot_files = sorted(BASE_DIR.glob("*_rotmod.dat"))
    print(f"\n[ROTATION CURVES] {len(rot_files)} ficheiros *_rotmod.dat encontrados.")
    if rot_files:
        show_head_text(rot_files[0], n=10)

    # Ficheiros de densidades (*.dens)
    dens_files = sorted(BASE_DIR.glob("*.dens"))
    print(f"\n[DENSIDADES] {len(dens_files)} ficheiros *.dens encontrados.")
    if dens_files:
        show_head_text(dens_files[0], n=10)

    # Ficheiros de perfis de superfície (*.sfb)
    sfb_files = sorted(BASE_DIR.glob("*.sfb"))
    print(f"\n[SURFACE BRIGHTNESS] {len(sfb_files)} ficheiros *.sfb encontrados.")
    if sfb_files:
        show_head_text(sfb_files[0], n=10)

    print("\n✅ Opener universal concluído: dados base SPARC lidos e validados.")

    return {
        'sparc_df': sparc_df,
        'mass_df': mass_df,
        'bulges_df': bulges_df,
        'wise_df': wise_df
    }


if __name__ == "__main__":
    data = load_all_data()
    sparc_df = data['sparc_df']
    mass_df = data['mass_df']
    bulges_df = data['bulges_df']
    wise_df = data['wise_df']

    print("\n📦 Dados carregados com sucesso!")
    print("Variáveis disponíveis: sparc_df, mass_df, bulges_df, wise_df")
