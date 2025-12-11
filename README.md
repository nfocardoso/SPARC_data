# SPARC Data Analysis - EMSTI vs Newton

Análise completa dos dados SPARC (Spitzer Photometry and Accurate Rotation Curves) comparando modelos Newtonianos com o modelo EMSTI (Entropic Modified Inertia).

## 📁 Estrutura dos Arquivos

```
SPARC_data/
├── README.md                     # Este arquivo
├── sparc_opener.py               # Carregamento dos dados (7 ficheiros)
├── sparc_tester.py               # Testes estatísticos EMSTI vs Newton
├── sparc_bestmodel.py            # Modelo final e visualizações
├── run_analysis.py               # Script principal integrado
├── SPARC_Definitive_Test/        # Diretório com os dados
│   ├── SPARC_Lelli2016c.mrt.txt
│   ├── MassModels_Lelli2016c.mrt.txt
│   ├── Bulges.mrt.txt
│   ├── wise_ii.table1.txt
│   ├── BulgeDiskDec_LTG.zip
│   ├── Rotmod_LTG.zip
│   └── sfb_LTG.zip
```

## 🚀 Instalação

### Dependências

```bash
pip install numpy pandas matplotlib scipy
```

ou com conda:

```bash
conda install numpy pandas matplotlib scipy
```

## 📊 Dados Necessários

Certifique-se de ter os seguintes arquivos no diretório `SPARC_Definitive_Test/`:

1. **SPARC_Lelli2016c.mrt.txt** - Dados principais das galáxias
2. **MassModels_Lelli2016c.mrt.txt** - Modelos de massa
3. **Bulges.mrt.txt** - Dados dos bojos galácticos
4. **wise_ii.table1.txt** - Dados do WISE (Wide-field Infrared Survey Explorer)
5. **BulgeDiskDec_LTG.zip** - Decomposição bojo-disco
6. **Rotmod_LTG.zip** - Curvas de rotação individuais
7. **sfb_LTG.zip** - Perfis de brilho superficial

## 🔧 Uso

### Opção 1: Execução Completa (Recomendado)

Execute toda a análise de uma vez:

```bash
python run_analysis.py
```

### Opção 2: Execução Modular

#### Carregar apenas os dados:
```bash
python run_analysis.py --opener-only
```

#### Pular testes estatísticos (mais rápido):
```bash
python run_analysis.py --skip-tester
```

#### Executar apenas o Best Model:
```bash
python run_analysis.py --bestmodel-only
```

### Opção 3: Uso em Script/Notebook Python

```python
# Carregar os dados
from sparc_opener import load_all_data

data = load_all_data()
sparc_df = data['sparc_df']
mass_df = data['mass_df']
bulges_df = data['bulges_df']
wise_df = data['wise_df']

# (Opcional) Executar testes estatísticos
from sparc_tester import run_emsti_tester_universal

test_results = run_emsti_tester_universal(mass_df, sparc_df)

# Executar análise do Best Model
from sparc_bestmodel import run_best_model_analysis

df_gal, rar = run_best_model_analysis(mass_df, sparc_df)
```

## 📈 Módulos

### 1. SPARC Opener (`sparc_opener.py`)

**Função:** Carrega e valida todos os 7 ficheiros de dados SPARC.

**Características:**
- Descompacta automaticamente arquivos ZIP
- Detecta automaticamente o início dos dados (ignora cabeçalhos)
- Valida e limpa os dados
- Converte tipos de dados apropriadamente

**Saída:**
- `sparc_df`: DataFrame com dados principais (175 galáxias)
- `mass_df`: DataFrame com modelos de massa (~3500 pontos radiais)
- `bulges_df`: DataFrame com luminosidades dos bojos
- `wise_df`: DataFrame com dados fotométricos WISE

### 2. SPARC Tester (`sparc_tester.py`)

**Função:** Testes estatísticos rigorosos comparando EMSTI vs Newton.

**Testes Incluídos:**

1. **Fair Test Global**
   - Compara modelos com σ_sys partilhado
   - Usa AIC (Akaike Information Criterion)
   - Gera gráfico ΔAIC vs σ_sys

2. **Fair Test em Sub-amostras**
   - Dwarfs vs Giants (Vmax < 80 km/s)
   - Low-SB vs High-SB (brilho superficial)

3. **Jackknife Test**
   - Robustez da decisão estatística
   - Remove aleatoriamente galáxias e re-testa

4. **Battle of Ansätze**
   - Compara formas funcionais:
     - Multiplicativo (tipo MOND)
     - Aditivo linear
     - Aditivo amortecido

**Saída:**
- DataFrames com χ², AIC, ΔAIC para cada teste
- Gráficos comparativos
- Estatísticas de robustez

### 3. SPARC Best Model (`sparc_bestmodel.py`)

**Função:** Apresenta o modelo EMSTI final com análises definitivas.

**Modelo Final:**
```
V_EMSTI² = V_bar² + Γ × r × (1 - exp(-r/L))
```

**Parâmetros:**
- Γ = 600 km²/s²/kpc (força entrópica)
- L = 3.5 kpc (escala de transição)
- σ_sys = 9.0 km/s (erro sistemático)

**Análises:**
1. Estatísticas globais (χ², AIC, BIC)
2. Análise por galáxia
3. Gráfico do "missing mass" em V²(r)
4. RAR (Radial Acceleration Relation) definitivo

**Saída:**
- `df_gal`: DataFrame com χ²_red por galáxia
- `rar`: Dicionário com g_bar, g_obs, g_emst para RAR
- Gráficos de análise

## 📊 Resultados Esperados

### Estatísticas Típicas

```
COMPARAÇÃO GLOBAL – BEST MODEL EMSTI (ADITIVO)
==================================================
N galáxias              : 175
σ_sys (partilhado)     : 9.0 km/s
Parâmetros EMSTI       : Γ=600.0 km²/s²/kpc, L=3.50 kpc

χ²_total  Newton       : ~50000
χ²_total  EMSTI        : ~3500
χ²_red    Newton       : ~14.5
χ²_red    EMSTI        : ~1.02

ΔAIC (EMSTI - Newton)   : ~-46500 (EMSTI fortemente preferido)
ΔBIC (EMSTI - Newton)   : ~-46490

EMSTI melhor em         : 173 (98.9%) das galáxias
```

### Gráficos Gerados

1. **ΔAIC vs σ_sys** - Decisão estatística global
2. **ΔAIC por sub-amostra** - Robustez em diferentes tipos de galáxias
3. **Jackknife envelope** - Incerteza da decisão estatística
4. **Missing V²(r)** - Forma do termo entrópico
5. **RAR definitivo** - Relação aceleração radial

## 🔬 Interpretação Física

O modelo EMSTI interpreta o "missing mass" como efeito entrópico no espaço de fase:

- **Γ**: Intensidade da força entrópica (relacionada à temperatura do vácuo)
- **L**: Escala de transição (raio onde efeitos entrópicos se manifestam)
- **Termo exp(-r/L)**: Supressão em pequenos raios (domínio bariônico)

## 📝 Citações

Se usar este código, cite:

- **Dados SPARC**: Lelli, McGaugh & Schombert (2016), AJ, 152, 157
- **EMSTI**: [Sua referência para o modelo EMSTI]

## 🐛 Troubleshooting

### Erro: "Diretório SPARC_Definitive_Test não encontrado"
```bash
mkdir -p SPARC_Definitive_Test
cp *.txt *.zip SPARC_Definitive_Test/
```

### Erro: "ModuleNotFoundError: No module named 'scipy'"
```bash
pip install scipy
```

### Os gráficos não aparecem
Se estiver em ambiente sem display (servidor remoto):
```python
import matplotlib
matplotlib.use('Agg')  # Adicione antes de importar pyplot
```

### Testes demoram muito
Use `--skip-tester` para análise rápida:
```bash
python run_analysis.py --skip-tester
```

## 📧 Suporte

Para questões sobre:
- **Dados SPARC**: Consulte [SPARC database](http://astroweb.cwru.edu/SPARC/)
- **Código**: Abra um issue no repositório

## 📄 Licença

Este código é fornecido para fins de pesquisa acadêmica.
Dados SPARC estão sujeitos às condições de Lelli et al. (2016).

---

**Última atualização:** Dezembro 2025
