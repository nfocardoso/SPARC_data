# 🚀 QUICK START - SPARC Analysis

## Início Rápido (3 passos)

### 1️⃣ Instalar Dependências
```bash
pip install numpy pandas matplotlib scipy
```

### 2️⃣ Executar Análise Completa
```bash
python run_analysis.py
```

### 3️⃣ Ou Executar Análise Rápida (sem testes estatísticos)
```bash
python run_analysis.py --skip-tester
```

## 📊 O que será gerado?

### Saída no Terminal:
- Estatísticas de carregamento dos dados
- Resultados dos testes estatísticos (opcional)
- Comparação Newton vs EMSTI
- Valores de χ², AIC, BIC

### Gráficos (janelas pop-up):
1. **ΔAIC vs σ_sys** - Decisão estatística
2. **Missing V²(r)** - Forma do termo entrópico
3. **RAR Plot** - Relação aceleração radial

## 🔧 Opções Úteis

```bash
# Apenas carregar dados (sem análise)
python run_analysis.py --opener-only

# Pular testes estatísticos (mais rápido, ~1 min)
python run_analysis.py --skip-tester

# Executar apenas o best model
python run_analysis.py --bestmodel-only
```

## 💻 Uso em Python/Jupyter

```python
# Carregar dados
from sparc_opener import load_all_data
data = load_all_data()
sparc_df = data['sparc_df']
mass_df = data['mass_df']

# Executar Best Model
from sparc_bestmodel import run_best_model_analysis
df_gal, rar = run_best_model_analysis(mass_df, sparc_df)

# Ver resultados por galáxia
print(df_gal.head())

# Galáxias onde EMSTI é melhor
emsti_wins = df_gal[df_gal['EMSTI_better']]
print(f"EMSTI melhor em {len(emsti_wins)} galáxias")
```

## 📈 Resultados Esperados

```
COMPARAÇÃO GLOBAL – BEST MODEL EMSTI (ADITIVO)
==================================================
N galáxias              : 175
σ_sys (partilhado)     : 9.0 km/s
Parâmetros EMSTI       : Γ=600.0 km²/s²/kpc, L=3.50 kpc

χ²_red    Newton       : ~14.5  ❌
χ²_red    EMSTI        : ~1.02  ✅

ΔAIC (EMSTI - Newton)   : ~-46500  (EMSTI fortemente preferido!)
EMSTI melhor em         : 173 (98.9%) das galáxias
```

## ⏱️ Tempo de Execução

| Modo | Tempo Aproximado |
|------|------------------|
| `--opener-only` | ~5 segundos |
| `--skip-tester` | ~1 minuto |
| Completo | ~10-15 minutos |

## ❓ Problemas Comuns

### Erro: "ModuleNotFoundError"
```bash
pip install numpy pandas matplotlib scipy
```

### Gráficos não aparecem
- Certifique-se de ter um display gráfico
- Em servidor remoto, use X11 forwarding ou salve como imagem

### Script demora muito
Use `--skip-tester` para análise rápida:
```bash
python run_analysis.py --skip-tester
```

## 📚 Documentação Completa

Veja `README.md` para:
- Detalhes sobre cada módulo
- Interpretação física dos resultados
- Citações e referências
- Troubleshooting avançado

## 📧 Ajuda

Consulte:
- `README.md` - Documentação completa
- Comentários nos códigos Python
- [SPARC Database](http://astroweb.cwru.edu/SPARC/)

---

**Pronto para começar? Execute:**
```bash
python run_analysis.py --skip-tester
```
