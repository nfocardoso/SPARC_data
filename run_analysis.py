#!/usr/bin/env python3
"""
SPARC DATA ANALYSIS - Script Principal

Este script executa a análise completa dos dados SPARC em três etapas:
1. OPENER: Carrega todos os dados (7 ficheiros txt + zip)
2. TESTER: Testa diferentes modelos EMSTI vs Newton
3. BEST MODEL: Apresenta o modelo final com análises detalhadas

Uso:
    python run_analysis.py [--skip-tester]

Opções:
    --skip-tester    Pula os testes e vai direto para o best model
    --opener-only    Apenas carrega os dados
    --tester-only    Apenas executa os testes (requer dados já carregados)
    --bestmodel-only Apenas executa o best model (requer dados já carregados)
"""

import sys
import argparse
from pathlib import Path

# Importar os módulos
from sparc_opener import load_all_data
from sparc_tester import run_emsti_tester_universal
from sparc_bestmodel import run_best_model_analysis


def print_header(text):
    """Imprime um cabeçalho formatado."""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Análise completa dos dados SPARC - EMSTI vs Newton"
    )
    parser.add_argument(
        "--skip-tester",
        action="store_true",
        help="Pula os testes estatísticos e vai direto para o best model"
    )
    parser.add_argument(
        "--opener-only",
        action="store_true",
        help="Apenas carrega os dados e termina"
    )
    parser.add_argument(
        "--tester-only",
        action="store_true",
        help="Apenas executa os testes (requer dados já carregados)"
    )
    parser.add_argument(
        "--bestmodel-only",
        action="store_true",
        help="Apenas executa o best model (requer dados já carregados)"
    )

    args = parser.parse_args()

    # Verificar se SPARC_Definitive_Test existe
    base_dir = Path("SPARC_Definitive_Test")
    if not base_dir.exists():
        print("❌ Erro: Diretório SPARC_Definitive_Test não encontrado!")
        print("Execute primeiro: mkdir -p SPARC_Definitive_Test")
        print("E copie os arquivos .txt e .zip para lá.")
        sys.exit(1)

    results = {}

    # ETAPA 1: OPENER (carregar dados)
    if not args.tester_only and not args.bestmodel_only:
        print_header("ETAPA 1: CARREGAMENTO DE DADOS (OPENER)")
        try:
            data = load_all_data()
            sparc_df = data['sparc_df']
            mass_df = data['mass_df']
            bulges_df = data['bulges_df']
            wise_df = data['wise_df']

            print(f"\n✅ Dados carregados com sucesso!")
            print(f"   - SPARC summary: {len(sparc_df)} galáxias")
            print(f"   - Mass models: {len(mass_df)} pontos de dados")
            print(f"   - Bulges: {len(bulges_df)} entradas")
            print(f"   - WISE: {len(wise_df)} entradas")

            results['data'] = data

            if args.opener_only:
                print("\n✅ Opener concluído. Use os DataFrames para análise customizada.")
                return results

        except Exception as e:
            print(f"❌ Erro ao carregar dados: {e}")
            sys.exit(1)

    # ETAPA 2: TESTER (testes estatísticos)
    if not args.skip_tester and not args.opener_only and not args.bestmodel_only:
        print_header("ETAPA 2: TESTES ESTATÍSTICOS (TESTER)")
        print("⚠️  AVISO: Esta etapa pode demorar vários minutos...")
        print("Pressione Ctrl+C para cancelar e pular para o Best Model")

        try:
            test_results = run_emsti_tester_universal(mass_df, sparc_df)
            results['tests'] = test_results
            print("\n✅ Testes concluídos!")

            if args.tester_only:
                print("\n✅ Tester concluído.")
                return results

        except KeyboardInterrupt:
            print("\n\n⚠️  Testes interrompidos pelo usuário.")
            print("Continuando para o Best Model...\n")
        except Exception as e:
            print(f"\n❌ Erro nos testes: {e}")
            print("Continuando para o Best Model...\n")

    # ETAPA 3: BEST MODEL (modelo final)
    if not args.opener_only and not args.tester_only:
        print_header("ETAPA 3: MODELO FINAL (BEST MODEL)")
        try:
            df_gal_best, rar_best = run_best_model_analysis(mass_df, sparc_df)
            results['bestmodel'] = {
                'per_galaxy': df_gal_best,
                'rar': rar_best
            }
            print("\n✅ Best Model concluído!")

        except Exception as e:
            print(f"❌ Erro no best model: {e}")
            sys.exit(1)

    # Resumo final
    print_header("ANÁLISE COMPLETA")
    print("✅ Análise SPARC concluída com sucesso!")
    print("\nResultados disponíveis em 'results':")
    if 'data' in results:
        print("  - results['data']: DataFrames carregados")
    if 'tests' in results:
        print("  - results['tests']: Resultados dos testes estatísticos")
    if 'bestmodel' in results:
        print("  - results['bestmodel']: Análise do modelo final")

    print("\n📊 Gráficos foram gerados e devem estar visíveis.")
    print("💾 Para salvar os resultados, use pickle ou pandas.to_csv()")

    return results


if __name__ == "__main__":
    results = main()
