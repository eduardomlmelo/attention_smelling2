#!/bin/bash
set -e

# ==============================================================================
# Script de Execução Reprodutível
# Uso: ./scripts/run_experiment.sh [caminho_config] [seed]
# Exemplo: ./scripts/run_experiment.sh configs/config.yaml 42
# ==============================================================================

# Resolve o diretório raiz do projeto (onde o script está)
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

# 1. Definição de Parâmetros (Defaults)
CONFIG_PATH=${1:-"configs/config.yaml"}
SEED=${2:-42}

# Gera timestamp UTC (formato YYYYMMDDTHHMMSSZ)
TIMESTAMP=$(date -u +"%Y%m%dT%H%M%SZ")
RESULTS_DIR="results/${TIMESTAMP}"

# 2. Preparação do Diretório
mkdir -p "$RESULTS_DIR"

echo "========================================================"
echo ">>> INICIANDO EXPERIMENTO (RUN ID: ${TIMESTAMP})"
echo ">>> Configuração: ${CONFIG_PATH}"
echo ">>> Seed: ${SEED}"
echo ">>> Diretório de Saída: ${RESULTS_DIR}"
echo "========================================================"

# 3. Criação de Snapshots (Rastreabilidade)
echo ">>> [1/3] Criando snapshot do ambiente..."

# Salva versões exatas das libs usadas
pip freeze > "${RESULTS_DIR}/requirements_snapshot.txt"

# Salva o hash do commit atual (se for um repo git)
git rev-parse HEAD > "${RESULTS_DIR}/commit_hash.txt" 2>/dev/null || echo "Git repo not found" > "${RESULTS_DIR}/commit_hash.txt"

# Salva cópia da configuração usada
cp "$CONFIG_PATH" "${RESULTS_DIR}/config_snapshot.yaml"

# 4. Execução do Experimento
echo ">>> [2/3] Executando main.py..."
echo "    (Aguarde... logs estão sendo salvos em ${RESULTS_DIR}/execution.log)"

start_time=$(date +%s)

# Executa o python, exibindo na tela E salvando no log ao mesmo tempo (tee)
python main.py --config "$CONFIG_PATH" --seed "$SEED" --run_id "$TIMESTAMP" 2>&1 | tee "${RESULTS_DIR}/execution.log"
exit ${PIPESTATUS[0]}

end_time=$(date +%s)
duration=$((end_time - start_time))

# 5. Organização dos Artefatos
echo ">>> [3/3] Organizando resultados..."


echo "========================================================"
echo ">>> SUCESSO! Experimento concluído em ${duration}s."
echo ">>> Todos os artefatos salvos em: ${RESULTS_DIR}"
echo "========================================================"