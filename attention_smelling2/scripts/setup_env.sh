#!/bin/bash

# Define que o script deve parar se houver erro
set -e

# Obtém o diretório onde este script está e define a raiz do projeto (um nível acima)
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
PROJECT_ROOT="$SCRIPT_DIR/.."

# Navega para a raiz do projeto
cd "$PROJECT_ROOT"

echo ">>> Iniciando configuração do ambiente em: $(pwd)"

# 1. Cria o ambiente virtual se não existir
if [ ! -d ".venv" ]; then
    echo ">>> Criando ambiente virtual (.venv)..."
    # Tenta usar python3.11, se não tiver, usa python3 padrão
    if command -v python3.11 &> /dev/null; then
        python3.11 -m venv .venv
    else
        python3 -m venv .venv
    fi
else
    echo ">>> Ambiente virtual (.venv) já existe."
fi

# 2. Ativa o ambiente
source .venv/bin/activate

# 3. Atualiza ferramentas básicas do pip
echo ">>> Atualizando pip, setuptools e wheel..."
pip install --upgrade pip setuptools wheel

# 4. Instala dependências
if [ -f "requirements.txt" ]; then
    echo ">>> Instalando dependências do requirements.txt..."
    pip install -r requirements.txt
else
    echo "ERRO: requirements.txt não encontrado na raiz do projeto!"
    exit 1
fi

echo ""
echo ">>> Configuração concluída com sucesso!"
echo ">>> Para ativar o ambiente, execute na raiz:"
echo "    source .venv/bin/activate"
