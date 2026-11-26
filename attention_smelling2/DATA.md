# Documentação de Dados e Reprodutibilidade

Este documento descreve a origem, a estrutura e o processo de preparação dos dados utilizados nos experimentos de detecção de *Code Smells*.

## 1. Origem dos Dados (Dataset)

O dataset base utilizado neste estudo é composto por amostras de código Java classificadas manualmente quanto à presença de *Code Smells*.

* **Fonte Original:** https://zenodo.org/records/7570428
* **Citação:** https://conf.researchr.org/details/msr-2023/msr-2023-data-showcase/2/DACOS-A-Manually-Annotated-Dataset-of-Code-Smells
* **Licença:** Sob permissão dos autores
* **URL de Download Direto (Raw):** `https://drive.google.com/file/d/1f1uwAEeysZUJS1wgjFsyj07oJ5nMD_fs/view?usp=sharing`
    * *Nota: Este link é utilizado automaticamente pelo script `main.py`.*

## 2. Estrutura de Diretórios

O projeto gera e organiza os dados automaticamente. A estrutura de diretórios esperada após a execução completa é:

```text
.
├── main.py
├── DataPreparation.py
├── ...
├── exp1_data/              # Dados gerados pelo Experimento 1
│   ├── long_method.csv
│   ├── long_list.csv
│   └── multi_abstraction.csv
├── exp2_data/              # Dados gerados pelo Experimento 2
│   └── ...
├── exp3_data/              # Dados gerados pelo Experimento 3
│   └── ...
└── exp4_data/              # Dados gerados pelo Experimento 4
    └── ...

    