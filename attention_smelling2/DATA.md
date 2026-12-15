# Documentação de Dados e Reprodutibilidade — DACOSx (`attention_smelling2`)

Este documento descreve a origem, a preparação e a estrutura dos dados utilizados pela frente `attention_smelling2`.

## 1. Origem dos Dados (DACOSx)

- **Fonte Original:** https://zenodo.org/records/7570428
- **Referência:** DACOS — A Manually Annotated Dataset of Code Smells (MSR 2023)
- **URL de Download Configurada (`data.source_url`):** `https://drive.google.com/file/d/1M4ZTBWNLBqQgnLTLI5R_-_UXlmjvezlp/view?usp=sharing`
- **Caminho Local Padrão (`data.raw_path`):** `attention_smelling2/data/raw/MasterDataset.csv`
- **Fixture Offline (`smoke.yaml`):** `attention_smelling2/data/smoke_dacosx.csv`

Para baixar automaticamente o dataset completo na primeira execução (apenas fora do modo *mock*), passe `--download-dataset` ao comando CLI.

## 2. `sample_id` Determinístico e Saídas

Cada instância preparada recebe um identificador determinístico e globalmente único no formato `dacosx:<code_smell>:<id>` (usando `sample_id` original do DACOSx ou hash SHA-256 determinístico como fallback), evitando colisões ao combinar execuções com a frente `crowdsmelling`.

Todos os artefatos de saída são gravados exclusivamente no diretório isolado `results/attention_smelling2/<run_id>/`:

- `run_config.yaml`
- `predictions.csv`
- `metrics.json`
- `summary_table.csv`
- `<run_id>.xlsx`
- `run.log`
