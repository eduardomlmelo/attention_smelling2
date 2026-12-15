# Detecção de Code Smells com LLMs (`attention_smelling2` / DACOSx)

Esta frente experimental avalia a detecção de *code smells* em Java sobre o dataset **DACOSx** (*Long Method*, *Long Parameter List* e *Multifaceted Abstraction*), consumindo integralmente a infraestrutura compartilhada em `../shared/` e seguindo a mesma documentação consolidada no [README principal](../README.md).

## Estrutura Principal

- `main.py`: CLI canônico (`python -m attention_smelling2.main`) integrado a `shared.config`, `shared.run_manager`, `shared.backends`, `shared.parser`, `shared.metrics` e `shared.exporters`.
- `DataPreparation.py`: carregamento local do DACOSx (com download opcional via `--download-dataset`) e geração determinística de `sample_id` (`dacosx:<smell>:<id>`).
- `Experiments.py` & `ExperimentsUtil.py`: definição dos prompts (`EXP1`–`EXP4`) e execução sobre `LLMBackend`.
- `configs/`: configurações declarativas no esquema canônico `ExperimentConfig` (`smoke.yaml`, `config.yaml`, `local_config.yaml`).
- `data/smoke_dacosx.csv`: fixture local mínima para execução *smoke* 100% offline.

## Execução Rápida (a partir da raiz do repositório)

```bash
# Smoke test offline (backend mock)
python -m attention_smelling2.main --config attention_smelling2/configs/smoke.yaml --run-id smoke_att

# Execução completa (requer variável de ambiente do provedor configurado, ex.: GEMINI_API_KEY)
python -m attention_smelling2.main --config attention_smelling2/configs/config.yaml --seed 42 --download-dataset
```

Consulte o [README principal](../README.md) e [DATA.md](DATA.md) para detalhes completos de variáveis de ambiente, backends suportados, artefatos gerados e análise estatística combinada (`shared.stats_cli`).
