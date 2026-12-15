# Attention Smelling & Crowdsmelling — Infraestrutura Reprodutível de Detecção de Code Smells com LLMs

Este repositório unifica duas frentes experimentais de detecção de *code smells* em Java com Grandes Modelos de Linguagem (LLMs) sobre uma infraestrutura compartilhada (`shared/`), com execução local via linha de comando, paridade estrita de artefatos e análise estatística inferencial pareada (**Teste Q de Cochran** e **Teste de McNemar**).

## 1. Visão Geral das Frentes Experimentais

1. **`attention_smelling2` (Dataset DACOSx)**
   - Avalia *code smells* em Java: `long_method`, `long_parameter_list` e `multifaceted_abstraction`.
   - Executa 4 experimentos progressivos: `EXP1` (baseline por menção), `EXP2` (definições especializadas), `EXP3` (métricas estáticas de código) e `EXP4` (ajuste de hiperparâmetros).
   - Gera `sample_id` determinístico prefixado por `dacosx:<smell>:<id>`.

2. **`crowdsmelling` (Dataset Crowdsmelling — SBES25)**
   - Migrado integralmente do notebook Colab para CLI local modular (sem dependência de `google.colab` ou acesso obrigatório ao Google Drive).
   - Avalia *code smells* em Java: `long_method`, `god_class` e `feature_envy` nos mesmos 4 experimentos (`EXP1`–`EXP4`).
   - Gera `sample_id` determinístico prefixado por `crowdsmelling:<smell>:<id>`, garantindo unicidade global e compatibilidade direta ao combinar os dois datasets.

3. **Análise Estatística Pareada (`shared.stats_cli`)**
   - Ponto de entrada separado que lê diretórios de execução (`run_dir`) ou arquivos `predictions.csv` — tanto de uma única frente quanto **dos dois conjuntos juntos** (`DACOSx ∪ Crowdsmelling`).
   - Executa **Teste Q de Cochran** ($\ge 3$ grupos comparados) e **Teste de McNemar** (comparações pareadas 2 a 2, inclusive *post-hoc* com correção Holm-Bonferroni / Bonferroni).

---

## 2. Pré-requisitos e Instalação

- Python **3.10+**
- `pip` / ambiente virtual (`.venv`)

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

*(Alternativamente, `pip install -r requirements.txt`.)*

---

## 3. Configuração de Credenciais e Backends Suportados

Nenhuma chave de API ou URL privada deve ser gravada nos arquivos YAML versionados. Configure via variáveis de ambiente (ou arquivo `.env` local baseado em [.env.example](.env.example)):

| Backend (`llm.backend`) | Provedor / Uso | Variáveis de Ambiente |
| --- | --- | --- |
| `mock` | Simulação determinística offline (sem custos de API) | Nenhuma |
| `openai` | OpenAI (ex.: `gpt-4o`, `gpt-4o-mini`) | `AS_OPENAI_API_TOKEN` |
| `gemini` | Google Gemini (ex.: `gemini-2.5-pro`) | `GEMINI_API_KEY` |
| `jev` / `local` | Servidores locais/customizados compatíveis com OpenAI / LM Studio / Jev | `JEV_API_URL` (ou `llm.endpoint_url` no YAML) e opcionalmente `JEV_API_TOKEN` |

Exemplo no PowerShell:

```powershell
$env:AS_OPENAI_API_TOKEN="sk-..."
$env:GEMINI_API_KEY="AIza..."
$env:JEV_API_URL="http://localhost:1234"
```

---

## 4. Comandos de Execução

### 4.1. Testes *Smoke* Offline (Backend `mock`, sem rede)

```bash
# Frente 1: attention_smelling2 (DACOSx smoke)
python -m attention_smelling2.main \
  --config attention_smelling2/configs/smoke.yaml \
  --run-id smoke_att

# Frente 2: crowdsmelling (Crowdsmelling smoke)
python -m crowdsmelling.main \
  --config crowdsmelling/configs/smoke.yaml \
  --run-id smoke_crowd
```

### 4.2. Experimentos Completos

Cada frente lê seu arquivo YAML declarativo (`ExperimentConfig`) em `configs/config.yaml` (Gemini/API) ou `configs/local_config.yaml` (servidor local/Jev):

```bash
# attention_smelling2 (use --download-dataset na primeira execução se o CSV local não existir)
python -m attention_smelling2.main \
  --config attention_smelling2/configs/config.yaml \
  --seed 42 \
  --run-id dacosx_gemini_run1 \
  --download-dataset

# crowdsmelling (use --download-dataset para baixar os CSVs para crowdsmelling/data/raw)
python -m crowdsmelling.main \
  --config crowdsmelling/configs/config.yaml \
  --seed 42 \
  --run-id crowd_gemini_run1 \
  --download-dataset
```

Parâmetros úteis em ambas as frentes: `--seed <N>`, `--run-id <ID>`, `--output-root <DIR>`, `--download-dataset`.

### 4.3. Análise Estatística (Q de Cochran e McNemar)

O comando `shared.stats_cli` aceita múltiplas runs — seja de uma mesma frente ou **combinando `attention_smelling2` e `crowdsmelling` juntos**:

```bash
# Exemplo 1: Combinando os dois conjuntos juntos (smoke_att + smoke_crowd) por experimento (EXP1..EXP4)
python -m shared.stats_cli \
  --inputs results/attention_smelling2/smoke_att results/crowdsmelling/smoke_crowd \
  --axes by_experiment \
  --alpha 0.05 \
  --error-policy exclude_invalid \
  --correction holm \
  --output-dir results/statistical_analysis/smoke_combined

# Exemplo 2: Comparando 3 modelos sobre os dois conjuntos combinados (by_model e by_experiment)
python -m shared.stats_cli \
  --inputs \
    results/attention_smelling2/dacosx_gpt results/crowdsmelling/crowd_gpt \
    results/attention_smelling2/dacosx_gemini results/crowdsmelling/crowd_gemini \
    results/attention_smelling2/dacosx_local results/crowdsmelling/crowd_local \
  --axes by_model by_experiment \
  --alpha 0.05 \
  --error-policy exclude_invalid \
  --correction holm \
  --output-dir results/statistical_analysis/models_combined
```

Opções principais do `shared.stats_cli`:
- `--axes`: `by_model`, `by_experiment`, `by_model_experiment`
- `--error-policy`: `exclude_invalid` (padrão) ou `treat_as_incorrect`
- `--correction`: `holm` (padrão), `bonferroni` ou `none`
- `--mcnemar-mode`: `auto` (exato quando $b+c < 25$, assintótico corrigido caso contrário), `exact`, `asymptotic`
- `--posthoc-policy`: `always` (padrão) ou `if_cochran_significant`
- `--strict-exact-match`: exige exatamente o mesmo conjunto de `sample_id`s entre grupos comparados

### 4.4. Suíte de Testes Automatizados (Offline)

```bash
pytest -q
```

---

## 5. Artefatos Gerados e Esquema Canônico

Toda execução de `attention_smelling2` ou `crowdsmelling` cria um diretório isolado `results/<track>/<run_id>/` validado automaticamente por `validate_run_directory` com exatamente os mesmos 5 artefatos + log:

| Arquivo | Descrição |
| --- | --- |
| `run_config.yaml` | Snapshot sanitizado da configuração (`ExperimentConfig`, sem segredos) e timestamp UTC |
| `predictions.csv` | Predições por instância (`sample_id`, `track`, `dataset`, `experiment`, `code_smell`, `model`, `expected_label`, `predicted_label`, `is_correct`, `parse_status`, `raw_response`, tokens, `cost_usd`, `latency_seconds`) |
| `metrics.json` | Métricas (`accuracy`, `precision`, `recall`, `f1_score`, `auc_score`, `tp`, `fp`, `tn`, `fn`, contagens de cobertura/`parse_status`) por `(experiment, code_smell)` e `ALL`, além de telemetria em 3 níveis (`overall`, `by_experiment`, `by_experiment_smell`) |
| `summary_table.csv` | Tabela plana consolidando métricas + tokens + custo USD + tempo por `(experiment, code_smell)` e `ALL` |
| `<run_id>.xlsx` | Planilha Excel com abas individuais por *code smell*, aba `Resumo_Metricas` e aba `Custos_e_Tempo` |
| `run.log` | Log operacional isolado da execução |

A análise estatística (`shared.stats_cli`) gera em `--output-dir`:
- `statistical_tests.json`: relatório completo com metadados (`tracks_included`, `datasets_included`, `alpha`, `error_policy`, `correction_method`), resumo de alinhamento por `sample_id`, resultados de **Cochran's Q** ($Q$, $df$, *p-value*, significância) e resultados pareados de **McNemar** ($a, b, c, d$, método exato/assintótico, *p-value* bruto e ajustado).
- `statistical_tests.csv`: tabela pronta para planilhas e artigos com uma linha por teste (Cochran Q e cada par McNemar).
