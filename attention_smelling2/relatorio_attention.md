# Relatório: pipeline `attention_smelling2` (detecção de code smells com LLMs)

Baseado na leitura de todo o código em `master` (commit `9f65310`). Itens marcados com ⚠ são divergências ou bugs que encontrei e que você deve ter em mente ao estudar. São observações de leitura de código, não de execução.

---

## 1. Visão geral

**Objetivo:** medir se LLMs (GPT, Gemini ou modelo local) detectam code smells em Java, e como o desempenho muda conforme a estratégia de prompt.

**Smells avaliados (classificação binária: tem ou não tem o smell):**

| Chave interna | Nível | Coluna alvo | Amostra (positivos + negativos) |
|---|---|---|---|
| `long_method` | método | `is_long_method` | 15 + 10 = 25 |
| `long_parameter_list` | método | `is_long_list` | 13 + 9 = 22 |
| `multifaceted_abstraction` | classe | `is_multi_abstraction` | 77 + 52 = 129 |

**Experimentos (cada um muda só o prompt/entrada):**

| Exp | Estratégia | Entrada do LLM | Saída esperada |
|---|---|---|---|
| EXP1 | Baseline: só cita o nome dos 3 smells | código puro | texto livre ("YES I found bad smells… the bad smells are: 1. …") |
| EXP2 | Definição teórica do smell + instruções estritas | código entre `*** SOURCE CODE: BEGIN/END ***` | JSON `{"classification": "True"/"False"}` |
| EXP3 | EXP2 + métricas estáticas (LOC, CC, NOP / LCOM5, DIT, FANIN…) | código + bloco `*** METRICS ***` | JSON igual ao EXP2 |
| EXP4 | Ajuste de hiperparâmetros (temperature, top_p…) | igual ao EXP3 | JSON |

⚠ **O EXP4 existe em `Experiments.py` (`run_exp4`), mas `main.py` não o chama.** `initialize_experiments_maps` também só cria EXP1 a EXP3. Na prática o pipeline roda 3 experimentos, embora o README diga 4.

---

## 2. Estrutura do repositório

```
main.py                 Orquestrador (CLI, config, backend, etapas, relatórios)
DataPreparation.py      Download do dataset + montagem dos conjuntos balanceados
Experiments.py          run_exp1..run_exp4 + check_nan_values
ExperimentsUtil.py      Prompts, definições, mock, loop de classificação, avaliação, gráficos
UtilitaryFunctions.py   Chaves, download do CSV, cache em disco, retry, call_llm (dispatcher)
llm_backends/           base.py (ABC), openai_llm.py, gemini_llm.py, llm_local.py
configs/                config.yaml (padrão), local_config.yaml, smoke.yaml
scripts/                setup_env.* e run_experiment.* (.sh e .bat)
tests/                  test_smoke.py (CI) e integration/test_call_openai_api.py
exp1_data … exp4_data/  CSVs de checkpoint/cache de cada experimento
results/<run_id>/       train.log, run_config.yaml, metrics.json, summary_table.csv
DATA.md / README.md     Documentação (parcialmente desatualizada, ver §9)
.github/workflows/ci.yml  CI: instala dependências e roda `pytest tests/test_smoke.py`
```

---

## 3. Fluxo do pipeline (`main.py`)

```
CLI (--config, --seed, --run_id)
   │
   ├─ load_config(yaml) ── is_mock = smoke:true OU env MOCK_OPENAI=true
   ├─ escolhe backend (llm.backend: openai | gemini | local)
   ├─ cria results/<run_id|default_run>/ + logging (train.log) + run_config.yaml
   ├─ set_seeds (random + PYTHONHASHSEED)
   │
   ├─ STEP 1  prepare_data(download_url, is_mock)
   │            baixa CSV mestre (Google Drive) → separa métodos/classes
   │            → monta 3 DataFrames de ground truth
   ├─ STEP 2  initialize_experiments_maps → cópias por experimento + colunas llm_*
   │            check_nan_values
   ├─ STEP 3  run_exp1 → run_exp2 → run_exp3   (cada um: LLM → cache CSV → métricas)
   ├─ STEP 4  (só se não-mock) tabela resumo, gráficos, melhores resultados
   └─ salva metrics.json (seed, resultados por exp/smell, tempo total)
```

Passos de cada `run_expN`:
1. Pega o mapa do experimento (`{smell: DataFrame}`).
2. EXP1/EXP2 chamam `removing_metric_cols` para tirar colunas de métricas. EXP3 mantém.
3. `process_llm_classification` percorre cada linha, monta o prompt e chama o LLM.
4. O decorator `@load_and_save_on_disk("expN_data", mapa)` carrega os CSVs existentes antes de rodar e salva todos depois. Assim a execução é retomável.
5. `exp_results` calcula as métricas contra o ground truth (só fora do mock).

### Loop de classificação (`ExperimentsUtil.process_llm_classification`)
- O **system prompt** vem de `gen_context(exp, smell)`. O **user message** é o código, mais métricas no EXP3.
- Pula linhas já classificadas sem erro, o que permite retomar de onde parou.
- `exp_request_llm_classification` chama `call_llm` (ou o mock). Depois normaliza 3 formatos de resposta (`choices`, `output_text`, `output[]`) e faz `json.loads` quando espera JSON.
- Salva por linha: `llm_user_msg`, `llm_full_prompt`, `llm_classification`, `llm_raw_response`, `llm_prompt_messages`, `llm_payload`, `llm_error`.
- Erros viram `llm_classification="ERROR"` e `llm_error=<msg>`.
- Dorme **4,2 s por linha** (rate limit) e grava checkpoint no CSV **a cada linha**.
- A função inteira está sob `@retry_until_true(max_retries=5)`. Ela roda de novo se ainda houver `NaN` em `llm_classification`.

### Pós-processamento do EXP1
A resposta é texto livre. `llm_classification` vira `True` se o texto contém o nome formatado do smell (`"Long Method"`, `"Multifaceted Abstraction"`, `"Long Parameter List"`, sem diferenciar maiúsculas). Isso é uma heurística de substring.

### Avaliação
- `y_true` e `y_pred` viram booleanos por `str(x).upper()=='TRUE'`.
- Métricas: accuracy, F1 (`average='weighted'`) e ROC AUC.
- ⚠ O AUC é calculado sobre predições binárias, não sobre probabilidades. Na prática equivale à *balanced accuracy*.
- Cada smell gera matriz de confusão e curva ROC, mais uma linha "ALL" que concatena os 3 smells.
- `transform_results_to_table` gera a tabela pivô (Code Smell × Métrica × EXP). `find_best_results` indica o melhor EXP por métrica. `analyze_errors` extrai os erros, mas não é chamada pelo `main`.

---

## 4. Dados (`DataPreparation.py`)

- **Fonte:** dataset **DACOS** (Zenodo 7570428, MSR 2023), anotado manualmente. O CSV mestre usado tem ~1000 linhas × 31 colunas.
- **Colunas relevantes:** `sample_id`, `source_code`, `is_class`, flags `is_cm`/`is_lp`/`is_ma`, métricas (`*_method`, `*_type`).
- **Montagem (determinística: ordena por `sample_id`):**
  - Métodos (`is_class==0`):
    - Long Method = todos os `is_cm==1` + 10 negativos "limpos" (sem cm, lp nem ma).
    - Long Parameter List = todos os `is_lp==1` + 9 negativos limpos **disjuntos** dos do Long Method.
  - Classes (`is_class==1`):
    - Multifaceted Abstraction = 77 `is_ma==1` + 52 `is_ma==0`.
- Renomeia `source_code` para `method_source` (métodos) ou `class_source_code` (classes) e converte as flags para `True/False`.
- Mantém só as métricas escolhidas: `LOC/CC/NOP_method` e `LCOM5/DIT/FANIN/FANOUT/NOM/WMC/LOC_type`.
- Termina com asserts de sanidade nos tamanhos (25, 22, 129).
- **Modo smoke** (`prepare_data_smoke`): sem asserts, usa só `smoke_size=5` linhas por smell.
- `load_csv_from_google_drive` converte links `/d/<id>/view` em `uc?id=<id>&export=download` e lê com `pd.read_csv`. Se o link não for do Drive, tenta ler como caminho local.

### 4.1 Formato da entrada: o CSV mestre

- **Formato:** um único arquivo **CSV** ("MasterDataset"), baixado do Google Drive a cada execução (`data.download_url` do YAML). Ele **não fica salvo no repositório**. O `raw_path: data/raw/MasterDataset.csv` do config é só uma sugestão e nenhum código o usa.
- **Tamanho:** 1000 linhas × 31 colunas (registrado em `results/default_run/train.log`). Cada linha é **uma amostra**: ou um método ou uma classe Java, com o código-fonte e métricas estáticas.
- **Colunas que o código atual lê** (as demais são ignoradas):

| Coluna | Tipo | Uso |
|---|---|---|
| `sample_id` | int | Ordenação estável (garante amostragem determinística) e exclusão de negativos já usados |
| `is_class` | 0/1 | 0 = método, 1 = classe. Separa os dois grupos |
| `source_code` | texto | Código Java, que vira o prompt |
| `is_cm` | 0/1 | Ground truth de Long Method (só linhas de método) |
| `is_lp` | 0/1 | Ground truth de Long Parameter List (só linhas de método) |
| `is_ma` | 0/1 | Ground truth de Multifaceted Abstraction (só linhas de classe) |
| `LOC_method`, `CC_method`, `NOP_method` | numérico | Métricas de **método** (usadas no EXP3) |
| `LCOM5_type`, `DIT_type`, `FANIN_type`, `FANOUT_type`, `NOM_type`, `WMC_type`, `LOC_type` | numérico | Métricas de **classe** (usadas no EXP3) |

⚠ **Não consegui inspecionar o CSV mestre atual** (ele está no Drive). A tabela acima é deduzida do código. Os CSVs legados de `exp4_data/` têm 31 colunas originais, mas com nomes diferentes. Exemplos: `isim`, `islp`, `isma`, `is_complex_method`, `fanin`, `class_loc`, `method_loc`, `method_name`, `type_name`, `smells`, `has_smell`, `annotation_id`. Isso mostra que o dataset mestre mudou de schema ao longo do projeto. Para confirmar o schema atual, rode `pd.read_csv(<url>).columns`.

### 4.2 Conjuntos de ground truth (saída de `prepare_data`)

`prepare_data` devolve `{"targets": {...}, "ground_truth_data": {...}}`. Cada smell vira um DataFrame **em memória** com poucas colunas (nada é gravado em disco nesta etapa).

| Smell (chave) | Linhas | Colunas |
|---|---|---|
| `long_method` | 25 | `method_source`, `is_long_method`, `LOC_method`, `CC_method`, `NOP_method` |
| `long_parameter_list` | 22 | `method_source`, `is_long_list`, `LOC_method`, `CC_method`, `NOP_method` |
| `multifaceted_abstraction` | 129 | `class_source_code`, `is_multi_abstraction`, `LCOM5_type`, `DIT_type`, `FANIN_type`, `FANOUT_type`, `NOM_type`, `WMC_type`, `LOC_type` |

- As colunas `is_*` são booleanas (`True` = tem o smell, `False` = não tem).
- O mapa `targets` liga a chave do smell à coluna alvo: `long_method→is_long_method`, `long_parameter_list→is_long_list`, `multifaceted_abstraction→is_multi_abstraction`.

### 4.3 Colunas adicionadas pelo pipeline (`initialize_experiments_maps`)

Cada experimento recebe uma **cópia** de cada DataFrame, com 8 colunas novas (todas `None` no início):

| Coluna | Conteúdo depois de processada |
|---|---|
| `llm_user_msg` | Mensagem do usuário enviada ao LLM (código, com delimitadores `*** SOURCE CODE ***` e, no EXP3, o bloco `*** METRICS ***`) |
| `llm_full_prompt` | `contexto (system prompt) + "\n\n" + llm_user_msg` |
| `llm_classification` | Resultado final: `True`/`False` (ou `"ERROR"` se a chamada falhou) |
| `llm_raw_response` | Texto bruto devolvido pelo LLM (ou a mensagem de erro) |
| `llm_prompt_messages` | Lista de mensagens enviada, serializada em JSON (string) |
| `llm_payload` | Payload HTTP completo, serializado em JSON (string) |
| `llm_error` | Mensagem de erro (até 500 caracteres) ou vazio |
| `llm_error_type` | Reservada para o tipo do erro. **O código atual nunca a preenche** (fica vazia) |

---

## 5. Backends de LLM (`llm_backends/`)

Interface `LLMBackend` (ABC, só `get_type()`), com 3 implementações:

| Backend | Endpoint | Chave (env var) | Notas |
|---|---|---|---|
| `openai_llm` | `POST /v1/chat/completions` | `AS_OPENAI_API_TOKEN` | JSON mode com `json_schema` estrito (`enum` "True"/"False") |
| `gemini_llm` | `POST …/v1beta/models/<model>:generateContent` | `AS_GEMINI_API_TOKEN` | `system_instruction`, `generationConfig` (temp padrão 0.3, topP 0.9), `responseSchema` |
| `llm_local` | `<url>/v1/responses` (LM Studio etc.) | nenhuma | Envia prompt concatenado; devolve `{"error":…}` se falhar |

`UtilitaryFunctions.call_llm` faz o dispatch por `isinstance`. Todos os backends normalizam a resposta para algo que `exp_request_llm_classification` entende. A env `MOCK_OPENAI=true` faz o backend devolver uma resposta fake (`"NO_SMELL"`) sem rede.

### Modo mock / smoke
- `smoke: true` no YAML ou `MOCK_OPENAI=true` faz `main` usar `mock_call_openai_api` (classificação aleatória "YES/NO/UNKNOWN/…").
- Os experimentos rodam sem cache em disco e sem avaliação.
- Os relatórios finais (STEP 4) são pulados.
- É usado pelo CI para testar a "fumaça" do pipeline.

---

## 6. Configuração (`configs/*.yaml`)

- `config.yaml` (padrão): seed 42, `data.download_url`, `llm.backend: gemini`, `llm.model: gemini-3.1-pro-preview`, `max_output_tokens: 4096`, blocos `hyperparameters` e `hyper_parameters` (antigos).
- `local_config.yaml`: backend `local` (LM Studio num IP interno, modelo `meta-llama-3.1-8b-instruct`).
- `smoke.yaml`: `smoke: true`, seed 123, outro CSV menor.
- A CLI aceita `--config`, `--seed` (sobrescreve o YAML) e `--run_id` (nome da pasta em `results/`; padrão `default_run`).

---

## 7. O que é necessário para rodar

1. **Python 3.10+** (CI usa 3.10) e `pip install -r requirements.txt` (pandas, matplotlib, scikit-learn, requests, PyYAML, pytest). `scripts/setup_env.*` cria o `.venv`.
2. **Internet** para baixar o CSV do Google Drive (a menos que `download_url` aponte para um arquivo local).
3. **Variável de ambiente** conforme o backend:
   - Gemini: `AS_GEMINI_API_TOKEN`
   - OpenAI: `AS_OPENAI_API_TOKEN`
   - Local: servidor LM Studio acessível na `url` do config
4. Execução: `python main.py --config configs/config.yaml --seed 42 --run_id minha_run`, ou `scripts/run_experiment.(sh|bat)`, que também salva snapshot de `pip freeze`, hash do commit e config.
5. Sem GPU local (o processamento pesado é via API).
6. **Custo e tempo:** ~176 linhas × 3 experimentos × ≥4,2 s de espera, mais a latência da API. Conte com muitos minutos a horas.

**Saídas:** `results/<run_id>/{train.log, run_config.yaml, metrics.json, summary_table.csv}`, mais os CSVs em `exp{1,2,3}_data/` com prompt, payload e resposta bruta de cada linha (úteis para auditoria). Os detalhes estão na seção 7.1.

### 7.1 Onde os resultados são salvos e em que formato

Há **dois lugares** de saída: os CSVs por linha (dados brutos) na raiz do projeto e os resumos em `results/<run_id>/`.

#### a) CSVs por amostra: `exp{N}_data/<smell>.csv` (relativo à pasta onde você roda o `main.py`)

- **Caminhos:** `exp1_data/`, `exp2_data/`, `exp3_data/`. Cada pasta tem 3 arquivos, com o nome da chave do smell:
  - `long_method.csv`
  - `long_parameter_list.csv`
  - `multifaceted_abstraction.csv`
- **Quando são gravados:** a cada linha classificada (checkpoint com `checkpoint_interval=1`) e de novo no fim do experimento, via `save_dfs_map_as_csv` (`index=False`). **Não são gravados no modo mock.**
- **Dupla função:** também são o **cache**. Na próxima execução o decorator `load_and_save_on_disk` lê esses CSVs de volta e retoma de onde parou (ver ⚠1 da seção 9).
- **Colunas por experimento:**

| Experimento | Smell | Colunas (nesta ordem lógica) |
|---|---|---|
| EXP1, EXP2 | long_method | `method_source`, `is_long_method` + 8 colunas `llm_*` |
| EXP1, EXP2 | long_parameter_list | `method_source`, `is_long_list` + 8 colunas `llm_*` |
| EXP1, EXP2 | multifaceted_abstraction | `class_source_code`, `is_multi_abstraction` + 8 colunas `llm_*` |
| EXP3 | long_method / long_parameter_list | `method_source`, `is_*`, `LOC_method`, `CC_method`, `NOP_method` + 8 colunas `llm_*` (13 no total) |
| EXP3 | multifaceted_abstraction | `class_source_code`, `is_multi_abstraction`, as 7 métricas `*_type` + 8 colunas `llm_*` (17 no total) |

  As 8 colunas `llm_*` são as da seção 4.3. As colunas de métricas **são removidas no EXP1 e EXP2** por `removing_metric_cols` e mantidas no EXP3.
- **Particularidades:**
  - ⚠ Em EXP1/EXP2 a **ordem das colunas é arbitrária**, porque `removing_metric_cols` usa um `set`. Por isso o `exp1_data/long_method.csv` commitado tem `llm_raw_response` antes de `method_source`. Acesse sempre por nome.
  - O EXP1 ganha uma coluna extra, `raw_llm_response`, que duplica `llm_classification` **antes** da conversão para booleano. O texto livre original do LLM fica nela. Em `llm_raw_response` fica o texto cru do backend.
  - `llm_classification` guarda `True`/`False` ou `ERROR`. Ao reler o CSV, os valores voltam como texto ou booleano, e a avaliação normaliza com `str(x).upper()=='TRUE'`.
  - `llm_prompt_messages` e `llm_payload` são strings JSON (uma por linha), úteis para auditar exatamente o que foi enviado.
  - O ground truth (`is_*`) acompanha cada linha, então o CSV é autossuficiente para recalcular métricas ou analisar erros.

#### b) Resumos da execução: `results/<run_id>/`

`<run_id>` é o valor de `--run_id`. Sem ele, usa `default_run`. Os scripts `run_experiment.sh/.bat` passam um timestamp (ex.: `20260116T055041Z`).

| Arquivo | Gerado por | Conteúdo e colunas |
|---|---|---|
| `train.log` | `setup_logging` | Log com formato `data hora \| nível \| mensagem`. Também aparece no terminal. É **anexado** (modo append), então execuções repetidas com o mesmo `run_id` acumulam no mesmo arquivo |
| `run_config.yaml` | `save_config_snapshot` | Cópia do YAML usado (já com o `seed` sobrescrito pela CLI, se for o caso) |
| `metrics.json` | `save_metrics` | Ver abaixo |
| `summary_table.csv` | `transform_results_to_table` | Ver abaixo. **Não é gerado no modo mock** |

**`metrics.json`:**
```json
{
  "seed": 42, "num_experiments": 3, "is_mock": false,
  "results": {
    "EXP1": {
      "LONG METHOD":              {"accuracy": 0.9, "f1_score": 0.89, "auc_score": 0.9},
      "LONG PARAMETER LIST":      {...},
      "MULTIFACETED ABSTRACTION": {...},
      "ALL":                      {...}
    },
    "EXP2": {...}, "EXP3": {...}
  },
  "total_time_seconds": 63.12
}
```
Em cada experimento há 4 linhas: os 3 smells e `ALL`. As métricas são `accuracy`, `f1_score` (média ponderada) e `auc_score`. No modo mock, `results` vem vazio (as avaliações são puladas).

**`summary_table.csv`:** tabela pivô, **1 linha por (smell, métrica)** e 1 coluna por experimento.

| Coluna | Valores |
|---|---|
| `Code Smell` | `All`, `Long Method`, `Long Parameter List`, `Multifaceted Abstraction` |
| `Metric` | `AUC`, `Accuracy`, `F1-Score` |
| `EXP1`, `EXP2`, `EXP3` | Valor da métrica (float) |

São 12 linhas de dados. `EXP4` só aparece se o `main` passar a executá-lo.

#### c) Arquivos extras, só se você usar `scripts/run_experiment.sh|.bat`
Salvos em `results/<timestamp>/`: `requirements_snapshot.txt` (`pip freeze`), `commit_hash.txt`, `config_snapshot.yaml` e `execution.log` (stdout/stderr completo).

⚠ O `.bat` tenta mover um `summary_table.csv` da raiz e um `results\run_config.yaml`, mas o `main.py` grava ambos em `results/<run_id>/`. Esses `move` não encontram nada. No `.sh`, o `exit ${PIPESTATUS[0]}` encerra o script antes das mensagens finais.

#### d) O que **não** é salvo
- Os **gráficos** (matrizes de confusão, curvas ROC e a evolução das métricas) só aparecem com `plt.show()`. Não há `savefig`.
- O resultado de `find_best_results` só vai para o log.
- `analyze_errors` não é chamada, então não há CSV de erros.

---

## 8. Testes e CI

- `tests/test_smoke.py`: roda `main.py --config configs/smoke.yaml` via `subprocess` e checa returncode, existência de `train.log`/`metrics.json` e `seed==123`.
- `tests/integration/test_call_openai_api.py`: chamada real à OpenAI, marcada `integration`, exige token.
- `ci.yml`: roda só o smoke test.

---

## 9. Pontos de atenção (bugs e inconsistências encontrados)

**Crítico ou provável quebra de execução**
1. ⚠ **Cache contamina execução nova.** `load_and_save_on_disk` carrega qualquer CSV de `exp{N}_data/` e **substitui** os DataFrames recém-montados. Os CSVs commitados têm só 10 linhas por smell, então uma execução "limpa" reaproveita esses dados antigos em vez das 25/22/129 amostras. Para rodar do zero, mova ou apague `exp{1,2,3}_data/`.
2. ⚠ **Backend OpenAI aparenta estar quebrado após as refatorações:**
   - `call_llm` passa `max_completions_tokens=`, mas `openai_llm.call` espera `max_output_tokens`, o que gera `TypeError`.
   - O payload usa a chave `max_completions_tokens` (o nome correto da API é `max_completion_tokens`).
   - Com `response_as_json=False` (EXP1), `response_json` é um `requests.Response` e a atribuição `normalized_response["_debug_prompt"]=…` falha.
   - `temperature/top_p/logprobs/reasoning_effort/penalties` são aceitos, mas **nunca entram no payload** da OpenAI.
   - Isso é coerente com o `results/default_run`, em que EXP2 e EXP3 estão com todas as linhas em `ERROR`. O backend Gemini parece ser o caminho funcional hoje.
3. ⚠ **Modo mock provavelmente falha:** `main.py` faz `openai_llm("")`, mas o construtor exige `model`. Isso daria `TypeError`, e o smoke test do CI deve quebrar. Além disso, o smoke ainda baixa um CSV do Drive.
4. ⚠ **Chave do Gemini na URL** (`?key=…`), e a URL é impressa em caso de erro HTTP. Isso pode vazar a chave em logs.

**Lógica e resultados**
5. ⚠ **Linha "ALL" da avaliação provavelmente incorreta** (`exp_results`):
   - O rename usa `'is_' + code_smell_name`, mas só `is_long_method` coincide. As colunas reais são `is_long_list` e `is_multi_abstraction`, então o rename falha para 2 dos 3 smells.
   - Os nomes `y_true`/`y_pred` estão trocados (`llm_classification` vira `y_true`).
   - Isso explica, em `metrics.json`, EXP2 "ALL" com accuracy 0,83 enquanto cada smell tem 0,5.
6. ⚠ **429/503:** o código imprime "retrying" e dá `continue`, mas isso avança para a **próxima linha** (a linha fica sem classificação até o `retry_until_true` repetir tudo). O comentário diz "tenta o MESMO registro".
7. ⚠ Linhas com `ERROR` têm `llm_user_msg` preenchido, então `pending_count` as conta como processadas. Se **todas** as linhas de um smell falharem, uma reexecução diz "already processed, skipping" e não tenta de novo.
8. ⚠ **Validade conceitual:** no DACOS a flag `cm` costuma ser *Complex Method*. O projeto a trata como **Long Method** (e os CSVs legados do EXP4 se chamam `complex_method`). Vale confirmar o mapeamento das colunas no dataset.
9. EXP1 usa substring (`contains`). Uma resposta que cita o nome do smell em frase negativa conta como `True`.
10. `plt.show()` em todas as funções de gráfico: bloqueia em ambiente interativo e não salva as figuras em disco.
11. `main.py` configura o `logging` **depois** de criar o backend, então os `logging.info` dessa parte se perdem.
12. Em `exp_results` do "ALL" e na tabela, o conjunto é desbalanceado entre smells (129 de classe contra 25 e 22 de método), o que pesa na métrica agregada.

**Documentação e reprodutibilidade**
13. README desatualizado: fala em GPT-4o, 4 experimentos, link no `main.py` e só `AS_OPENAI_API_TOKEN`. Não menciona Gemini nem `AS_GEMINI_API_TOKEN`.
14. Três URLs de dataset diferentes: `DATA.md`, `config.yaml` e `smoke.yaml`.
15. `exp4_data/` é legado: 700/700/300 linhas, 35 colunas, nomes antigos (`complex_method`, `long_list`, `multi_abstraction`), schema diferente. Não é gerado pelo código atual.
16. `results/default_run` é de uma execução antiga (16/01/2026, gpt-5.4, 10 amostras por smell) e não reflete o código atual.
17. Seeds: só `random` e `PYTHONHASHSEED` são fixados. Não há aleatoriedade na amostragem (é determinística), mas as respostas do LLM não são determinísticas.
18. Código morto ou duplicado: `call_openai_api` (deprecated, com `lru_cache`), `estimate_number_of_tokens` e `run_if_condition` não usados, `METHOD_METRICS`/`CLASS_METRICS` duplicados em dois módulos, `llm_user_msg`, `raw_llm_response` e `llm_raw_response` redundantes.
19. A marca `integration` do pytest não está registrada (não há `pytest.ini`).

---

## 10. Sugestão de roteiro de estudo

1. `main.py` (fluxo geral) → `DataPreparation.py` (como os dados nascem).
2. `ExperimentsUtil.py`: `gen_exp*_context` (os prompts são o coração do estudo) → `process_llm_classification` → `exp_request_llm_classification`.
3. `llm_backends/gemini_llm.py` (backend atual) comparando com `openai_llm.py`.
4. `Experiments.py` (como cada EXP combina as peças) e a seção de avaliação de `ExperimentsUtil.py`.
5. Por último, abra um CSV de `exp1_data/` para ver o ciclo prompt → payload → resposta bruta → classificação.
