from UtilitaryFunctions import load_and_save_on_disk
from llm_backends import LLMBackend
from ExperimentsUtil import (
    LONG_METHOD_KEY, MULTI_ABSTRACTION_KEY, LONG_LIST_KEY,
    removing_metric_cols, process_llm_classification,
    exp_results, print_random_llm_info
)
import logging


def run_exp1(experiments_data_map, results_data_map, targets_map, llm_backend: LLMBackend, use_mock: bool = False):
    """
    Experiment 1 (EXP1): Baseline Performance with Mention-Based Prompts.
    """
    logging.info("[EXP1] Inicio do experimento")

    exp1_map = experiments_data_map["EXP1"]

    def execute_exp1_pipeline():
        logging.info("[EXP1] Preparacao dos dados")
        removing_metric_cols(exp1_map, "EXP1")

        logging.info("[EXP1] Execucao do modelo LLM")
        process_llm_classification(
            "EXP1",
            llm_backend,
            exp1_map,
            llm_response_as_json=False,
            use_mock=use_mock,
            checkpoint_dir="exp1_data",
            checkpoint_interval=1
        )

        logging.info("[EXP1] Pos-processamento das saidas")
        for _, df in exp1_map.items():
            if 'raw_llm_response' not in df.columns:
                df['raw_llm_response'] = df['llm_classification']

        for code_smell_name, df in exp1_map.items():
            if df["llm_classification"].dtype == 'object':
                formatted_name = code_smell_name.replace("_", " ").title()
                df["llm_classification"] = (
                    df["llm_classification"]
                    .str.contains(formatted_name, case=False, na=False)
                    .astype(bool)
                )

    if use_mock:
        execute_exp1_pipeline()
    else:
        @load_and_save_on_disk("exp1_data", exp1_map)
        def execute_with_cache():
            execute_exp1_pipeline()
        execute_with_cache()

    if not use_mock:
        logging.info("[EXP1] Avaliacao dos resultados")
        exp_results("EXP1", experiments_data_map, results_data_map, targets_map)

    print("\n" + "=" * 60)
    print("✅ EXPERIMENT 1 (EXP1) COMPLETED")
    print("=" * 60 + "\n")
    logging.info("[EXP1] Fim do experimento")


def run_exp2(experiments_data_map, results_data_map, targets_map, llm_backend: LLMBackend, use_mock: bool = False):
    """
    Experiment 2 (EXP2): Performance Improvement with Specialized Prompts.
    Objective: Investigate the impact of explicitly describing code smells in prompts.
    """
    print("\n" + "=" * 60)
    print("🧪 EXPERIMENT 2 (EXP2): Specialized Prompts")
    print("=" * 60 + "\n")
    logging.info("[EXP2] Inicio do experimento")

    exp2_map = experiments_data_map["EXP2"]

    def execute_exp2_pipeline():
        logging.info("[EXP2] Preparacao dos dados")
        # 1. Update cols (removing metrics)
        removing_metric_cols(exp2_map, "EXP2")

        logging.info("[EXP2] Execucao do modelo LLM")
        # 2. Process LLM Data
        process_llm_classification(
            "EXP2",
            llm_backend,
            exp2_map,
            use_mock=use_mock,
            checkpoint_dir="exp2_data",
            checkpoint_interval=1
        )

        logging.info("[EXP2] Pos-processamento das saidas")

    if use_mock:
        execute_exp2_pipeline()
    else:
        @load_and_save_on_disk("exp2_data", exp2_map)
        def execute_with_cache():
            execute_exp2_pipeline()

        execute_with_cache()
    logging.info("[EXP2] Pipeline executado; exibindo infos aleatorias do LLM")
    print_random_llm_info(exp2_map)
    if not use_mock:
        logging.info("[EXP2] Avaliacao dos resultados")
        exp_results("EXP2", experiments_data_map, results_data_map, targets_map)

    logging.info("[EXP2] Fim do experimento")


def run_exp3(experiments_data_map, results_data_map, targets_map, llm_backend: LLMBackend, use_mock: bool = False):
    """
    Experiment 3 (EXP3): Effect of Incorporating Code Metrics.
    Objective: Analyze whether integrating quantitative code metrics enhances accuracy.
    """
    print("\n" + "=" * 40)
    print("EXECUTANDO EXPERIMENTO 3 (EXP3)")
    print("=" * 40 + "\n")
    logging.info("[EXP3] Inicio do experimento")

    exp3_map = experiments_data_map["EXP3"]

    # Debug: Check columns just to be sure
    if LONG_METHOD_KEY in exp3_map:
        print(f"Columns in Long Method (EXP3): {exp3_map[LONG_METHOD_KEY].columns}")

    def execute_exp3_pipeline():
        logging.info("[EXP3] Preparacao dos dados")
        # Process LLM Data (include_metrics=True)
        logging.info("[EXP3] Execucao do modelo LLM com metricas")
        process_llm_classification(
            "EXP3",
            llm_backend,
            exp3_map,
            include_metrics=True,
            use_mock=use_mock,
            checkpoint_dir="exp3_data",
            checkpoint_interval=1
        )

        logging.info("[EXP3] Pos-processamento das saidas")

    if use_mock:
        execute_exp3_pipeline()
    else:
        @load_and_save_on_disk("exp3_data", exp3_map)
        def execute_with_cache():
            execute_exp3_pipeline()

        execute_with_cache()

    print_random_llm_info(exp3_map)
    if not use_mock:
        logging.info("[EXP3] Avaliacao dos resultados")
        exp_results("EXP3", experiments_data_map, results_data_map, targets_map)

    logging.info("[EXP3] Fim do experimento")


def run_exp4(experiments_data_map, results_data_map, targets_map, llm_backend: LLMBackend, config, use_mock: bool = False):
    """
    Experiment 4 (EXP4): Impact of Hyperparameter Tuning.
    Objective: Assess the effect of fine-tuning GPT-4o’s hyperparameters.
    Values: Loads from config file (temperature, top_p, logprobs, reasoning_effort).
    """
    print("\n" + "=" * 40)
    print("EXECUTANDO EXPERIMENTO 4 (EXP4)")
    print("=" * 40 + "\n")
    logging.info("[EXP4] Inicio do experimento")

    # Extraindo hiperparâmetros do arquivo de configuração
    params = config.get('hyperparameters', {})
    TEMPERATURE = params.get('temperature', 0.3) # default fallback
    FREQUENCY_PENALTY = params.get('frequency_penalty', 0.0)
    PRESENCE_PENALTY = params.get('presence_penalty', 0.0)
    TOP_P = params.get('top_p', 0.9)
    LOGPROBS = params.get('logprobs', True)
    EFFORT = params.get('reasoning_effort', 'None')

    
    print(f"Using Hyperparameters: Temp={TEMPERATURE}, TopP={TOP_P}, Logprobs={LOGPROBS}, Reasoning_Effort={EFFORT}")
    logging.info(f"[EXP4] Hiperparametros utilizados: Temp={TEMPERATURE}, TopP={TOP_P}, Logprobs={LOGPROBS}, Reasoning_Effort={EFFORT}")

    exp4_map = experiments_data_map["EXP4"]

    def execute_exp4_pipeline():
        logging.info("[EXP4] Preparacao dos dados")
        # Process LLM Data with custom params loaded from config
        logging.info("[EXP4] Execucao do modelo LLM com hiperparametros customizados")
        process_llm_classification(
            "EXP4",
            llm_backend,
            exp4_map,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            logprobs=LOGPROBS,
            frequency_penalty=FREQUENCY_PENALTY,
            presence_penalty=PRESENCE_PENALTY,
            reasoning_effort=EFFORT,

            use_mock=use_mock,
            checkpoint_dir="exp4_data",
            checkpoint_interval=1
        )

        logging.info("[EXP4] Pos-processamento das saidas")

    if use_mock:
        execute_exp4_pipeline()
    else:
        @load_and_save_on_disk("exp4_data", exp4_map)
        def execute_with_cache():
            execute_exp4_pipeline()

        execute_with_cache()

    logging.info("[EXP4] Pipeline executado; exibindo infos aleatorias do LLM")
    print_random_llm_info(exp4_map)
    if not use_mock:
        logging.info("[EXP4] Avaliacao dos resultados")
        exp_results("EXP4", experiments_data_map, results_data_map, targets_map)

    logging.info("[EXP4] Fim do experimento")


def check_nan_values(experiments_data_map):
    """
    Utility to check for NaN values at the end of execution.
    """
    print("\nChecking NaN values across all experiments...")
    for exp_key, exp_map in experiments_data_map.items():
        print(f"Processing {exp_key}...")
        for code_smell_name, df in exp_map.items():
            nan_count = df['llm_classification'].isna().sum()
            print(f"  {code_smell_name}: Number of NaN values in 'llm_classification': {nan_count}")
        print("\n")

