import argparse
import yaml
import os
import random
import logging
import json
import time
# import numpy as np # Descomente se usar numpy explicitamente
from DataPreparation import prepare_data
from ExperimentsUtil import (
    initialize_experiments_maps,
    transform_results_to_table,
    plot_metrics_for_code_smell,
    find_best_results,
    LONG_METHOD_KEY,
    LONG_LIST_KEY,
    MULTI_ABSTRACTION_KEY
)
from llm_backends import LLMBackend, llm_local, openai_llm, gemini_llm
from Experiments import run_exp1, run_exp2, run_exp3, run_exp4, check_nan_values

import sys
sys.stdout.reconfigure(encoding='utf-8')

def load_config(config_path):
    """Carrega o arquivo YAML de configuração."""
    with open(config_path, 'r') as file:
        return yaml.safe_load(file)

def set_seeds(seed):
    """Define sementes para reprodutibilidade."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    # np.random.seed(seed) # Se estiver usando numpy
    print(f"Seed global definida para: {seed}")

def save_config_snapshot(config, output_dir="results"):
    """Salva uma cópia da configuração usada para garantir reprodutibilidade."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_path = os.path.join(output_dir, "run_config.yaml")
    with open(output_path, 'w') as file:
        yaml.dump(config, file)
    print(f"Configuração salva em: {output_path}")

def setup_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)

    log_path = os.path.join(output_dir, "train.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler()  # continua mostrando no terminal
        ]
    )

    logging.info("Logging inicializado")

def save_metrics(metrics, output_dir):
    path = os.path.join(output_dir, "metrics.json")
    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)

def serialize_results_data_map(results_data_map):
    """
    Converte results_data_map (dict[str, DataFrame]) para estrutura JSON.
    """
    serialized = {}

    for exp_name, df in results_data_map.items():
        serialized[exp_name] = df.to_dict(orient="index")

    return serialized

def main():

    # 1. Parse de Argumentos via Linha de Comando
    parser = argparse.ArgumentParser(
        description="Executar experimentos de detecção de Code Smells."
    )

    parser.add_argument(
        '--config',
        type=str,
        default='configs/config.yaml',
        help='Caminho para o arquivo de configuração YAML.'
    )

    parser.add_argument(
        '--seed',
        type=int,
        help='Sobrescrever o seed aleatório definido no config.'
    )

    parser.add_argument(
        '--run_id',
        type=str,
        required=False,
        help='Identificador único da execução'
    )

    args = parser.parse_args()

    config = load_config(args.config)

    is_mock = (
    config.get("smoke", False)
    or os.getenv("MOCK_OPENAI", "false").lower() == "true"
    )
        
    os.environ["PYTHONIOENCODING"] = "utf-8"
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    if not is_mock:
        llm_cfg = config.get("llm", {})
        llm_type = llm_cfg.get("backend", "openai")

        if llm_type == "local":
            lm_url = llm_cfg["url"]
            model = llm_cfg["model"]
            llm_backend = llm_local(lm_url, model)
            logging.info(f"Using LOCAL LLM at {lm_url} | model={model}")

        elif llm_type == "openai":    
            model = llm_cfg.get("model", "gpt-5.2")
            api_key = os.getenv("AS_OPENAI_API_TOKEN")
            if not api_key:
                raise RuntimeError("AS_OPENAI_API_TOKEN not set")
            llm_backend = openai_llm(api_key, model=model)
            logging.info(f"Using OPENAI LLM | model={model}")

        elif llm_type == "gemini":
            model = llm_cfg.get("model", "gemini-1.5-pro")
            api_key = os.getenv("AS_GEMINI_API_TOKEN")
            if not api_key:
                raise RuntimeError("AS_GEMINI_API_TOKEN not set")
            llm_backend = gemini_llm(api_key, model=model)
            logging.info(f"Using GEMINI LLM | model={model}")

        else:
            raise ValueError(f"Invalid llm.backend: {llm_type}")
        
    else:
        # In smoke mode, default to OpenAI mock
        llm_backend = openai_llm("")
        logging.info("Using OpenAI LLM backend in MOCK mode")

    start_time = time.time()


    # 2. Diretório de saída e logging
    output_dir = os.path.join("results", args.run_id if args.run_id else "default_run")
    setup_logging(output_dir)

    # 3. Carregar Configurações
    if not os.path.exists(args.config):
        logging.error(f"Arquivo de configuracao nao encontrado em {args.config}")
        return


    # Sobrescreve seed se passado via CLI
    if args.seed is not None:
        config['seed'] = args.seed

    # 4. Setup Inicial
    set_seeds(config['seed'])
    save_config_snapshot(config, output_dir)

    # 5. Detectar modo smoke
    download_url = config['data']['download_url']

    logging.info("Run ID: %s", args.run_id)
    logging.info("Seed utilizada: %s", config["seed"])
    logging.info("Arquivo de configuracao: %s", args.config)
    logging.info("Modo smoke: %s", is_mock)

    # 6. Preparação dos Dados
    print("\n" + "#" * 60)
    print("📊 STEP 1: DATA LOADING AND PREPARATION")
    print("#" * 60)
    logging.info("\n>>> STEP 1: CARREGAMENTO E PREPARACAO DE DADOS")
    prepared_data = prepare_data(download_url, is_mock)

    if prepared_data is None:
        logging.error("Não foi possível carregar os dados.")
        return

    ground_truth_data = prepared_data["ground_truth_data"]
    targets_map = prepared_data["targets"]

    # 7. Inicialização das estruturas
    print("\n" + "#" * 60)
    print("🔧 STEP 2: INITIALIZING DATA STRUCTURES")
    print("#" * 60)
    
    logging.info("\n>>> STEP 2: INICIALIZACAO DAS ESTRUTURAS")
    
    experiments_data_map, results_data_map = initialize_experiments_maps(
        ground_truth_data
    )

    metrics = {
        "seed": config["seed"],
        "num_experiments": len(results_data_map),
        "is_mock": is_mock
    }

    check_nan_values(experiments_data_map)

    # 8. Execução dos Experimentos
    print("\n" + "#" * 60)
    print("🚀 STEP 3: RUNNING EXPERIMENTS")
    print("#" * 60)
    
    logging.info("\n>>> STEP 3: EXECUCAO DOS EXPERIMENTOS")
    
    if not is_mock:
        run_exp1(experiments_data_map, results_data_map, targets_map, llm_backend)
        run_exp2(experiments_data_map, results_data_map, targets_map, llm_backend)
        run_exp3(experiments_data_map, results_data_map, targets_map, llm_backend)
    
    else:
        run_exp1(experiments_data_map, results_data_map, targets_map, llm_backend, use_mock=True)
        run_exp2(experiments_data_map, results_data_map, targets_map, llm_backend, use_mock=True)
        run_exp3(experiments_data_map, results_data_map, targets_map, llm_backend, use_mock=True)

    # 9. Geração de Relatórios Finais
    if not is_mock:
        print("\n" + "#" * 60)
        print("📈 STEP 4: GENERATING FINAL REPORTS")
        print("#" * 60)
        logging.info("\n>>> STEP 4: GERACAO DE RELATORIOS FINAIS")

        summary_table = transform_results_to_table(results_data_map)
        logging.info("\n--- Tabela Resumo ---")
        logging.info(summary_table)

        summary_csv_path = os.path.join(output_dir, "summary_table.csv")
        summary_table.to_csv(summary_csv_path)

        # Gráficos
        cm_fmt = LONG_METHOD_KEY.replace("_", " ").title()
        ll_fmt = LONG_LIST_KEY.replace("_", " ").title()
        ma_fmt = MULTI_ABSTRACTION_KEY.replace("_", " ").title()

        plot_metrics_for_code_smell(summary_table, 'All')
        plot_metrics_for_code_smell(summary_table, cm_fmt)
        plot_metrics_for_code_smell(summary_table, ll_fmt)
        plot_metrics_for_code_smell(summary_table, ma_fmt)

        best_results_df = find_best_results(summary_table)
        logging.info("\n--- Melhores Resultados por Metrica ---")
        logging.info(best_results_df)

    # 10. Métricas de execução
    metrics["results"] = serialize_results_data_map(results_data_map)
    total_time = time.time() - start_time
    metrics["total_time_seconds"] = round(total_time, 2)

    save_metrics(metrics, output_dir)
    
    print("\n" + "#" * 60)
    print("🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
    print(f"⏱️  Total execution time: {total_time:.2f} seconds ({total_time/60:.2f} minutes)")
    print(f"💾 Results saved to: {output_dir}")
    print("#" * 60 + "\n")


if __name__ == "__main__":
    main()