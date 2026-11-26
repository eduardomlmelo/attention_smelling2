from UtilitaryFunctions import (
    LONG_METHOD_KEY,
    MULTI_ABSTRACTION_KEY,
    LONG_LIST_KEY,
    load_csv_from_google_drive
)
import logging

import pandas as pd

METHOD_METRICS = ['LOC_method', 'CC_method', 'NOP_method']  # exemplo, substitua pelos nomes reais

# Métricas de classe
CLASS_METRICS = ['LCOM5_type', 'DIT_type', 'FANIN_type', 'FANOUT_type', 'NOM_type','WMC_type','LOC_type']  # exemplo, substitua pelos nomes reais

def prepare_data(csv_path, smoke: bool = False, smoke_size: int = 5):
    print("--- Iniciando a Preparação de Dados ---")
    if smoke:
        return prepare_data_smoke(csv_path, smoke_size)
    TARGETS_MAP = {
        LONG_METHOD_KEY: 'is_long_method',
        LONG_LIST_KEY: 'is_long_list',
        MULTI_ABSTRACTION_KEY: 'is_multi_abstraction'
    }

    GROUND_TRUTH_DATA_MAP = {}

    master_df = load_csv_from_google_drive(csv_path)
    print(f"Dataset mestre carregado. Forma: {master_df.shape}")

    # ==============================
    # MÉTODOS (ordenado e estável)
    # ==============================
    df_methods = master_df[master_df.is_class == 0].copy()
    df_methods = df_methods.sort_values("sample_id").reset_index(drop=True)

    # ==============================
    # CLASSES (ordenado e estável)
    # ==============================
    df_classes = master_df[master_df.is_class == 1].copy()
    df_classes = df_classes.sort_values("sample_id").reset_index(drop=True)

    # ==========================================================
    # LONG METHOD (15 + 10)
    # ==========================================================

    clean_neg_pool = df_methods[
        (df_methods.is_cm == 0) &
        (df_methods.is_lp == 0) &
        (df_methods.is_ma == 0)
    ].copy()
    
    cm_pos = df_methods[df_methods.is_cm == 1]
    cm_neg = clean_neg_pool.iloc[:10]

    cm_df = pd.concat([cm_pos, cm_neg], ignore_index=True)

    cm_df = cm_df[['source_code', 'is_cm'] + METHOD_METRICS]
    cm_df = cm_df.rename(columns={
        'source_code': 'method_source',
        'is_cm': TARGETS_MAP[LONG_METHOD_KEY]
    })
    cm_df[TARGETS_MAP[LONG_METHOD_KEY]] = cm_df[TARGETS_MAP[LONG_METHOD_KEY]].map({1: True, 0: False})

    GROUND_TRUTH_DATA_MAP[LONG_METHOD_KEY] = cm_df
    print(f"{LONG_METHOD_KEY}: {cm_df.shape}")

    # ==========================================================
    # LONG PARAMETER LIST (13 + 9) — negativos distintos
    # ==========================================================
    lp_pos = df_methods[df_methods.is_lp == 1]

    lp_neg_pool = clean_neg_pool[
        ~clean_neg_pool.sample_id.isin(cm_neg.sample_id)
    ]

    lp_neg = lp_neg_pool.iloc[:9]

    lp_df = pd.concat([lp_pos, lp_neg], ignore_index=True)

    lp_df = lp_df[['source_code', 'is_lp'] + METHOD_METRICS]
    lp_df = lp_df.rename(columns={
        'source_code': 'method_source',
        'is_lp': TARGETS_MAP[LONG_LIST_KEY]
    })
    lp_df[TARGETS_MAP[LONG_LIST_KEY]] = lp_df[TARGETS_MAP[LONG_LIST_KEY]].map({1: True, 0: False})

    GROUND_TRUTH_DATA_MAP[LONG_LIST_KEY] = lp_df
    print(f"{LONG_LIST_KEY}: {lp_df.shape}")

    # ==========================================================
    # MULTI ABSTRACTION (387 + 258)
    # ==========================================================
    ma_pos = df_classes[df_classes.is_ma == 1].head(77)
    ma_neg = df_classes[df_classes.is_ma == 0].head(52)

    ma_df = pd.concat([ma_pos, ma_neg], ignore_index=True)

    ma_df = ma_df[['source_code', 'is_ma'] + CLASS_METRICS]
    ma_df = ma_df.rename(columns={
        'source_code': 'class_source_code',
        'is_ma': TARGETS_MAP[MULTI_ABSTRACTION_KEY]
    })
    ma_df[TARGETS_MAP[MULTI_ABSTRACTION_KEY]] = ma_df[TARGETS_MAP[MULTI_ABSTRACTION_KEY]].map({1: True, 0: False})

    GROUND_TRUTH_DATA_MAP[MULTI_ABSTRACTION_KEY] = ma_df
    print(f"{MULTI_ABSTRACTION_KEY}: {ma_df.shape}")

    # ==============================
    # SANIDADE FINAL
    # ==============================
    assert set(cm_neg.sample_id).isdisjoint(lp_neg.sample_id)
    assert cm_df.shape[0] == 25
    assert lp_df.shape[0] == 22
    assert ma_df.shape[0] == 129

    print("--- Preparação de Dados Concluída ---")

    return {
        "targets": TARGETS_MAP,
        "ground_truth_data": GROUND_TRUTH_DATA_MAP
    }

def prepare_data_smoke(csv_path, smoke_size=5):
    print(f"--- Modo Smoke Ativado: Processando {csv_path} ---")
    
    # 1. Carregamos o CSV aqui diretamente para evitar chamar o prepare_data principal
    master_df = load_csv_from_google_drive(csv_path)
    
    TARGETS_MAP = {
        LONG_METHOD_KEY: 'is_long_method',
        LONG_LIST_KEY: 'is_long_list',
        MULTI_ABSTRACTION_KEY: 'is_multi_abstraction'
    }

    GROUND_TRUTH_DATA_MAP = {}

    # 2. Separação de Métodos e Classes
    df_methods = master_df[master_df.is_class == 0].copy()
    df_classes = master_df[master_df.is_class == 1].copy()

    # --- Processamento LONG METHOD ---
    cm_pos = df_methods[df_methods.is_cm == 1]
    cm_neg = df_methods[df_methods.is_cm == 0].head(10) # Usa o que houver até 10
    cm_df = pd.concat([cm_pos, cm_neg], ignore_index=True)
    
    cm_df = cm_df[['source_code', 'is_cm'] + METHOD_METRICS]
    cm_df = cm_df.rename(columns={'source_code': 'method_source', 'is_cm': TARGETS_MAP[LONG_METHOD_KEY]})
    cm_df[TARGETS_MAP[LONG_METHOD_KEY]] = cm_df[TARGETS_MAP[LONG_METHOD_KEY]].map({1: True, 0: False})
    GROUND_TRUTH_DATA_MAP[LONG_METHOD_KEY] = cm_df.head(smoke_size)

    # --- Processamento LONG LIST ---
    lp_pos = df_methods[df_methods.is_lp == 1]
    lp_neg = df_methods[(df_methods.is_lp == 0) & (~df_methods.sample_id.isin(cm_neg.sample_id))].head(9)
    lp_df = pd.concat([lp_pos, lp_neg], ignore_index=True)
    
    lp_df = lp_df[['source_code', 'is_lp'] + METHOD_METRICS]
    lp_df = lp_df.rename(columns={'source_code': 'method_source', 'is_lp': TARGETS_MAP[LONG_LIST_KEY]})
    lp_df[TARGETS_MAP[LONG_LIST_KEY]] = lp_df[TARGETS_MAP[LONG_LIST_KEY]].map({1: True, 0: False})
    GROUND_TRUTH_DATA_MAP[LONG_LIST_KEY] = lp_df.head(smoke_size)

    # --- Processamento MULTI ABSTRACTION ---
    ma_pos = df_classes[df_classes.is_ma == 1]
    ma_neg = df_classes[df_classes.is_ma == 0].head(258)
    ma_df = pd.concat([ma_pos, ma_neg], ignore_index=True)
    
    ma_df = ma_df[['source_code', 'is_ma'] + CLASS_METRICS]
    ma_df = ma_df.rename(columns={'source_code': 'class_source_code', 'is_ma': TARGETS_MAP[MULTI_ABSTRACTION_KEY]})
    ma_df[TARGETS_MAP[MULTI_ABSTRACTION_KEY]] = ma_df[TARGETS_MAP[MULTI_ABSTRACTION_KEY]].map({1: True, 0: False})
    GROUND_TRUTH_DATA_MAP[MULTI_ABSTRACTION_KEY] = ma_df.head(smoke_size)

    print("--- Preparação de Smoke Concluída (Sem Asserts) ---")

    return {
        "targets": TARGETS_MAP,
        "ground_truth_data": GROUND_TRUTH_DATA_MAP
    }

    