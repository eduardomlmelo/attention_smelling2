import time

from UtilitaryFunctions import (
    LONG_METHOD_KEY, MULTI_ABSTRACTION_KEY, LONG_LIST_KEY,
    call_llm, retry_until_true, save_dfs_map_as_csv
)
from llm_backends import LLMBackend
import os

import pandas as pd
import matplotlib.pyplot as plt
import json
import random
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc, accuracy_score, roc_auc_score, \
    f1_score

# --- Constantes de Definição ---

METHOD_METRICS = ['LOC_method', 'CC_method', 'NOP_method']  # exemplo, substitua pelos nomes reais

# Métricas de classe
CLASS_METRICS = ['LCOM5_type', 'DIT_type', 'FANIN_type', 'FANOUT_type', 'NOM_type','WMC_type','LOC_type']  # exemplo, substitua pelos nomes reais

CODE_SMELL_DEFINITIONS = {
    LONG_METHOD_KEY: """
    A Long Method is characterized by:
    - Being excessively long.
    - Performing multiple tasks or having multiple responsibilities.
    - Having high complexity due to nested structures(loops, conditionals).
    - Being hard to understand, maintain, or extend. Ideally, a method should focus on a single
responsibility.
    """,
    MULTI_ABSTRACTION_KEY: """
   A Multifaceted Abstraction is characterized by:
    - The abstraction handles more than one responsibility, violating the Single Responsibility Principle (SRP).
    - Highly generic classes assume multiple roles, making their purpose unclear.
    - The class groups unrelated functionalities, indicating a lack of focus in the design.
    - Domain logic is combined with presentation or infrastructure logic, harming separation of concerns.
    """,
    LONG_LIST_KEY: """
    A Long Parameter List is characterized by:
    - The method takes many arguments, more than seems necessary.
    - Parameter lists are hard to read, inconsistent, and confusing to use.
    - Parameters are often added or modified as new data is needed.
    - The method relies on unpacked data instead of requesting it from known objects, indicating a possible design issue.
    """,
}

METRICS_DESCR_MAP = {
    "NOP_method": "NOP (Number of Parameters): Measures the number of parameters a method has. High NOP can indicate a long method, often leading to difficulty in understanding and maintaining the code.",
    "CC_method": "CC (Cyclomatic Complexity): Represents the complexity of a method by counting the number of linearly independent paths. High CC suggests a method with many conditional branches, which can be error-prone and harder to test.",
    "ATFD_method": "ATFD (Access to Foreign Data): Refers to the number of accesses to attributes of other classes. A high ATFD may indicate a 'Feature Envy' smell, where a class relies heavily on data from other classes.",
    "FDP_method": "FDP (Foreign Data Providers): Counts the unique classes from which a class accesses data. High FDP suggests excessive dependence on external data, reducing encapsulation.",
    "CM_method": "CM (Coupling Metric): Measures the degree to which a class is dependent on other classes. High coupling often makes code changes more complex, as multiple classes may be affected by modifications.",
    "MAXNESTING_method": "MAXNESTING (Maximum Nesting Level): Represents the maximum depth of nested conditional or looping constructs. High MAXNESTING can make code difficult to read and debug.",
    "LOC_method": "LOC (Lines of Code): Counts the number of lines in a class or method. Higher LOC often signals complexity and can indicate the need for refactoring.",
    "CYCLO_method": "CYCLO (Cyclomatic Complexity): Another measure of complexity that counts independent paths, often used at the method level. High values can complicate testing and maintenance.",
    "NMCS_method": "NMCS (Number of Methods in a Class): Counts the methods in a class. High NMCS may indicate a 'God Class' smell, where a class has too many responsibilities.",
    "NOLV_method": "NOLV (Number of Local Variables): Counts the local variables in a method. High NOLV can make methods difficult to understand and maintain.",
    "MaMCL_method": "MaMCL (Maximum Method Complexity Level): Refers to the highest complexity level among methods in a class, often used to gauge the complexity of the most long method.",
    "NOAV_method": "NOAV (Number of Accessed Variables): Measures the number of different variables a method accesses. A high count can indicate a method that is overly dependent on external data, reducing cohesion.",
    "LAA_method": "LAA (Locality of Attribute Accesses): Indicates how often a method accesses attributes of its own class compared to others. High LAA suggests high cohesion, while low LAA may indicate feature envy.",
    "FANOUT_method": "FANOUT (Number of Classes Called): Counts the number of classes a method or class interacts with directly. High FANOUT can lead to high coupling, which increases maintenance complexity.",
    "CFNAMM_method": "CFNAMM (Coupling Factor of Number of Accessed Methods per Method): Measures the coupling by counting the accessed methods across classes. High values suggest strong dependency on other classes, increasing coupling.",
    "ATLD_method": "ATLD (Average Token Length per Declaration): Averages the length of tokens (variable names, methods) in declarations. Short names can hinder readability, while longer names generally improve code clarity.",
    "CLNAMM_method": "CLNAMM (Class Number of Accessed Methods per Method): Measures the average number of methods a class’s methods interact with. High values may indicate that the class has multiple responsibilities, a sign of poor cohesion.",
    "CINT_method": "CINT (Coupling Intensity): Shows how much a class depends on other classes by counting the interactions. Higher values indicate high coupling, which may suggest excessive interdependencies.",
    "MeMCL_method": "MeMCL (Mean Method Complexity Level): Averages the complexity level of all methods in a class. High values may indicate that the class is complex and could benefit from refactoring.",
    "CDISP_method": "CDISP (Coupling Dispersion): Measures how interactions with other classes are distributed. A high dispersion may indicate lack of cohesion if methods are spread across unrelated classes.",
    "NOII_type": "NOII_type (Number of Incoming Invocations - type level): Counts how many times a type (class) is called by other classes, giving insight into its usage across the codebase. High values may indicate high dependency.",
    "NOAM_type": "NOAM_type (Number of Added Methods - type level): Counts the methods a class adds compared to its parent classes, helping assess the degree of customization or specialization.",
    "NOCS_type": "NOCS_type (Number of Children - type level): Counts the number of immediate subclasses. High values may suggest a broad inheritance structure, which can increase the complexity of understanding the class.",
    "NOM_type": "NOM_type (Number of Methods - type level): Counts all methods in a class, useful in assessing overall class complexity.",
    "NMO_type": "NMO (Number of Overridden Methods - type level): Counts the number of methods in a class that override methods from parent classes. A high NMO can indicate a complex inheritance structure and potential polymorphic behavior.",
    "ATFD_type": "ATFD_type (Access to Foreign Data - type level): Refers to the number of accesses to attributes of other classes. A high ATFD may indicate a 'Feature Envy' smell, where a class relies heavily on data from other classes.",
    "FANIN_type": "FANIN (Number of Classes Calling - type level): Counts the number of classes that directly interact with a type. High FANIN indicates that the type is widely reused, which can increase impact of changes and require careful maintenance.",
    "FANOUT_type": "FANOUT (Number of Classes Called - type level): Counts the number of distinct classes that a type directly depends on or invokes. High FANOUT indicates that the type relies on many external classes, increasing coupling, reducing modularity, and making the code harder to maintain, test, and evolve.",
    "NOMNAMM_type": "NOMNAMM (Number of Methods per Number of Accessed Methods per Method - type level): A ratio that indicates how often a type's methods interact with others, useful for gauging interdependencies within a type.",
    "NOA_type": "NOA (Number of Attributes - type level): Counts the total number of attributes in a class. High NOA can indicate a complex class with many responsibilities, potentially leading to a 'God Class' smell.",
    "NIM_type": "NIM (Number of Inherited Methods - type level): Counts the methods inherited from parent classes. High NIM can indicate a deep inheritance hierarchy, which may complicate understanding and maintenance.",
    "DIT_type": "DIT_type (Depth of Inheritance Tree - type level): Measures how deep a class is in the inheritance hierarchy. High values can make it difficult to understand the class’s behavior, as it depends on multiple ancestor classes.",
    "LOC_type": "LOC_type (Lines of Code - type level): Counts the lines of code at the type level, helping assess class size and complexity, often used to gauge the overall weight of a type.",
    "LOCNAMM_type": "LOCNAMM_type (Lines of Code per Number of Accessed Methods per Method - type level): Average LOC for each accessed method, helping determine if long methods interact heavily with others.",
    "CFNAMM_type": "CFNAMM_type (Coupling Factor of Number of Accessed Methods per Method - type level): Reflects coupling by counting accessed methods across the type. High values may indicate excessive dependency on other types.",
    "TCC_type": "TCC_type (Tight Class Cohesion - type level): Measures how closely related the methods of a class are to each other. Higher cohesion is preferable, while low TCC may suggest a lack of focus.",
    "NOPA_type": "NOPA_type (Number of Public Attributes - type level): Counts public attributes in a class, as public attributes may reduce encapsulation and lead to fragile code.",
    "CBO_type": "CBO_type (Coupling Between Objects - type level): Measures the number of classes a particular class is coupled with, with high coupling suggesting potential maintenance issues.",
    "RFC_type": "RFC_type (Response for a Class - type level): Counts the methods that can be executed in response to a message, often indicating class complexity and responsibility.",
    "NOC_type": "NOC_type (Number of Children - type level): Counts the number of immediate subclasses. High values may suggest a broad inheritance structure, which can increase the complexity of understanding the class.",
    "WMC_type": "WMC_type (Weighted Methods per Class - type level): Calculates a cumulative complexity score by adding the complexity of each method. High WMC can indicate a class with too many responsibilities.",
    "LCOM5_type": "LCOM5_type (Lack of Cohesion in Methods - type level): Measures the lack of relatedness between methods within a class. High values suggest low cohesion and may indicate a class with multiple responsibilities.",
    "WOC_type": "WOC_type (Weight of a Class - type level): Measures the functional weight of a class by examining attributes and methods, often used to gauge complexity.",
    "WMCNAMM_type": "WMCNAMM_type (Weighted Methods per Class per Number of Accessed Methods per Method): Helps measure method complexity against accessed methods, revealing coupling strength and method-to-method dependency.",
    "AMW_type": "AMW_type (Average Method Weight): Shows the average complexity of methods in a class, helping identify if methods are overly complex.",
    "AMWNAMM_type": "AMWNAMM_type (Average Method Weight per Number of Accessed Methods per Method): Similar to AMW but adjusted for accessed methods, providing insight into how complexity scales with coupling.",
    "NOCS_package": "NOCS_package (Number of Classes - package level): Counts classes within a package, used to evaluate the package’s size and cohesion.",
    "NOMNAMM_package": "NOMNAMM_package (Number of Methods per Number of Accessed Methods per Method - package level): A ratio that indicates how often package methods interact with others, useful for gauging interdependencies within a package.",
    "NOI_package": "NOI_package (Number of Interfaces - package level): Counts interfaces in a package, indicating the package’s abstraction level.",
    "LOC_package": "LOC_package (Lines of Code - package level): Counts all lines of code in a package, often used as an indicator of package size and complexity.",
    "NOMNAMM_project": "NOMNAMM_project (Number of Methods per Number of Accessed Methods per Method - project level): Shows overall coupling at the project level, helping assess dependency across the project.",
    "LOC_project": "LOC_project (Lines of Code - project level): Counts all lines of code, often used as an indicator of project size and complexity.",
    "NOM_package": "NOM_package (Number of Methods - package level): Total methods in a package, helping identify large packages that may need refactoring.",
    "NOPK_project": "NOPK_project (Number of Packages - project level): Counts packages in the project, indicating project modularity and organization.",
    "NOCS_project": "NOCS_project (Number of Classes - project level): Counts classes in the project, helping gauge project size and complexity.",
    "NOI_project": "NOI_project (Number of Interfaces - project level): Counts interfaces in the project, reflecting the project’s design abstraction level.",
    "NOM_project": "NOM_project (Number of Methods - project level): Counts all methods in the project, useful in assessing overall project complexity.",
    "isStatic_type": "isStatic_type: Indicates if the type is static. Static types often represent utility classes with globally accessible methods.",
    "number_private_visibility_attributes": "number_private_visibility_attributes: Counts private attributes in a class, reflecting encapsulation and the class's internal complexity.",
    "number_protected_visibility_attributes": "number_protected_visibility_attributes: Counts protected attributes, which can be accessed by subclasses, revealing inheritance dependency.",
    "number_package_visibility_attributes": "number_package_visibility_attributes: Counts attributes with package-private visibility, which are accessible within the same package only.",
    "num_final_attributes": "num_final_attributes: Counts final attributes, which cannot be modified after initialization, often indicating a class’s immutable aspects.",
    "num_static_attributes": "num_static_attributes: Counts static attributes, showing shared resources among instances of the class, which can lead to high coupling.",
    "number_public_visibility_methods": "number_public_visibility_methods: Counts public methods in a class, indicating how much functionality is exposed.",
    "number_private_visibility_methods": "number_private_visibility_methods: Counts private methods, showing the internal complexity of a class.",
    "number_protected_visibility_methods": "number_protected_visibility_methods: Counts protected methods, which can be accessed by subclasses.",
    "number_package_visibility_methods": "number_package_visibility_methods: Counts package-private methods, accessible only within the package.",
    "number_final_methods": "number_final_methods: Counts final methods, which cannot be overridden in subclasses, often indicating stable functionality.",
    "number_abstract_methods": "number_abstract_methods: Counts abstract methods, which must be implemented by subclasses, reflecting class abstraction.",
    "number_not_abstract_not_final_methods": "number_not_abstract_not_final_methods: Counts methods that are neither abstract nor final, indicating flexible but not mandatory customization points.",
    "number_static_methods": "number_static_methods: Counts static methods, which can be called without an instance, often indicating utility or helper methods.",
    "number_final_static_methods": "number_final_static_methods: Counts methods that are both final and static, indicating stable utility methods.",
    "number_final_not_static_methods": "number_final_not_static_methods: Counts methods that are final but not static, indicating methods that are stable yet tied to an instance.",
    "number_not_final_static_methods": "number_not_final_static_methods: Counts methods that are static but not final, indicating utility methods that can be overridden.",
    "number_not_final_not_static_methods": "number_not_final_not_static_methods: Counts methods that are neither final nor static, representing standard instance methods.",
    "number_standard_design_methods": "number_standard_design_methods: Counts methods that follow standard design patterns, indicating adherence to design principles.",
    "number_constructor_DefaultConstructor_methods": "number_constructor_DefaultConstructor_methods: Counts default constructor methods, used to initialize an object without parameters.",
    "number_constructor_NotDefaultConstructor_methods": "number_constructor_NotDefaultConstructor_methods: Counts non-default constructor methods, used to initialize an object with parameters.",
    "num_final_static_attributes": "num_final_static_attributes: Counts attributes that are both final and static, indicating constants shared across instances.",
    "num_not_final_not_static_attributes": "num_not_final_not_static_attributes: Counts attributes that are neither final nor static, representing standard instance variables.",
    "num_final_not_static_attributes": "num_final_not_static_attributes: Counts attributes that are final but not static, indicating immutable instance-level constants.",
    "num_static_not_final_attributes": "num_static_not_final_attributes: Counts attributes that are static but not final, indicating shared resources across instances.",
    "isStatic_method": "isStatic_method: Indicates if the method is static, meaning it can be called without an instance of the class."
}


# simulacao da API

def mock_call_openai_api(user_msg, context=None, model="gpt-5.1", temperature=None, top_p=None, frequency_penalty=None, presence_penalty=None, response_as_json=True, ):
    """
    FUNÇÃO MOCK (SIMULADOR) - Versão 2.0
    """

    # 1. Simula a classificação interna
    opcoes_de_resposta = ["YES", "NO", "UNKNOWN", "I don't know"]
    simulated_classification = random.choice(opcoes_de_resposta)

    # 2. Cria o dicionário final que a API colocaria dentro do "content"
    final_content_dict = {"classification": simulated_classification}

    # 3. Transforma em string JSON (a API real retorna o JSON como texto)
    final_content_str = json.dumps(final_content_dict)

    # Imprime no console para vermos o mock em ação
    print(f"--- CHAMADA MOCK (Simulada) ---")
    print(f"Resposta Simulada (aninhada): {final_content_str}")
    print(f"---------------------------------")

    # 4. Retorna a ESTRUTURA ANINHADA COMPLETA
    return {
        "choices": [
            {
                "message": {
                    "content": final_content_str
                }
            }
        ]
    }


# --- Inicialização e Utilitários de Dados ---

def initialize_experiments_maps(ground_truth_data):
    """
    Inicializa as estruturas de dados para os experimentos (EXP1 a EXP4)
    copiando os dados de Ground Truth e preparando colunas da LLM.
    """
    experiments_data_map = {}
    experiments_data_map["EXP1"] = {}
    experiments_data_map["EXP2"] = {}
    experiments_data_map["EXP3"] = {}

    # Copia os dados
    for code_smell_name, df in ground_truth_data.items():
        experiments_data_map["EXP1"][code_smell_name] = df.copy()
        experiments_data_map["EXP2"][code_smell_name] = df.copy()
        experiments_data_map["EXP3"][code_smell_name] = df.copy()

    # Adiciona colunas LLM
    for exp_key, exp_map in experiments_data_map.items():
        print(f"Initializing columns for {exp_key}...")
        for code_smell_name, df in exp_map.items():
            if 'llm_user_msg' not in df.columns:
                df['llm_user_msg'] = None
            if 'llm_classification' not in df.columns:
                df['llm_classification'] = None
            if 'llm_error' not in df.columns:
                df['llm_error'] = None
            if 'llm_error_type' not in df.columns:
                df['llm_error_type'] = None
            if 'llm_full_prompt' not in df.columns:
                df['llm_full_prompt'] = None
            if 'llm_raw_response' not in df.columns:
                df['llm_raw_response'] = None
            if 'llm_prompt_messages' not in df.columns:
                df['llm_prompt_messages'] = None
            if 'llm_payload' not in df.columns:
                df['llm_payload'] = None
    print("\n")

    # Inicializa o mapa de resultados
    results_data_map = {}
    results_data_map["EXP1"] = pd.DataFrame(columns=["accuracy", "f1_score", "auc_score"])
    results_data_map["EXP2"] = pd.DataFrame(columns=["accuracy", "f1_score", "auc_score"])
    results_data_map["EXP3"] = pd.DataFrame(columns=["accuracy", "f1_score", "auc_score"])

    return experiments_data_map, results_data_map


# --- Geração de Contexto ---

def gen_exp1_context():
    """Generates a prompt for the EXP1."""
    return """The list below presents common code smells (aka bad smells). I need to check if the Java code provided at the end of the input contains at least one of them.
   * Long Method
   * Multifaceted Abstraction
   * Long Parameter List
   Could you please identify which smells occur in the following code? However, do not describe the smells, just list them.
   Please start your answer with “YES I found bad smells” when you find any bad smell. Otherwise, start your answer with “NO, I did not find any bad smell”.
   When you start to list the detected bad smells, always put in your answer “the bad smells are:” amongst the text your answer and always separate it in this format: 1. Long method, 2. Multifaceted abstraction ...
   """


def gen_exp2_context(code_smell_name):
    """Generates a prompt for the RQ."""
    code_smell_definition = CODE_SMELL_DEFINITIONS[code_smell_name]
    code_smell_level = "method"
    if code_smell_name == MULTI_ABSTRACTION_KEY:
        code_smell_level = "class"

    return f"""
    You are an expert Java software engineer specializing in code smells, particularly the '{code_smell_name}' code smell.
    When provided with a Java {code_smell_level}, your task is to analyze it to determine if it exhibits the '{code_smell_name}' code smell.

    A '{code_smell_name}' code smell is characterized by:
    {code_smell_definition}

    **Instructions:**
    1. **Classification**: Determine if the {code_smell_level} is a case of '{code_smell_name}'. Use `"True"` if it is, otherwise `"False"`.
    2. Classify the {code_smell_level} as '{code_smell_name}' only if you are confident in your analysis. That is, be quite strict and restrictive when identifying this Code Smell.
    3. The {code_smell_level}'s body is delimited by `***SOURCE CODE: BEGIN***` and `***SOURCE CODE: END***`

    **Your response MUST be in valid JSON format with double quotes:**
    ```json
    {{
      "classification": "True"
    }}
    ```
    or
    ```json
    {{
      "classification": "False"
    }}
    ```
    
    **IMPORTANT: Use double quotes, not single quotes. Return ONLY the JSON, no other text.**
    """


def gen_exp3_context(code_smell_name):
    """Generates a prompt for EXP3."""
    code_smell_definition = CODE_SMELL_DEFINITIONS[code_smell_name]
    code_smell_level = "method"
    if code_smell_name == MULTI_ABSTRACTION_KEY:
        code_smell_level = "class"
    context = f"""
    You are an expert Java software engineer specializing in code smells, particularly the '{code_smell_name}' code smell.
    When provided with metrics regarding to a Java {code_smell_level}, your task is to analyze it to determine if it exhibits the '{code_smell_name}' code smell.

    A '{code_smell_name}' code smell is characterized by:
    {code_smell_definition}

    **Instructions:**
    1. **Classification**: Determine if the {code_smell_level} is a case of '{code_smell_name}'. Use `"True"` if it is, otherwise `"False"`.
    2. Classify the {code_smell_level} as '{code_smell_name}' only if you are confident in your analysis. That is, be quite strict and restrictive when identifying this Code Smell.
    3. The {code_smell_level}'s body is delimited by `***SOURCE CODE: BEGIN***` and `***SOURCE CODE: END***`
    4. Keep in mind the objective metrics provided in your evaluation.
    5. The metrics are delimited by `***METRICS: BEGIN***` and `***METRICS: END***`


    **Your response MUST be in valid JSON format with double quotes:**
    ```json
    {{
      "classification": "True"
    }}
    ```
    or
    ```json
    {{
      "classification": "False"
    }}
    ```
    
    **IMPORTANT: Use double quotes, not single quotes. Return ONLY the JSON, no other text.**
  """
    context += "**In your response, consider the following definitions for the metrics:**\n"
    for metric, description in METRICS_DESCR_MAP.items():
        if metric in METHOD_METRICS and code_smell_level == "method":
            context += f" - {metric}: {description}\n"
        elif metric in CLASS_METRICS and code_smell_level == "class":
            context += f" - {metric}: {description}\n"

    return context


def gen_exp4_context(code_smell_name):
    """Generates a prompt for EXP4."""
    # Exactly the same of EXP3
    return gen_exp3_context(code_smell_name)


def gen_context(exp: str, code_smell_name):
    """Generates a prompt for the given research question."""
    if exp == "EXP1":
        return gen_exp1_context()
    if exp == "EXP2":
        return gen_exp2_context(code_smell_name)
    if exp == "EXP3":
        return gen_exp3_context(code_smell_name)
    if exp == "EXP4":
        return gen_exp4_context(code_smell_name)
    else:
        raise ValueError(f"Invalid research question: {exp}")


# --- Processamento ---

def removing_metric_cols(data_map, exp_name):
    """
    Atualiza as colunas para um RQ (EXP1 ou EXP2) REMOVENDO as métricas.
    """
    metric_cols_to_remove = set(METRICS_DESCR_MAP.keys())

    print(f"--- Atualizando colunas para {exp_name} (removendo métricas) ---")

    for code_smell_name, df in data_map.items():
        # Pega todas as colunas atuais do DataFrame
        all_current_cols = set(df.columns)

        # Encontra quais métricas estão realmente neste DataFrame
        metrics_in_this_df = all_current_cols.intersection(metric_cols_to_remove)

        # Colunas a manter = Todas as colunas - colunas de métricas
        cols_to_keep = list(all_current_cols - metrics_in_this_df)

        # Reatribui o DataFrame apenas com as colunas que queremos manter
        data_map[code_smell_name] = df[cols_to_keep]

        print(
            f"Colunas mantidas para {code_smell_name}: {len(cols_to_keep)} (Métricas removidas: {len(metrics_in_this_df)})")


def exp_request_llm_classification(context: str,
    code_excerpt: str,
    llm_backend: LLMBackend,
    temperature=None,
    frequency_penalty=None,
    presence_penalty=None,
    top_p=None,
    logprobs=False,
    reasoning_effort=None,
    llm_response_as_json: bool = True,
    use_mock: bool = False,
):
    """
    Requests the LLM for classification.
    
    Args:
        context (str): The context/system message for the LLM.
        code_excerpt (str): The code excerpt to classify.
        llm_backend (LLMBackend): The LLM backend instance.
        temperature: Sampling temperature.
        top_p: Nucleus sampling parameter.
        logprobs:
        reasoning_effort:
        llm_response_as_json (bool): Whether to request JSON responses.
        use_mock (bool): Whether to use mock responses.
    """

    # If environment requests mock, enable it regardless of parameter
    if os.getenv("MOCK_OPENAI", "false").lower() == "true":
        use_mock = True

    if use_mock:
        llm_full_response = mock_call_openai_api(user_msg=code_excerpt, context=context,
                                                 temperature=temperature,
                                                 top_p=top_p,
                                                 logprobs= logprobs,
                                                 reasoning_effort=reasoning_effort,
                                                 response_as_json=llm_response_as_json)
    else:
        llm_full_response = call_llm(
            user_msg=code_excerpt,
            llm_backend=llm_backend,
            context=context,
            temperature=temperature,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            top_p=top_p,
            logprobs=logprobs,
            reasoning_effort=reasoning_effort,
            response_as_json=llm_response_as_json,
            max_output_tokens=4096,
        )
    
    import requests
    if isinstance(llm_full_response, requests.Response):
        llm_full_response = llm_full_response.json()

    raw_prompt = llm_full_response.get("_debug_prompt")
    raw_payload = llm_full_response.get("_debug_payload")

   
    # Handle both old Chat Completions format and new Responses API format
    if 'choices' in llm_full_response:
        # Traditional Chat Completions API format
        llm_response_content = llm_full_response['choices'][0]['message']['content']
    
    elif 'output_text' in llm_full_response:
        # New Responses API format with output_text field (direct access)
        llm_response_content = llm_full_response['output_text']
    
    elif 'output' in llm_full_response:
        # New Responses API format with output array
        # Check if response is incomplete
        if llm_full_response.get('status') == 'incomplete':
            reason = llm_full_response.get('incomplete_details', {}).get('reason', 'unknown')
            print(f"\n[ERRO] Resposta incompleta da API. Razão: {reason}")
            print(f"Configure reasoning: {{effort: 'low'}} e text: {{verbosity: 'low'}} para economizar tokens.")
            raise ValueError(f"API response incomplete: {reason}")
        
        # Extract content from completed response
        output_data = llm_full_response.get('output', [])
        if isinstance(output_data, list) and len(output_data) > 0:
            # Look for the 'message' type item which contains the actual response
            for item in output_data:
                if isinstance(item, dict) and item.get('type') == 'message':
                    # Extract text from content array
                    content = item.get('content', [])
                    if isinstance(content, list) and len(content) > 0:
                        for content_item in content:
                            if isinstance(content_item, dict) and 'text' in content_item:
                                llm_response_content = content_item['text']
                                break
                        if 'llm_response_content' in locals():
                            break
            else:
                print("\n[ERRO] Formato de resposta inesperado na API.")
                print(f"Conteúdo recebido: {llm_full_response}")
                raise ValueError("Unexpected API response format - no message content found")
        else:
            print("\n[ERRO] Campo 'output' vazio ou inválido.")
            print(f"Conteúdo recebido: {llm_full_response}")
            raise ValueError("Empty or invalid 'output' field in API response")
    
    else:
        print("\n[ERRO] A API não retornou 'choices', 'output_text' nem 'output'.")
        print(f"Conteúdo recebido: {llm_full_response}")
        raise ValueError("Unrecognized API response format")
    

    
    if llm_response_as_json:
        try:
            parsed_response = json.loads(llm_response_content)
            if 'classification' not in parsed_response:
                print(f"\n[ERRO] Campo 'classification' não encontrado na resposta JSON.")
                print(f"Conteúdo: {llm_response_content}")
                raise ValueError("Missing 'classification' field in JSON response")
            return (
                parsed_response['classification'],
                llm_response_content,
                raw_prompt,
                raw_payload
            )
        except json.JSONDecodeError as e:
            print(f"\n[ERRO] JSON inválido recebido da API.")
            print(f"   Erro: {e}")
            print(f"   Conteúdo recebido: {llm_response_content}")
            print(f"   Verifique se o prompt está solicitando JSON válido com aspas duplas.")
            raise
    
    return llm_response_content, llm_response_content, raw_prompt, raw_payload


def get_source_code_excerpt(row, exp):
    """
    Returns the source code excerpt for the given row index.
    """
    code_excerpt = ""
    if exp != "EXP1":
        code_excerpt = "\n*** SOURCE CODE: BEGIN ***\n"
    if 'method_source' in row:
        code_excerpt += row['method_source']
    else:
        code_excerpt += row['class_source_code']
    if exp != "EXP1":
        code_excerpt += "\n*** SOURCE CODE: END ***\n"
    return code_excerpt


@retry_until_true(max_retries=5, delay=1)
def process_llm_classification(
        exp_name: str,
        llm_backend: LLMBackend,
        exp_data_map: dict,
        temperature: float = None,
        frequency_penalty: float = None,
        presence_penalty: float = None,
        top_p: float = None,
        logprobs: bool = False,
        reasoning_effort: str = None,
        include_metrics: bool = False,
        llm_response_as_json: bool = True,
        use_mock: bool = False,
        checkpoint_dir: str = None,
        checkpoint_interval: int = 1) -> bool:
    """
    Processes the LLM classification for the given data map.
    
    Args:
        exp_name: Name of the experiment
        llm_backend: LLM backend instance (openai_llm or llm_local)
        exp_data_map: Dictionary mapping code smell names to DataFrames
        temperature: LLM temperature parameter
        top_p: LLM top_p parameter
        logprobs:
        reasoning_effort:
        include_metrics: Whether to include code metrics in the prompt
        llm_response_as_json: Whether to request JSON responses
        use_mock: Whether to use mock API calls for testing
        checkpoint_dir: Directory to save incremental checkpoints (e.g., "exp1_data")
        checkpoint_interval: Save checkpoint every N records (default: 1 = after every record)
    
    Returns:
        bool: True if all records have been processed
    """
    print(f"\n{'='*60}")
    print(f"🔬 PROCESSING {exp_name}")
    print(f"{'='*60}")

    def stop_process_llm_classification_condition(data_map) -> bool:
        nan_count = 0
        for code_smell_name, df in data_map.items():
            nan_count += df['llm_classification'].isna().sum()
        return nan_count == 0

    records_since_checkpoint = 0  # Initialize outside loop to avoid UnboundLocalError
    
    for code_smell_name, df in exp_data_map.items():
        total_rows = len(df)
        processed_count = df['llm_user_msg'].notna().sum()
        pending_count = total_rows - processed_count
        
        print(f"\n📋 Code Smell: {code_smell_name.replace('_', ' ').title()}")
        print(f"   Total records: {total_rows} | Already processed: {processed_count} | Pending: {pending_count}")
        
        if pending_count == 0:
            print(f"   ✅ All records already processed, skipping...")
            continue
            
        print(f"   {'-'*56}")
        context = gen_context(exp_name, code_smell_name)

        current_processing = 0
        records_since_checkpoint = 0
        failed_records = 0
        for index, row in df.iterrows():
            # Skip only successfully processed records (has classification, no error)
            # Failed records (with error) will be retried automatically
            if not pd.isna(row['llm_classification']) and pd.isna(row.get('llm_error', None)):
                continue
            
            current_processing += 1
            print(f"   🔄 Processing record {current_processing}/{pending_count} (index: {index})...", end=" ")

            code_excerpt = ''
            code_excerpt += get_source_code_excerpt(row, exp_name)

            if include_metrics:
                metrics_excerpt = "\n*** METRICS: BEGIN ***\n"
                for col in df.columns:
                    if col in METRICS_DESCR_MAP:
                        metrics_excerpt += f"{col} = {row[col]}\n"

                metrics_excerpt += "\n*** METRICS: END ***\n"
                code_excerpt += metrics_excerpt

            safe_excerpt = (
            code_excerpt[:100]
            .encode("utf-8", errors="ignore")
            .decode("utf-8")
            )

            ##print(f"Processing row {index}:\n{safe_excerpt}")
            try:
                llm_classification, llm_raw_response, raw_prompt, raw_payload = exp_request_llm_classification(
                    context,
                    code_excerpt,
                    llm_backend=llm_backend,
                    temperature=temperature,
                    frequency_penalty=frequency_penalty,
                    presence_penalty=presence_penalty,
                    top_p=top_p,
                    logprobs= logprobs,
                    reasoning_effort= reasoning_effort,
                    llm_response_as_json=llm_response_as_json,
                    use_mock=use_mock,
            )
                result_symbol = "✓" if llm_classification not in ["UNKNOWN", None, ""] else "⚠"
                print(f"{result_symbol} Result: {llm_classification}")
                
                # Mark as successfully processed
                full_prompt = context + "\n\n" + code_excerpt

                df.at[index, 'llm_user_msg'] = code_excerpt
                df.at[index, 'llm_full_prompt'] = full_prompt
                df.at[index, 'llm_classification'] = llm_classification
                df.at[index, 'llm_raw_response'] = llm_raw_response

                df.at[index, 'llm_prompt_messages'] = json.dumps(raw_prompt)
                df.at[index, 'llm_payload'] = json.dumps(raw_payload)

                df.at[index, 'llm_error'] = None
                df.at[index, 'llm_error_type'] = None
                
            except Exception as e:
                error_msg = str(e)

                if "429" in error_msg or "503" in error_msg:
                    print("⚠ Rate limit / server error → retrying after delay...")
                    time.sleep(10)  # espera maior para recuperação
                    continue  # tenta o MESMO registro de novo

                # Graceful error handling - log and continue instead of crashing
                error_type = type(e).__name__
                
                print(f"❌ ERROR: {error_type}")
                print(f"   Message: {error_msg[:200]}...")  # Truncate long messages
                
                # Mark record with error details for later review/retry
                full_prompt = context + "\n\n" + code_excerpt

                df.at[index, 'llm_user_msg'] = code_excerpt
                df.at[index, 'llm_classification'] = "ERROR"
                df.at[index, 'llm_raw_response'] = error_msg
                df.at[index, 'llm_error'] = error_msg[:500]  # Store truncated error message
                df.at[index, 'llm_prompt_messages'] = None
                df.at[index, 'llm_payload'] = None
                
                failed_records += 1
                # Continue to next record instead of crashing

            time.sleep(4.2)  # Small delay to avoid hitting rate limits, adjust as needed
            
            # Incremental checkpoint: save progress to disk
            records_since_checkpoint += 1
            if checkpoint_dir and records_since_checkpoint >= checkpoint_interval:
                save_dfs_map_as_csv(exp_data_map, checkpoint_dir)
                records_since_checkpoint = 0
        
        # Print summary for this code smell
        if current_processing > 0:
            success_count = current_processing - failed_records
            print(f"\n   📊 Summary: {success_count} succeeded, {failed_records} failed out of {current_processing} processed")
    
    # Final save to ensure any remaining records are persisted
    if checkpoint_dir and records_since_checkpoint > 0:
        save_dfs_map_as_csv(exp_data_map, checkpoint_dir)
    
    return stop_process_llm_classification_condition(exp_data_map)


def get_random_row_llm_info(exp_data_map: dict):
    """
    Gets a random row from the specified data map.
    """
    code_smell_name = random.choice(list(exp_data_map.keys()))
    df = exp_data_map[code_smell_name]
    if not df.empty and 'llm_user_msg' in df.columns and 'llm_classification' in df.columns:
        row = df.sample(n=1)
        return code_smell_name, row['llm_user_msg'].iloc[0], row['llm_classification'].iloc[0]
    else:
        return None, None, None


def print_random_llm_info(exp_data_map: dict):
    """
    Prints a random row from the specified data map.
    """
    code_smell_name, llm_user_msg, llm_classification = get_random_row_llm_info(exp_data_map)
    if llm_user_msg and llm_classification:
        print("Random Row:")
        print(f"Code Smell: {code_smell_name}")
        print("llm_user_msg:", llm_user_msg)
        print("llm_classification:", llm_classification)
    else:
        print("No data available for this RQ or columns not found.")


# --- Funções de Resultado e Avaliação ---

def _metrics_2_str(y_true, y_pred):
    """Returns a detailed title for the confusion matrix or ROC curve plot."""
    y_true = y_true.apply(lambda x: str(x).upper() == 'TRUE')
    y_pred = y_pred.apply(lambda x: str(x).upper() == 'TRUE')

    accuracy = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    if y_true.nunique() > 1:
        roc_auc = roc_auc_score(y_true, y_pred)
    else:
        # Se houver apenas uma classe, ROC AUC não é definido.
        # Definimos 0.5 como neutro ou retornar None.
        roc_auc = 0.5 

    return (f"Accuracy: {accuracy:.2f}, F1-Score: {f1:.2f}, ROC AUC: {roc_auc:.2f}", accuracy, f1, roc_auc)


def plot_confusion_matrix(y_true, y_pred, title):
    """Plots a confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.title(title)
    plt.show()


def plot_roc_curve(y_true, y_pred, title):
    """Plots the ROC curve."""
    if y_true.nunique() <= 1:
        print(f"Skipping ROC Curve plot for '{title}': Only one class present in ground truth data.")
        return

    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], linestyle='--', lw=2)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(title)
    plt.legend(loc="lower right")
    plt.show()


def evaluate_code_smell(exp_name, code_smell_name: str, df, target_column, results_data_map, y_pred_col_name='llm_classification'):
    """
    Evaluates the model's performance on a specific code smell.
    """

    y_true = df[target_column].apply(lambda x: str(x).upper() == 'TRUE')
    y_pred = df[y_pred_col_name].apply(lambda x: str(x).upper() == 'TRUE')

    # Plot confusion matrix and ROC curve
    code_smell_name_fmt = code_smell_name.replace("_", " ").upper()
    metrics_details, accuracy, f1, roc_auc = _metrics_2_str(y_true, y_pred)
    cm_title = f'{exp_name} - Confusion Matrix - {code_smell_name_fmt}\n{metrics_details}'
    plot_confusion_matrix(y_true, y_pred, cm_title)
    print("\n")
    plot_roc_curve(y_true, y_pred, f'{exp_name} - ROC Curve - {code_smell_name_fmt}\n{metrics_details}')
    print("\n" + ("*" * 25) + "\n")

    # saving the results on the RESULTS_DATA_MAP
    exp_results_df = results_data_map[exp_name]
    exp_results_df.loc[code_smell_name_fmt] = [accuracy, f1, roc_auc]


def exp_results(exp_name, experiments_data_map, results_data_map, targets_map):
    """
    Generates evaluation results for each code smell in the given research question.
    """
    data_map = experiments_data_map[exp_name]

    all_y_together_df = pd.DataFrame()

    for code_smell_name, df in data_map.items():
        target_column = targets_map[code_smell_name]
        evaluate_code_smell(exp_name, code_smell_name, df, target_column, results_data_map)

        # Explicitly create a copy of the df
        y_df = df.copy()

        # Renaming columns
        y_df.rename(columns={'is_' + code_smell_name: 'y_pred', 'llm_classification': 'y_true'}, inplace=True)

        # Appending all rows from y_df to all_y_together_df
        all_y_together_df = pd.concat([all_y_together_df, y_df], ignore_index=True)

    # calling evaluate_code_smell for the all_y_together_df
    evaluate_code_smell(exp_name, "ALL", all_y_together_df, "y_true", results_data_map, "y_pred")

    print('Summary')
    print(results_data_map[exp_name])


def transform_results_to_table(results_data_map):
    """
    Transforms the RESULTS_DATA_MAP dictionary into the format of Table II.
    """
    rows = []
    for exp, df in results_data_map.items():
        for code_smell, metrics in df.iterrows():
            rows.append({
                "Code Smell": code_smell.replace("_", " ").title(),
                "Metric": "F1-Score",
                "RQ": exp,
                "Value": metrics['f1_score']
            })
            rows.append({
                "Code Smell": code_smell.replace("_", " ").title(),
                "Metric": "AUC",
                "RQ": exp,
                "Value": metrics['auc_score']
            })
            rows.append({
                "Code Smell": code_smell.replace("_", " ").title(),
                "Metric": "Accuracy",
                "RQ": exp,
                "Value": metrics['accuracy']
            })

    table_df = pd.DataFrame(rows)
    pivot_table = table_df.pivot_table(index=["Code Smell", "Metric"], columns="RQ", values="Value")
    return pivot_table


def plot_metrics_for_code_smell(summary_table, code_smell):
    """
    Plots the evolution of metrics along research questions for a specific code smell.
    """
    df_long = pd.melt(summary_table.reset_index(),
                      id_vars=['Code Smell', 'Metric'],
                      var_name='RQ',
                      value_name='Value')
    df_long_filtered = df_long[df_long['Code Smell'] == code_smell].copy()
    df_long_filtered.loc[:, 'RQ'] = pd.Categorical(
        df_long_filtered['RQ'], categories=['EXP1', 'EXP2', 'EXP3'], ordered=True
    )
    plt.figure(figsize=(10, 6))
    for metric in df_long_filtered['Metric'].unique():
        subset = df_long_filtered[df_long_filtered['Metric'] == metric].dropna(subset=['Value'])
        plt.plot(subset['RQ'], subset['Value'], label=f"{metric}")
    plt.xlabel('Research Question (RQ)')
    plt.ylabel('Metric Value')
    plt.title(f'Evolution of Metrics along Research Questions (Code Smell: {code_smell.upper()})')
    plt.xticks(rotation=45)
    plt.legend(title='Metric', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()
    print("\n")


def find_best_results(summary_table):
    """
    Finds the best results for each code smell and metric across all RQs.
    """
    best_results = []
    for code_smell in summary_table.index.get_level_values('Code Smell').unique():
        for metric in summary_table.index.get_level_values('Metric').unique():
            try:
                subset = summary_table.loc[(code_smell, metric), :]
                best_exp = subset.idxmax()
                best_value = subset.max()
                best_results.append({
                    'Code Smell': code_smell,
                    'Metric': metric,
                    'Best RQ': best_exp,
                    'Best Value': best_value
                })
            except (ValueError, KeyError):
                print(f"No data found for {code_smell} and {metric}")
                continue
    best_results_df = pd.DataFrame(best_results)
    return best_results_df


def find_best_exp_for_metric(df, code_smell, metric):
    """
    Finds the best RQ for a given code smell and metric by iterating over the DataFrame.
    """
    best_exp = None
    best_value = float('-inf')

    def _compare_strings(s1, s2, case_insensitive=True):
        s1 = str(s1)
        s2 = str(s2)
        if case_insensitive:
            return s1.lower() == s2.lower()
        else:
            return s1 == s2

    for _, row in df.iterrows():
        if _compare_strings(row['Code Smell'], code_smell) and _compare_strings(row['Metric'], metric):
            if row['Best Value'] > best_value:
                best_exp = row['Best RQ']
                best_value = row['Best Value']
    return best_exp


def analyze_errors(best_experiment_map):
    """
    Analyzes errors for the best experiment map.
    """
    all_errors_df = pd.DataFrame()
    for code_smell_name, df in best_experiment_map.items():
        target_col = 'is_' + code_smell_name
        y_true = df[target_col].astype(str)
        y_pred = df['llm_classification'].astype(str)
        errors_df = df[y_true != y_pred].copy()
        errors_df['code_smell'] = code_smell_name
        errors_df['y_true'] = df[target_col]
        errors_df['y_pred'] = df['llm_classification']
        keep_cols = ['code_smell', 'y_true', 'y_pred']
        if 'class_source_code' in errors_df.columns:
            keep_cols.append('class_source_code')
        if 'method_source' in errors_df.columns:
            keep_cols.append('method_source')
        errors_df = errors_df[keep_cols]
        all_errors_df = pd.concat([all_errors_df, errors_df], ignore_index=True)
    return all_errors_df

