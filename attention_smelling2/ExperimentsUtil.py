"""Prompt builders and metric definitions for DACOSx (attention_smelling2) experiments."""

from __future__ import annotations

from attention_smelling2 import LONG_LIST_KEY, LONG_METHOD_KEY, MULTI_ABSTRACTION_KEY
from attention_smelling2.DataPreparation import CLASS_METRICS, METHOD_METRICS

CODE_SMELL_DEFINITIONS: dict[str, str] = {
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

METRICS_DESCR_MAP: dict[str, str] = {
    "NOP_method": "NOP (Number of Parameters): Measures the number of parameters a method has. High NOP can indicate a long method, often leading to difficulty in understanding and maintaining the code.",
    "CC_method": "CC (Cyclomatic Complexity): Represents the complexity of a method by counting the number of linearly independent paths. High CC suggests a method with many conditional branches, which can be error-prone and harder to test.",
    "LOC_method": "LOC (Lines of Code): Counts the number of lines in a class or method. Higher LOC often signals complexity and can indicate the need for refactoring.",
    "NOAM_type": "NOAM_type (Number of Added Methods - type level): Counts the methods a class adds compared to its parent classes.",
    "NOM_type": "NOM_type (Number of Methods - type level): Counts all methods in a class, useful in assessing overall class complexity.",
    "FANIN_type": "FANIN (Number of Classes Calling - type level): Counts the number of classes that directly interact with a type.",
    "FANOUT_type": "FANOUT (Number of Classes Called - type level): Counts the number of distinct classes that a type directly depends on or invokes.",
    "DIT_type": "DIT_type (Depth of Inheritance Tree - type level): Measures how deep a class is in the inheritance hierarchy.",
    "LOC_type": "LOC_type (Lines of Code - type level): Counts the lines of code at the type level, helping assess class size and complexity.",
    "WMC_type": "WMC_type (Weighted Methods per Class - type level): Calculates a cumulative complexity score by adding the complexity of each method.",
    "LCOM5_type": "LCOM5_type (Lack of Cohesion in Methods - type level): Measures the lack of relatedness between methods within a class.",
}


def gen_exp1_context() -> str:
    """Generate baseline mention-based prompt for EXP1."""
    return """The list below presents common code smells (aka bad smells). I need to check if the Java code provided at the end of the input contains at least one of them.
   * Long Method
   * Multifaceted Abstraction
   * Long Parameter List
   Could you please identify which smells occur in the following code? However, do not describe the smells, just list them.
   Please start your answer with “YES I found bad smells” when you find any bad smell. Otherwise, start your answer with “NO, I did not find any bad smell”.
   When you start to list the detected bad smells, always put in your answer “the bad smells are:” amongst the text your answer and always separate it in this format: 1. Long method, 2. Multifaceted abstraction ...
   """


def gen_exp2_context(code_smell_name: str) -> str:
    """Generate specialized definition prompt for EXP2."""
    code_smell_definition = CODE_SMELL_DEFINITIONS[code_smell_name]
    code_smell_level = "class" if code_smell_name == MULTI_ABSTRACTION_KEY else "method"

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


def gen_exp3_context(code_smell_name: str) -> str:
    """Generate specialized + code metrics prompt for EXP3."""
    code_smell_definition = CODE_SMELL_DEFINITIONS[code_smell_name]
    code_smell_level = "class" if code_smell_name == MULTI_ABSTRACTION_KEY else "method"
    relevant_metrics = CLASS_METRICS if code_smell_level == "class" else METHOD_METRICS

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
    **In your response, consider the following definitions for the metrics:**
"""
    for metric in relevant_metrics:
        if metric in METRICS_DESCR_MAP:
            context += f" - {metric}: {METRICS_DESCR_MAP[metric]}\n"
    return context


def gen_exp4_context(code_smell_name: str) -> str:
    """Generate tuned prompt for EXP4 (same prompt structure as EXP3)."""
    return gen_exp3_context(code_smell_name)


def gen_context(exp: str, code_smell_name: str) -> str:
    """Dispatch prompt context by experiment ID."""
    if exp == "EXP1":
        return gen_exp1_context()
    if exp == "EXP2":
        return gen_exp2_context(code_smell_name)
    if exp == "EXP3":
        return gen_exp3_context(code_smell_name)
    if exp == "EXP4":
        return gen_exp4_context(code_smell_name)
    raise ValueError(f"Invalid experiment '{exp}'. Expected one of EXP1..EXP4.")
