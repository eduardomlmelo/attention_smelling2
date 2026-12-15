"""Prompt builders and metric descriptions extracted from SBES25 Crowdsmelling study."""

from __future__ import annotations

from crowdsmelling import FEATURE_ENVY_KEY, GOD_CLASS_KEY, LONG_METHOD_KEY

CODE_SMELL_DEFINITIONS: dict[str, str] = {
    LONG_METHOD_KEY: """
    - Being excessively long.
    - Performing multiple tasks or having multiple responsibilities.
    - Having high complexity due to nested structures (loops, conditionals).
    - Being hard to understand, maintain, or extend.
    Ideally, a method should focus on a single responsibility.
    """,
    GOD_CLASS_KEY: """
    - Accumulating too many responsibilities, often having a large number of methods and attributes.
    - Managing multiple, unrelated functionalities within a single class.
    - Poor cohesion and high dependency on other classes, making it difficult to maintain and extend.
    - Violating the Single Responsibility Principle (SRP).
    Ideally, a class should focus on a single, well-defined responsibility.
    """,
    FEATURE_ENVY_KEY: """
    - A method that accesses and relies heavily on the data and functions of another class rather than its own.
    - Displaying more interest in the members of other classes, which suggests that it might be better placed in the other class.
    - Performing operations on another class’s attributes or methods, indicating a possible misplacement of the method.
    Ideally, a method should focus on the data and functions within its own class.
    """,
}

METRICS_DESCR_MAP: dict[str, str] = {
    "NOP_method": "NOP (Number of Parameters): Measures the number of parameters a method has. High NOP can indicate a complex method, often leading to difficulty in understanding and maintaining the code.",
    "CC_method": "CC (Cyclomatic Complexity): Represents the complexity of a method by counting the number of linearly independent paths. High CC suggests a method with many conditional branches, which can be error-prone and harder to test.",
    "ATFD_method": "ATFD (Access to Foreign Data): Refers to the number of accesses to attributes of other classes. A high ATFD may indicate a 'Feature Envy' smell, where a class relies heavily on data from other classes.",
    "FDP_method": "FDP (Foreign Data Providers): Counts the unique classes from which a class accesses data. High FDP suggests excessive dependence on external data, reducing encapsulation.",
    "CM_method": "CM (Coupling Metric): Measures the degree to which a class is dependent on other classes. High coupling often makes code changes more complex, as multiple classes may be affected by modifications.",
    "MAXNESTING_method": "MAXNESTING (Maximum Nesting Level): Represents the maximum depth of nested conditional or looping constructs. High MAXNESTING can make code difficult to read and debug.",
    "LOC_method": "LOC (Lines of Code): Counts the number of lines in a class or method. Higher LOC often signals complexity and can indicate the need for refactoring.",
    "CYCLO_method": "CYCLO (Cyclomatic Complexity): Another measure of complexity that counts independent paths, often used at the method level. High values can complicate testing and maintenance.",
    "NMCS_method": "NMCS (Number of Methods in a Class): Counts the methods in a class. High NMCS may indicate a 'God Class' smell, where a class has too many responsibilities.",
    "NOLV_method": "NOLV (Number of Local Variables): Counts the local variables in a method. High NOLV can make methods difficult to understand and maintain.",
    "MaMCL_method": "MaMCL (Maximum Method Complexity Level): Refers to the highest complexity level among methods in a class, often used to gauge the complexity of the most complex method.",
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
    "FANOUT_type": "FANOUT (Number of Classes Called - type level): Counts the number of classes a type interacts with directly. High FANOUT can lead to high coupling, which increases maintenance complexity.",
    "NOMNAMM_type": "NOMNAMM (Number of Methods per Number of Accessed Methods per Method - type level): A ratio that indicates how often a type's methods interact with others, useful for gauging interdependencies within a type.",
    "NOA_type": "NOA (Number of Attributes - type level): Counts the total number of attributes in a class. High NOA can indicate a complex class with many responsibilities, potentially leading to a 'God Class' smell.",
    "NIM_type": "NIM (Number of Inherited Methods - type level): Counts the methods inherited from parent classes. High NIM can indicate a deep inheritance hierarchy, which may complicate understanding and maintenance.",
    "DIT_type": "DIT_type (Depth of Inheritance Tree - type level): Measures how deep a class is in the inheritance hierarchy. High values can make it difficult to understand the class’s behavior, as it depends on multiple ancestor classes.",
    "LOC_type": "LOC_type (Lines of Code - type level): Counts the lines of code at the type level, helping assess class size and complexity, often used to gauge the overall weight of a type.",
    "LOCNAMM_type": "LOCNAMM_type (Lines of Code per Number of Accessed Methods per Method - type level): Average LOC for each accessed method, helping determine if complex methods interact heavily with others.",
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
    "isStatic_method": "isStatic_method: Indicates if the method is static, meaning it can be called without an instance of the class.",
}


def gen_exp1_context() -> str:
    """Generate baseline mention-based prompt for EXP1."""
    return """The list below presents common code smells (aka bad smells). I need to check if the Java code provided at the end of the input contains at least one of them.
   * God Class
   * Feature Envy
   * Long Method
   Could you please identify which smells occur in the following code? However, do not describe the smells, just list them.
   Please start your answer with “YES I found bad smells” when you find any bad smell. Otherwise, start your answer with “NO, I did not find any bad smell”.
   When you start to list the detected bad smells, always put in your answer “the bad smells are:” amongst the text your answer and always separate it in this format: 1. Long method, 2. Feature envy ...
   """


def gen_exp2_context(code_smell_name: str) -> str:
    """Generate specialized definition prompt for EXP2."""
    code_smell_definition = CODE_SMELL_DEFINITIONS[code_smell_name]
    code_smell_level = "class" if code_smell_name == GOD_CLASS_KEY else "method"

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
    code_smell_level = "class" if code_smell_name == GOD_CLASS_KEY else "method"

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
    for metric, description in METRICS_DESCR_MAP.items():
        context += f" - {metric}: {description}\n"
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
