import pandas as pd
import time
import os
import requests
import re
import json
from functools import lru_cache, wraps
from typing import Any, Dict, List, Optional, Union
from llm_backends import LLMBackend, gemini_llm, openai_llm, llm_local


# Some utility keys and functions
LONG_METHOD_KEY = 'long_method'
MULTI_ABSTRACTION_KEY = 'multifaceted_abstraction'
LONG_LIST_KEY = 'long_parameter_list'


# some utility functions
def load_csv_from_google_drive(csv_path) -> pd.DataFrame:
  """
  Loads a CSV file from Google Drive into a pandas DataFrame using the csv_path.
  It automatically converts 'view' links to 'direct download' links.
  
  Args:
      csv_path: The link of a Google Drive document or local path.
  Returns:
      A pandas DataFrame containing the CSV data.
  """
  
  # Verifica se é uma URL do Google Drive
  if "drive.google.com" in csv_path:
      # Tenta extrair o ID do arquivo usando Expressão Regular (Regex)
      # Procura por padrões como /d/ID_DO_ARQUIVO/
      file_id_match = re.search(r'/d/([a-zA-Z0-9_-]+)', csv_path)
      
      if file_id_match:
          file_id = file_id_match.group(1)
          # Constrói a URL de download direto
          download_url = f'https://drive.google.com/uc?id={file_id}&export=download'
          print(f"Downloading CSV from Google Drive (Direct URL): {download_url}")
          return pd.read_csv(download_url)
      else:
          print("Aviso: URL do Google Drive detectada, mas não foi possível extrair o ID. Tentando ler diretamente.")
  
  # Se não for Google Drive ou falhar a extração, tenta ler normal (pode ser arquivo local)
  print(f"Loading CSV from: {csv_path}")
  return pd.read_csv(csv_path)


def save_dfs_map_as_csv(df_map, output_dir):
  """Saves all DataFrames in a dictionary to CSV files.

  Args:
      df_map: A dictionary where keys are DataFrame names and values are pandas DataFrames.
      output_dir: The directory to save the CSV files to.
  """
  # if output_id doesn't exist, create it
  if not os.path.exists(output_dir):
    os.makedirs(output_dir)

  for df_key, df in df_map.items():
    if not isinstance(df, pd.DataFrame):
      print(f"* Value for key '{df_key}' is not a pandas DataFrame. Ignoring it.")
      continue
    csv_filename = os.path.join(output_dir, f"{df_key}.csv")
    df.to_csv(csv_filename, index=False)
    print(f"DataFrame '{df_key}' saved to '{csv_filename}'.")


def load_dfs_map_from_csv(csv_dir: str, df_map: dict):
  """
  Loads DataFrames from CSV files and updates the code_smells_df_map.

  Args:
      csv_dir: The directory containing the CSV files.
      df_map: A dictionary where keys are DataFrame names and values are pandas DataFrames.
  """
  # if output_id doesn't exist, return without do nothing
  if not os.path.exists(csv_dir):
    print(f"Directory '{csv_dir}' doesn't exist. Nothing to load.")
    return
  for filename in os.listdir(csv_dir):
      if filename.endswith(".csv"):
          code_smell_name = filename[:-4]  # Remove the .csv extension
          csv_path = os.path.join(csv_dir, filename)
          df = pd.read_csv(csv_path)
          df_map[code_smell_name] = df
          print(f"Loaded DataFrame '{code_smell_name}' from '{csv_path}'.")


def load_and_save_on_disk(path: str, data_map: dict):
  """ Decorator to load and save the data on disk. """
  def decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
      load_dfs_map_from_csv(csv_dir=path, df_map=data_map)
      result = func(*args, **kwargs)
      save_dfs_map_as_csv(df_map=data_map, output_dir=path)
      return result
    return wrapper
  return decorator


def estimate_number_of_tokens(_messages):
    """
    Estimates the number of tokens for the given messages.
    Args:
        _messages: The list of messages to estimate tokens for.
    Returns:
        The estimated number of tokens.
    """
    # counting the approximate number of tokens for the messages
    total_chars = 0
    for msg in _messages:
        total_chars += len(msg["content"])
    # estimated tokens per char is 0.25
    estimated_tokens = total_chars * 0.25
    # To avoid limits over time, we consider increasing the max tokens
    considered_max_tokens = int(estimated_tokens * 1.5)
    # print(f"Estimated number of tokens: {considered_max_tokens}")
    return min(considered_max_tokens, 16384)


def retry_until_true(max_retries=5, delay=1):
    """
    A decorator that retries the function until true is returned.

    Args:
    - max_retries (int): Maximum number of retries.
    - delay (int): Delay in seconds between retries.

    Returns:
    - Wrapper function with retry logic.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            retries = 0
            while retries < max_retries:
                result = func(*args, **kwargs)

                # Check the condition
                if result:
                    print("Condition satisfied. Exiting retry loop.")
                    return result

                print(f"Condition not met. Retrying {retries + 1}/{max_retries}...")
                retries += 1
                time.sleep(delay)

            print("Max retries reached. Exiting.")
            return result

        return wrapper
    return decorator


def run_if_condition(run_func, test_func, *args, **kwargs):
    """
    Runs the `run_func` only if `test_func` returns True.

    Args:
        run_func (function): The function to be run conditionally.
        test_func (function): The function to check the condition.
        *args: Positional arguments to pass to both functions.
        **kwargs: Keyword arguments to pass to both functions.

    Returns:
        The result of `run_func` if `test_func` is True, otherwise None.
    """
    if test_func(*args, **kwargs):
        print(f"Condition satisfied. Running '{run_func.__name__}'.")
        return run_func(*args, **kwargs)
    else:
        print(f"Condition not satisfied. Skipping '{run_func.__name__}'.")
        return None


@lru_cache(maxsize=250)
def call_openai_api(
    user_msg: str,
    context: Optional[str] = None,
    temperature: Optional[float] = None,
    top_p: Optional[float] = None,
    logprobs: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    response_as_json: bool = True,
    timeout: int = 500,
    max_output_tokens: Optional[int] = None,
    max_output_tokens_cap: int = 8192,
) -> Union[Dict[str, Any], requests.Response]:
    
    """
    Deprecated: Use openai_llm.call() instead.
    This function is kept for backward compatibility.
    """

    backend = openai_llm(os.environ.get("AS_OPENAI_API_TOKEN", ""))
    return backend.call(
        user_msg,
        context=context,
        temperature=temperature,
        top_p=top_p,
        logprobs=logprobs,
        reasoning_effort=reasoning_effort,
        response_as_json=response_as_json,
        timeout=timeout,
        max_completions_tokens=max_output_tokens,
        max_output_tokens_cap=max_output_tokens_cap,
    )


def call_llm(user_msg: str, llm_backend: LLMBackend, context: Optional[str] = None, 
             temperature=None, frequency_penalty=None, presence_penalty=None, top_p=None, logprobs=None, reasoning_effort=None,
             response_as_json: bool = True, max_output_tokens: Optional[int] = None):
    """
    Call an LLM service based on the provided backend configuration.
    
    Args:
        user_msg (str): The user prompt to send to the LLM.
        llm_backend (LLMBackend): The LLM backend instance (openai_llm or llm_local).
        context (Optional[str]): Optional system instructions or context.
        temperature: Sampling temperature (only supported for OpenAI).
        top_p: Nucleus sampling parameter (only supported for OpenAI).
        logprobs:
        reasoning_effort:
        response_as_json (bool): Whether to request JSON responses.
        max_output_tokens (Optional[int]): Maximum output tokens.
        model (str): Model name for OpenAI (default: "gpt-5.4").
    
    Returns:
        dict or requests.Response: The response from the LLM service.
    """
    
    if isinstance(llm_backend, openai_llm):
        return llm_backend.call(
            user_msg,
            context=context,
            temperature=temperature,
            frequency_penalty=frequency_penalty,
            presence_penalty=presence_penalty,
            top_p=top_p,
            logprobs=logprobs,
            reasoning_effort=reasoning_effort,
            response_as_json=response_as_json,
            max_completions_tokens=max_output_tokens
        )
    

    elif isinstance(llm_backend, llm_local):
        return llm_backend.call(user_msg, context=context)
    
    elif isinstance(llm_backend, gemini_llm):
        return llm_backend.call(
            user_msg,
            context=context,
            temperature=temperature,
            top_p=top_p,
            response_as_json=response_as_json,
            max_output_tokens=max_output_tokens
        )

    else:
        raise ValueError(f"Unknown LLM backend type: {type(llm_backend)}")


