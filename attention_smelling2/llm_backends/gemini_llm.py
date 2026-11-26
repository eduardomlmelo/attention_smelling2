"""
Gemini LLM backend configuration.
"""

import os
import requests
import json
from typing import Any, Dict, List, Optional, Union
from functools import lru_cache
from .base import LLMBackend

class gemini_llm(LLMBackend):

    def __init__(self, api_key: str, model: str):
        """
        Initialize Gemini backend.
        
        Args:
            api_key (str): The Gemini API key for authentication.
        """
        self.api_key = api_key
        self.model = model

    def get_type(self) -> str:
        return "gemini"
    
    def call(
        self,
        user_msg: str,
        context: Optional[str] = None,
        response_as_json: bool = True,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        timeout: int = 500,
        max_output_tokens: Optional[int] = None,
        max_output_tokens_cap: int = 8192,
    ) -> Union[Dict[str, Any], requests.Response]:
        """
        Call the Gemini API using the newest pattern.

        Args:
            user_msg: The user prompt to send to the model.
            context: Optional high-level instructions / system context.
            model: Model name (e.g., "gemini-1.5-pro").
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            frequency_penalty: Frequency penalty for repeated tokens.
            presence_penalty: Presence penalty to encourage new topics.
            response_as_json: If True, return response.json(); otherwise return the raw requests.Response.
            timeout: HTTP request timeout in seconds.
            max_output_tokens: Desired max_output_tokens.
            max_output_tokens_cap: Upper safety cap for max_output_tokens.
        """

        
        gemini_url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent?key={self.api_key}"


        headers = {
            "Content-Type": "application/json",
        }


        if os.environ.get("MOCK_OPENAI", "false").lower() == "true":
            return {
                "output_text": "NO_SMELL",
                "model": self.model,
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5
                },
                "_debug_prompt": [],
                "_debug_payload": {}
            }


        # Inicializa o payload
        payload = {}

        # 1. Define o contexto como Instrução de Sistema (System Instruction)
        # Isso fica fora da lista 'contents'
        if context:
            payload["system_instruction"] = {
                "parts": [{"text": context}]
            }

        # 2. Define a mensagem do usuário (Apenas uma, contendo o código a ser analisado, por exemplo)
        payload["contents"] = [
            {
                "role": "user", 
                "parts": [{"text": user_msg}]
            }
        ]

        # 3. Configurações de geração (Exatamente como você fez)
        payload["generationConfig"] = {
            "temperature": temperature if temperature is not None else 0.3,
            "topP": top_p if top_p is not None else 0.9,
            "maxOutputTokens": min(max_output_tokens or 4096, max_output_tokens_cap),
        }

        # 4. Estruturação do JSON
        if response_as_json:
            payload["generationConfig"]["responseMimeType"] = "application/json"
            payload["generationConfig"]["responseSchema"] = {
                "type": "object",
                "properties": {
                    "classification": {
                        "type": "string",
                        "enum": ["True", "False"] 
                    }
                },
                "required": ["classification"]
            }

        response = requests.post(
            gemini_url,
            headers=headers,
            json=payload,
            timeout=timeout,
        )

        if not response.ok:
            print(f"\n[ERRO] Gemini API retornou erro {response.status_code}")
            print(f"URL: {gemini_url}")

            try:
                error_details = response.json()
                print(f"Detalhes do erro: {json.dumps(error_details, indent=2)}")

            except:
                print(f"Resposta: {response.text}")

        response.raise_for_status()
        response_json = response.json()

        # Tratamento de resposta da API Gemini
        if "candidates" in response_json and response_json["candidates"]:
            candidate = response_json["candidates"][0]
            if "content" in candidate and "parts" in candidate["content"]:
                output_text = candidate["content"]["parts"][0]["text"]
            else:
                output_text = ""
        else:
            output_text = ""

        # Normalizar para o formato esperado pelos experimentos
        normalized_response = {
            "output_text": output_text,
            "model": self.model,
            "usage": {
                "input_tokens": response_json.get("usageMetadata", {}).get("promptTokenCount", 0),
                "output_tokens": response_json.get("usageMetadata", {}).get("candidatesTokenCount", 0),
            }
        }

        # Adicionar informações de debug
        normalized_response["_debug_prompt"] = payload.get("contents", [])
        normalized_response["_debug_payload"] = payload

        return normalized_response
    
