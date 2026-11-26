"""
Local LLM backend configuration.
"""

import requests
from typing import Any, Dict, Optional
from .base import LLMBackend


class llm_local(LLMBackend):
    """
    Local LLM backend configuration.
    Stores the URL of a local LLM service (e.g., LM Studio).
    """
    def __init__(self, url: str, model: str = None):
        """
        Initialize local LLM backend.
        
        Args:
            url (str): The URL of the local LLM service endpoint.
            model (str): The model name to use with the local LLM service.
        """
        self.url = url
        self.model = model
    
    def get_type(self) -> str:
        return "local"
    
    def call(
        self,
        user_msg: str,
        context: Optional[str] = None,
        endpoint: str = "/v1/responses",
        timeout: int = 120,
        **kwargs
    ) -> Dict[str, Any]:

        full_url = self.url.rstrip("/") + endpoint

        # 🔹 1. Mantém estrutura igual API
        input_messages = []

        if context:
            input_messages.append({
                "role": "system",
                "content": context.strip()
            })

        input_messages.append({
            "role": "user",
            "content": user_msg.strip()
        })

        # 🔹 2. Serializa (prompt real enviado pro modelo)
        prompt = ""
        if context:
            prompt += f"{context.strip()}\n\n"
        prompt += user_msg.strip()

        # 🔹 3. Payload
        payload = {
            "model": self.model,
            "input": prompt,
        }

        payload.update(kwargs)

        try:
            response = requests.post(full_url, json=payload, timeout=timeout)
            response.raise_for_status()

            response_json = response.json()

            # 🔥 4. DEBUG (igual API + melhorado)
            response_json["_debug_prompt"] = input_messages
            response_json["_debug_serialized"] = prompt
            response_json["_debug_payload"] = payload

            return response_json

        except requests.exceptions.RequestException as e:
            print(f"[ERROR] Failed to call local LLM at {full_url}: {e}")
            return {
                "error": str(e),
                "_debug_prompt": input_messages,
                "_debug_serialized": prompt,
                "_debug_payload": payload
            }
