import os
import pytest

from shared.backends import LLMRequest, create_backend
from shared.config import LLMConfig


@pytest.mark.integration
def test_call_openai_api_integration():
    """Real integration test calling OpenAI through shared.backends."""
    if not os.environ.get("AS_OPENAI_API_TOKEN"):
        pytest.fail("AS_OPENAI_API_TOKEN not set in environment — set it to run the integration test")

    backend = create_backend(LLMConfig(backend="openai", model="gpt-4o-mini", max_output_tokens=32))
    response = backend.generate(
        LLMRequest(user_prompt="Hello from integration test", system_prompt="integration test")
    )
    assert response.status == "ok"
    assert isinstance(response.text, str) and len(response.text) > 0
