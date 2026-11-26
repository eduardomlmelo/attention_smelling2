import os
import pytest

from UtilitaryFunctions import call_openai_api


@pytest.mark.integration
def test_call_openai_api_integration():
    """Real integration test calling the OpenAI endpoint.

    This test requires `AS_OPENAI_API_TOKEN` to be present in the environment.
    If it's missing the test will explicitly fail with a helpful error message.
    """
    if not os.environ.get("AS_OPENAI_API_TOKEN"):
        pytest.fail("AS_OPENAI_API_TOKEN not set in environment — set it to run the integration test")
    # Ensure cache is clear so the call is actually executed
    call_openai_api.cache_clear()

    # A short prompt to keep the response small
    result = call_openai_api("Hello from integration test", context="integration test")

    # Basic sanity checks on the response
    assert isinstance(result, dict)
    # Either an 'id' or 'choices' key is expected from the Chat/Responses API
    assert "id" in result or "choices" in result
