
from base import LLmProvider

class LLMClient:

    def __init__(self, provider: LLmProvider):
        self.provider = provider

    def generate_response(self, prompt: str) -> str:
        return self.provider.generate_response(prompt)
