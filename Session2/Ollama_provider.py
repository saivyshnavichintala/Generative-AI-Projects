
import ollama
from base import LLmProvider

class OllamaProvider(LLmProvider):

    def __init__(self, model="llama3.2"):
        self.model = model

    def generate_response(self, prompt: str) -> str:
        response = ollama.generate(
            model=self.model,
            prompt=prompt
        )
        return response.response
