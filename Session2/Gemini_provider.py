
from google import genai
from base import LLmProvider

class GeminiProvider(LLmProvider):

    def __init__(self, api_key):
        self.client = genai.Client(api_key=api_key)

    def generate_response(self, prompt: str) -> str:
        response = self.client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=prompt
        )
        return response.text
