
from openai import OpenAI
from base import LLmProvider


class OpenAIProvider(LLmProvider):

    def __init__(self, api_key):

        self.client = OpenAI(
            api_key=api_key,
            base_url="https://api.groq.com/openai/v1"
        )

    def generate_response(self, prompt: str) -> str:

        response = self.client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "user", "content": prompt}
            ]
        )

        return response.choices[0].message.content
