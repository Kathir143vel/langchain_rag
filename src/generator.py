"""Generation module using Groq."""
from typing import List  # <--- This was missing

from groq import Groq

from src.config import Config


class Generator:
    """Generates the final response using Groq."""

    def __init__(self):
        self.client = Groq(api_key=Config.GROQ_API_KEY)

    def generate(self, query: str, context: List[str], category: str) -> str:
        context_str = "\n\n".join(context)

        system_prompt = (
            "You are a helpful assistant. "
            "Answer the user's question based ONLY on the provided context. "
            "If the answer is not in the context, say 'I don't know'. "
            f"The query context is related to the '{category}' domain."
        )

        user_prompt = f"Context:\n{context_str}\n\n" f"Question: {query}\n\n" "Answer:"

        chat_completion = self.client.chat.completions.create(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=Config.LLM_MODEL_NAME,
            temperature=0.5,
        )

        return chat_completion.choices[0].message.content
