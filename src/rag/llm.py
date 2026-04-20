import os
from groq import Groq

def generate_answer(prompt):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))  # 🔥 move inside function

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content