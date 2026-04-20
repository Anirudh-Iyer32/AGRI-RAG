from openai import OpenAI

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key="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"
)

def generate_answer_openrouter(prompt):
    response = client.chat.completions.create(
        model="mistralai/mixtral-8x7b-instruct",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content