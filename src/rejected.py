from openai import OpenAI
from typing import Optional
from src.models import RejectedAnswer




def generate_rejected(question: str) -> Optional[RejectedAnswer]:
    try:
        with open('prompts/rejected_prompt.txt', "r", encoding="utf-8") as f:
            template = f.read()
        prompt = template.format(question=question)
        # print(prompt)
    except Exception as e:
        print(f'Ошибка в построении промпта: {e}')
        return None
    try:
        base_url = "http://localhost:8555/v1"
        client = OpenAI(base_url=base_url, api_key="EMPTY")
        response = client.beta.chat.completions.parse(
            model="Qwen/Qwen3-14b",
            messages=[
                {"role": "system", "content": ""},
                {"role": "user", "content": prompt}
            ],
            response_format=RejectedAnswer,  # проверка через Pydantic
            temperature=0.7,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        return response.choices[0].message.parsed
    except Exception as e:
        print(f'Ошибка при отправке запроса к модели: {e}')
        return None

