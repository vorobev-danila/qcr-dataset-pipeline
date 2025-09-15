from openai import OpenAI
from typing import Optional
from src.models import SemanticCheckResult

base_url = "http://localhost:8555/v1"
client = OpenAI(base_url=base_url, api_key="EMPTY")


def is_meaningfully_different(question: str, chosen: str, rejected: str) -> Optional[bool]:
    """
    Проверяет, отличаются ли два ответа по смыслу.
    Возвращает True, если ответы разные, False если смысл тот же, None при ошибке.
    """
    try:
        with open("prompts/compare_prompt.txt", "r", encoding="utf-8") as f:
            template = f.read()
        prompt = template.format(question=question, chosen=chosen, rejected=rejected)
        # print(prompt)
    except Exception as e:
        print(f"Ошибка при чтении/формировании промпта для проверки смысла: {e}")
        return None

    try:
        response = client.beta.chat.completions.parse(
            model="Qwen/Qwen3-14b",
            messages=[
                {"role": "system", "content": ""},
                {"role": "user", "content": prompt}
            ],
            response_format=SemanticCheckResult,  # проверка через Pydantic
            temperature=0.7,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        parsed: SemanticCheckResult = response.choices[0].message.parsed
        result_text = parsed.result.strip().upper()

        # result_text = response.result.strip().upper()
        if result_text == "YES":
            return True
        elif result_text == "NO":
            return False
        else:
            print(f"Неожиданный ответ модели: {result_text}")
            return None

    except Exception as e:
        print(f"Ошибка при отправке запроса для проверки смысла: {e}")
        return None
