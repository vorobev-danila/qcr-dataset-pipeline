import json
from tqdm import tqdm
from src.models import QAPair, QCRPair
from src.rejected import generate_rejected
from src.semantic_check import is_meaningfully_different
from src import config

def build_qcr_dataset():
    # читаем исходный json
    with open(config.DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    output = []

    for item in tqdm(data, desc="Processing"):
        qa = QAPair(**item)

        rejected = generate_rejected(qa.question)

        # проверка на отличие
        if not is_meaningfully_different(question=qa.question, chosen=qa.answer, rejected=rejected):
            continue  # если одинаковые по смыслу — пропускаем

        pair = QCRPair(
            question=qa.question,
            chosen=qa.answer,
            rejected=rejected.answer
        )
        output.append(pair.dict())

    # сохраняем результат
    with open(config.OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"✅ Готовый датасет сохранён в {config.OUTPUT_PATH}")