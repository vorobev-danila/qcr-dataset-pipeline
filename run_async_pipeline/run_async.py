"""
Асинхронный pipeline с батчами:
- Промпты не меняем (каждый запрос = один вопрос/пара).
- Данные делятся на батчи.
- Внутри батча запросы выполняются асинхронно параллельно с ограничением.
- Батчи обрабатываются последовательно.
- После каждого батча результаты дозаписываются в JSONL-файл.
- Добавлены таймауты, ретраи и улучшенное логирование.
"""

# python run_async.py --batch-size 50 --max-concurrent 20 --timeout 30

import argparse
import asyncio
import json
import logging
from typing import Optional, List, Dict, Any
from asyncio import Semaphore
from tqdm import tqdm
import time

from openai import OpenAI
from src.models import QAPair, QCRPair, RejectedAnswer, SemanticCheckResult
import config

# --- Настройка логирования -------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("pipeline.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- Конфигурация ---------------------------------------------------------
BASE_URL = "http://localhost:8555/v1"
API_KEY = "EMPTY"
BATCH_SIZE_DEFAULT = 50
MAX_CONCURRENT_REQUESTS = 10  # Максимум одновременных запросов
REQUEST_TIMEOUT = 15.0  # Таймаут на один запрос в секундах
MAX_RETRIES = 3  # Максимум попыток для одного запроса
RETRY_DELAY = 2.0  # Задержка между попытками в секундах

# Глобальные переменные для управления concurrent запросами
request_semaphore = None
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# Загрузка промптов
try:
    with open("../prompts/rejected_prompt.txt", "r", encoding="utf-8") as f:
        REJECTED_PROMPT_TEMPLATE = f.read()
    logger.info("Промпт для rejected ответов загружен успешно")
except Exception as e:
    logger.error(f"Ошибка загрузки rejected промпта: {e}")
    raise

try:
    with open("../prompts/compare_prompt.txt", "r", encoding="utf-8") as f:
        COMPARE_PROMPT_TEMPLATE = f.read()
    logger.info("Промпт для сравнения ответов загружен успешно")
except Exception as e:
    logger.error(f"Ошибка загрузки compare промпта: {e}")
    raise


# ----------------- Синхронные функции с ретраями --------------------------
def _generate_rejected_sync(question: str) -> Optional[RejectedAnswer]:
    """Синхронная функция генерации rejected ответа с ретраями"""
    for attempt in range(MAX_RETRIES):
        try:
            prompt = REJECTED_PROMPT_TEMPLATE.format(question=question)
            response = client.beta.chat.completions.parse(
                model="Qwen/Qwen3-14b",
                messages=[{"role": "user", "content": prompt}],
                response_format=RejectedAnswer,
                temperature=0.7,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            return response.choices[0].message.parsed

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                logger.warning(f"Попытка {attempt + 1}/{MAX_RETRIES} failed for rejected: {e}")
                time.sleep(RETRY_DELAY)
            else:
                logger.error(f"Все попытки failed для rejected: {e}")
                return None
    return None


def _is_meaningfully_different_sync(question: str, chosen: str, rejected_text: str) -> Optional[bool]:
    """Синхронная функция сравнения ответов с ретраями"""
    for attempt in range(MAX_RETRIES):
        try:
            prompt = COMPARE_PROMPT_TEMPLATE.format(
                question=question,
                chosen=chosen,
                rejected=rejected_text
            )
            response = client.beta.chat.completions.parse(
                model="Qwen/Qwen3-14b",
                messages=[{"role": "user", "content": prompt}],
                response_format=SemanticCheckResult,
                temperature=0.7,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            parsed: SemanticCheckResult = response.choices[0].message.parsed
            val = parsed.result.strip().upper()

            if val == "YES":
                return True
            elif val == "NO":
                return False
            else:
                logger.warning(f"Неожиданный ответ от модели: {val}")
                return None

        except Exception as e:
            if attempt < MAX_RETRIES - 1:
                logger.warning(f"Попытка {attempt + 1}/{MAX_RETRIES} failed для compare: {e}")
                time.sleep(RETRY_DELAY)
            else:
                logger.error(f"Все попытки failed для compare: {e}")
                return None
    return None


# ----------------- Асинхронные обёртки с таймаутами -----------------------
async def run_blocking_with_timeout(func, *args) -> Any:
    """
    Асинхронная обёртка для синхронных функций с таймаутом и ограничением concurrent
    """
    async with request_semaphore:
        try:
            loop = asyncio.get_running_loop()
            # Выполняем функцию с таймаутом
            result = await asyncio.wait_for(
                loop.run_in_executor(None, func, *args),
                timeout=REQUEST_TIMEOUT
            )
            return result
        except asyncio.TimeoutError:
            logger.warning(f"Таймаут выполнения функции {func.__name__}")
            return None
        except Exception as e:
            logger.error(f"Ошибка в {func.__name__}: {e}")
            return None


async def process_item(item: dict) -> Optional[dict]:
    """
    Обработка одного элемента данных с полным пайплайном
    """
    try:
        # Валидация входных данных
        qa = QAPair(**item)
    except Exception as e:
        logger.error(f"Ошибка валидации QAPair: {e}")
        return None

    # Шаг 1: Генерация rejected ответа
    rejected = await run_blocking_with_timeout(_generate_rejected_sync, qa.question)
    if not rejected or not rejected.answer:
        logger.warning(f"Не удалось сгенерировать rejected ответ для вопроса: {qa.question[:100]}...")
        return None

    # Шаг 2: Проверка семантического различия
    is_diff = await run_blocking_with_timeout(
        _is_meaningfully_different_sync,
        qa.question,
        qa.answer,
        rejected.answer
    )

    if is_diff is None:
        logger.warning(f"Не удалось проверить семантическое различие для вопроса: {qa.question[:100]}...")
        return None

    if is_diff:
        # Создание итоговой пары
        pair = QCRPair(question=qa.question, chosen=qa.answer, rejected=rejected.answer)
        logger.info(f"Успешно обработан вопрос: {qa.question[:100]}...")
        return pair.dict()
    else:
        logger.info(f"Ответы не отличаются семантически: {qa.question[:100]}...")
        return None


async def process_batch(batch_items: List[dict], f_out, pbar) -> None:
    """
    Обработка батча элементов асинхронно
    """
    start_time = time.time()
    batch_size = len(batch_items)
    logger.info(f"Начало обработки батча из {batch_size} элементов")

    try:
        # Создаем задачи для всех элементов батча
        tasks = [asyncio.create_task(process_item(item)) for item in batch_items]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        successful = 0
        # Обрабатываем результаты
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.error(f"Ошибка обработки элемента {i}: {result}")
            elif result:
                # Записываем успешный результат
                f_out.write(json.dumps(result, ensure_ascii=False) + "\n")
                f_out.flush()
                successful += 1

            # Обновляем прогресс для каждого элемента
            pbar.update(1)
            pbar.set_postfix({
                'success': f'{successful}/{batch_size}',
                'batch_time': f'{time.time() - start_time:.1f}s'
            })

        logger.info(f"Батч завершен: {successful}/{batch_size} успешно, время: {time.time() - start_time:.1f}s")

    except Exception as e:
        logger.error(f"Критическая ошибка обработки батча: {e}")
        # Помечаем все элементы батча как обработанные
        pbar.update(batch_size)


async def build_qcr_dataset_async(batch_size: int) -> None:
    """
    Основная функция построения датасета
    """
    global request_semaphore

    logger.info(f"Запуск pipeline с batch_size={batch_size}, max_concurrent={MAX_CONCURRENT_REQUESTS}")

    try:
        # Загрузка данных
        with open(config.DATA_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.info(f"Загружено {len(data)} элементов из {config.DATA_PATH}")

    except Exception as e:
        logger.error(f"Ошибка загрузки данных: {e}")
        return

    # Разделение на батчи
    batches = [data[i:i + batch_size] for i in range(0, len(data), batch_size)]
    logger.info(f"Создано {len(batches)} батчей")

    # Инициализация прогресс-бара
    pbar = tqdm(total=len(data), desc="Обработка элементов", unit="item")

    try:
        # Открытие файла для записи результатов
        with open(config.OUTPUT_PATH, "a", encoding="utf-8") as f_out:
            # Последовательная обработка батчей
            for i, batch in enumerate(batches):
                logger.info(f"Обработка батча {i + 1}/{len(batches)}")
                await process_batch(batch, f_out, pbar)

    except Exception as e:
        logger.error(f"Критическая ошибка во время выполнения pipeline: {e}")
    finally:
        pbar.close()

    logger.info(f"✅ Готовый датасет сохранён в {config.OUTPUT_PATH}")


# ----------------------------- CLI ---------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Асинхронный pipeline для создания QCR датасета")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE_DEFAULT,
                        help="Размер батча для обработки")
    parser.add_argument("--max-concurrent", type=int, default=MAX_CONCURRENT_REQUESTS,
                        help="Максимальное количество одновременных запросов")
    parser.add_argument("--timeout", type=float, default=REQUEST_TIMEOUT,
                        help="Таймаут на один запрос в секундах")

    args = parser.parse_args()

    # Инициализация глобальных параметров
    request_semaphore = Semaphore(args.max_concurrent)
    MAX_CONCURRENT_REQUESTS = args.max_concurrent
    REQUEST_TIMEOUT = args.timeout

    logger.info(f"Конфигурация: batch_size={args.batch_size}, "
                f"max_concurrent={args.max_concurrent}, "
                f"timeout={args.timeout}s")

    # Запуск основного pipeline
    try:
        asyncio.run(build_qcr_dataset_async(batch_size=args.batch_size))
    except KeyboardInterrupt:
        logger.info("Pipeline прерван пользователем")
    except Exception as e:
        logger.error(f"Неожиданная ошибка: {e}")