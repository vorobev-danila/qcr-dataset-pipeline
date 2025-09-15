from pydantic import BaseModel, RootModel
from typing import List

class QAPair(BaseModel):
    """Модель для пары задание-ответ"""
    question: str
    answer: str

class QCRPair(BaseModel):
    """Модель для пары задание-эталонный ответ-альтернативный ответ"""
    question: str
    chosen: str
    rejected: str

class QCRDataset(RootModel[List[QCRPair]]):
    """Коллекция пар QCRPair"""
    pass

class RejectedAnswer(BaseModel):
    """Модель для хранения сгенерированного плохого ответа"""
    answer: str

class SemanticCheckResult(BaseModel):
    """Результат проверки смысловой разницы (YES / NO)"""
    result: str  # должно быть "YES" или "NO"
