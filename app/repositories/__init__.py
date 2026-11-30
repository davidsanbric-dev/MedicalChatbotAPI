"""The SQL, one repository per table. Other packages import these names from `app.repositories`;
modules in this package import each other directly."""

from app.repositories.chat_history import ChatHistoryRepository, PostgresChatHistory
from app.repositories.documents import Candidate, DocumentRepository
from app.repositories.handoffs import HandoffRepository
from app.repositories.processed_data import ProcessedDataRepository

__all__ = [
    "Candidate",
    "ChatHistoryRepository",
    "DocumentRepository",
    "HandoffRepository",
    "PostgresChatHistory",
    "ProcessedDataRepository",
]
