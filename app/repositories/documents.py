"""documents: nearest-passage search with pgvector.

The SQL it compiles to is in the "SQL" tab of https://medicalchatbot.demos.davieldev.com/database#sql
"""

from typing import NamedTuple

import numpy as np
from sqlalchemy import func, select

from app.core.models import Document, ProcessedData, RawData
from app.repositories.base import BaseRepository


class Candidate(NamedTuple):
    """A passage the vector search found, before the cross-encoder scores it."""

    content: str
    similarity: float | None  # 1 - cosine distance: 1.0 points the same way, 0.0 is unrelated
    condition: str | None  # the page it came from; None once that page's processed row is gone
    url: str | None = None  # that page's address, as the scraper saved it


class DocumentRepository(BaseRepository):
    model = Document

    def nearest(self, query_vector: np.ndarray, limit: int) -> list[Candidate]:
        """The `limit` passages closest in meaning, closest first."""
        distance = Document.embedding.cosine_distance(query_vector)
        query = (
            select(
                Document.content,
                (1 - distance).label("similarity"),
                ProcessedData.condition_name.label("condition"),
                RawData.content["url"].astext.label("url"),
            )
            .outerjoin(ProcessedData, Document.processed_data_id == ProcessedData.id)
            .outerjoin(RawData, ProcessedData.raw_data_id == RawData.id)
            .order_by(distance)
            .limit(limit)
        )
        return [Candidate._make(row) for row in self._rows(query)]

    def passage_counts_by_condition(self) -> dict[str, int]:
        """How many passages each condition has (used by the retrieval evaluation's recall)."""
        query = (
            select(ProcessedData.condition_name, func.count())
            .join(Document, Document.processed_data_id == ProcessedData.id)
            .group_by(ProcessedData.condition_name)
        )
        return dict(self._rows(query))

    def contents_of(self, condition: str) -> list[str]:
        """The text of every passage from one condition's page (used by the grounding evaluation
        to check its cases against what the page really says)."""
        query = (
            select(Document.content)
            .join(ProcessedData, Document.processed_data_id == ProcessedData.id)
            .where(ProcessedData.condition_name == condition)
        )
        return self._scalars(query)
