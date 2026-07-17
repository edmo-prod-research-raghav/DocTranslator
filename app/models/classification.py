"""Structured-output models for LLM document classification + NER (Section 7.1).

These are the `response_model` the instructor-wrapped LLM backend is forced to
return, so the model cannot answer with prose -- it must emit a valid
DocumentType and a typed entity list. No new infrastructure: the same backend
that does translation does this.
"""

from enum import Enum

from pydantic import BaseModel, Field


class DocumentType(str, Enum):
    LOR = "LOR"
    SOP = "SOP"
    TRANSCRIPT = "TRANSCRIPT"
    MARKSHEET = "MARKSHEET"
    ESSAY = "ESSAY"
    CERTIFICATE = "CERTIFICATE"
    RESUME = "RESUME"
    LETTER = "LETTER"
    INVOICE = "INVOICE"
    OTHER = "OTHER"


class EntityType(str, Enum):
    PERSON = "PERSON"
    ORGANIZATION = "ORGANIZATION"
    INSTITUTION = "INSTITUTION"
    COUNTRY = "COUNTRY"
    LOCATION = "LOCATION"
    DATE = "DATE"
    GRADE = "GRADE"
    COURSE = "COURSE"
    ID_NUMBER = "ID_NUMBER"
    EMAIL = "EMAIL"
    URL = "URL"


class NamedEntity(BaseModel):
    type: EntityType
    value: str


class ClassificationResult(BaseModel):
    document_type: DocumentType
    entities: list[NamedEntity] = Field(default_factory=list)
