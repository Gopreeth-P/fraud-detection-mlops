from pydantic import BaseModel, Field


class Citation(BaseModel):
    tool_call_id: str
    metric: str
    value: float


class Answer(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
