"""Public API contracts. No client-supplied filesystem paths or model paths."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

Profile = Literal['classical', 'adaptive', 'exhaustive']

class LocalDataset(BaseModel):
    model_config = ConfigDict(extra='forbid')
    filename: str = Field(min_length=5, max_length=240, pattern=r'^[^/\\:]+\.zip$')

class RunRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    dataset_id: str = Field(pattern=r'^[0-9a-f]{64}$')
    profile: Profile = 'classical'
    device: Literal['cpu', 'cuda', 'auto'] = 'auto'
    references: dict[str, str] = Field(default_factory=dict)
    agent_budget: int = Field(default=12, ge=0, le=100)
    geometry: bool = False

class RunProgress(BaseModel):
    stage: str
    stage_started_at: str
    total_images: int
    completed_images: int
    stage_seconds: dict[str, float]

class RunRecord(BaseModel):
    id: str
    dataset_id: str
    profile: Profile
    status: Literal['queued','running','completed','failed']
    stage: str
    created_at: str
    updated_at: str
    request: RunRequest
    error: str | None = None
    summary: list[dict] | None = None
    progress: RunProgress | None = None

class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    decision: Literal['PRESENT','MISSING','UNCERTAIN','NOT_ASSESSABLE']
    reviewer: str = Field(min_length=1,max_length=100)
    note: str = Field(min_length=1,max_length=2000)
