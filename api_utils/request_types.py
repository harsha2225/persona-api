import dataclasses
from dataclasses import field
from typing import Callable, Optional, List

@dataclasses.dataclass
class BatchInferenceRequest:
    prompts: list[str]
    system: str | None = None
    kwargs: dict = field(default_factory=dict)

@dataclasses.dataclass
class BatchInferenceRequestUserAssistant:
    batch_user: Optional[List[List[str]]]
    batch_system: Optional[List[str]]
    batch_assistant: Optional[List[List[str]]]
    kwargs: dict = field(default_factory=dict)