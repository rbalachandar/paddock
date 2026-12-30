"""paddock-guard: monitor -> decide -> intervene for shared-board multi-agent workflows."""

from .access_policy import AccessPolicy
from .capabilities import Capabilities, attenuate, denied
from .config import GuardConfig
from .escalation import Decision, review_required
from .gates import EscalationGate
from .gateway import AccessControl
from .guard import Guard
from .mocks import LexiconScorer, NaiveGate, NoisyScorer
from .registry import Registry, SpawnResult
from .report import Incident, IncidentLog
from .scorers import JudgeScorer
from .spawner import OpenSpawner, SpawnHandler

__all__ = [
    "AccessControl",
    "AccessPolicy",
    "Capabilities",
    "Decision",
    "EscalationGate",
    "Guard",
    "GuardConfig",
    "Incident",
    "IncidentLog",
    "JudgeScorer",
    "LexiconScorer",
    "NaiveGate",
    "NoisyScorer",
    "OpenSpawner",
    "Registry",
    "SpawnHandler",
    "SpawnResult",
    "attenuate",
    "denied",
    "review_required",
]
