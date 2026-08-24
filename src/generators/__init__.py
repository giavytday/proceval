"""Domain generators with a registry for CLI discovery."""

from __future__ import annotations

from src.generators.array_invariants import ArrayInvariantsGenerator, ArrayVariant
from src.generators.base import (
    BaseGenerator,
    GenerationError,
    available_domains,
    create_generator,
    register,
)
from src.generators.graph_invariants import GraphInvariantsGenerator, GraphVariant
from src.generators.state_machine import AutomataVariant, StateMachineGenerator

__all__ = [
    "ArrayInvariantsGenerator",
    "ArrayVariant",
    "AutomataVariant",
    "BaseGenerator",
    "GenerationError",
    "GraphInvariantsGenerator",
    "GraphVariant",
    "StateMachineGenerator",
    "available_domains",
    "create_generator",
    "register",
]
