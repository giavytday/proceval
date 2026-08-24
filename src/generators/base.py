"""Abstract base class and registry for procedural problem generators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar

from src.core.schema import VerifiedProblem


class GenerationError(RuntimeError):
    """Raised when a generator cannot produce a verifiably valid instance."""


class BaseGenerator(ABC):
    """Interface every proceval domain generator must implement.

    Class attributes:
        domain: Registry key used by the CLI (e.g. ``"arrays"``).
        name: Human-readable generator identifier stored in batches.
    """

    domain: ClassVar[str]
    name: ClassVar[str]

    @abstractmethod
    def generate(self, seed: int) -> VerifiedProblem:
        """Generate one formally verified problem for the given integer ``seed``.

        Implementations must return a :class:`VerifiedProblem` whose
        ``verification`` proves satisfiability and uniqueness; instances that
        cannot be verified are rejected internally (never emitted with a weak
        or absent proof).

        Raises:
            GenerationError: If no valid instance can be produced.
        """
        raise NotImplementedError

    def generate_batch(
        self,
        start_seed: int,
        count: int,
        *,
        seeds: Sequence[int] | None = None,
    ) -> list[VerifiedProblem]:
        """Generate ``count`` problems, either from consecutive seeds or explicit ones."""
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        seed_sequence = (
            list(seeds) if seeds is not None else [start_seed + offset for offset in range(count)]
        )
        if len(seed_sequence) != count:
            raise ValueError(f"expected {count} seeds, got {len(seed_sequence)}")
        return [self.generate(seed) for seed in seed_sequence]


_REGISTRY: dict[str, type[BaseGenerator]] = {}


def register(generator_cls: type[BaseGenerator]) -> type[BaseGenerator]:
    """Class decorator adding a :class:`BaseGenerator` subclass to the registry."""
    domain = getattr(generator_cls, "domain", None)
    if not isinstance(domain, str) or not domain:
        raise TypeError(f"{generator_cls.__name__} must define a non-empty 'domain' ClassVar")
    _REGISTRY[domain] = generator_cls
    return generator_cls


def available_domains() -> list[str]:
    """Return all registered domain keys in sorted order."""
    return sorted(_REGISTRY)


def create_generator(domain: str, **kwargs: object) -> BaseGenerator:
    """Instantiate the registered generator for ``domain``.

    Raises:
        ValueError: If ``domain`` is not registered.
    """
    try:
        generator_cls = _REGISTRY[domain]
    except KeyError:
        known = ", ".join(sorted(_REGISTRY)) or "<none registered>"
        raise ValueError(f"unknown domain {domain!r}; available domains: {known}") from None
    return generator_cls(**kwargs)


__all__ = [
    "BaseGenerator",
    "GenerationError",
    "available_domains",
    "create_generator",
    "register",
]
