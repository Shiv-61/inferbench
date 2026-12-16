"""Inference backend implementations and registration helpers."""

from inferbench.backends.base import AbstractBackend
from inferbench.backends.openai_api import OpenAICompatibleBackend
from inferbench.backends.pytorch import (
    GenericCallableAdapter,
    PyTorchBackend,
    PyTorchModelAdapter,
    TextGenerationAdapter,
)
from inferbench.backends.transformers import TransformersBackend
from inferbench.backends.vllm import VLLMBackend

__all__ = [
    "AbstractBackend",
    "GenericCallableAdapter",
    "OpenAICompatibleBackend",
    "PyTorchBackend",
    "PyTorchModelAdapter",
    "TextGenerationAdapter",
    "TransformersBackend",
    "VLLMBackend",
]
