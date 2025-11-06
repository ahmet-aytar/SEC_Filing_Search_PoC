"""
Light-weight LLM adapter shim to patch classes named `InstructorLLM` (or similar)
that lack async methods expected by ragas (e.g. agenerate_prompt, agenerate_text, agenerate).

This module searches loaded modules for a class named `InstructorLLM` and adds
async wrappers that delegate to available sync/async generation methods.

This is intentionally defensive and minimal: it only adds methods if they are
missing and will not override existing implementations.
"""
import sys
import asyncio
from types import ModuleType
from typing import Callable


async def _maybe_call_async(fn: Callable, *args, **kwargs):
    """Call fn whether it's sync or async; return result."""
    if asyncio.iscoroutinefunction(fn):
        return await fn(*args, **kwargs)
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, lambda: fn(*args, **kwargs))


def _make_agenerate_wrapper(existing_name: str):
    """Return an async wrapper that calls an existing method name on the instance."""

    async def _wrapper(self, *args, **kwargs):
        # Prefer an existing async method if present
        if hasattr(self, existing_name):
            fn = getattr(self, existing_name)
            return await _maybe_call_async(fn, *args, **kwargs)

        # Try common alternatives
        for alt in ("generate", "generate_text", "generate_prompt", "create", "__call__"):
            if hasattr(self, alt):
                fn = getattr(self, alt)
                return await _maybe_call_async(fn, *args, **kwargs)

        raise AttributeError(f"No callable generation method found on object for agenerate wrapper")

    return _wrapper


def apply_llm_shim():
    """Search loaded modules for classes named InstructorLLM and patch them.

    The function is safe to call multiple times.
    """
    patched = []

    for module in list(sys.modules.values()):
        if not isinstance(module, ModuleType):
            continue

        if hasattr(module, "InstructorLLM"):
            cls = getattr(module, "InstructorLLM")

            # Only patch classes (not instances)
            try:
                is_class = isinstance(cls, type)
            except Exception:
                is_class = False

            if not is_class:
                continue

            # Add agenerate_prompt if missing
            if not hasattr(cls, "agenerate_prompt"):
                setattr(cls, "agenerate_prompt", _make_agenerate_wrapper("generate_prompt"))

            # Add agenerate_text if missing
            if not hasattr(cls, "agenerate_text"):
                setattr(cls, "agenerate_text", _make_agenerate_wrapper("generate_text"))

            # Add generic agenerate if missing
            if not hasattr(cls, "agenerate"):
                setattr(cls, "agenerate", _make_agenerate_wrapper("generate"))

            patched.append(f"{module.__name__}.InstructorLLM")

    # Also attempt to patch common instructor package names if present but not yet loaded
    # (This is a no-op if modules are not present.)
    return patched


if __name__ == "__main__":
    print("LLM shim patching modules...")
    print(apply_llm_shim())
