"""Core synthesis engine: decorator, LLM calls, and verification gates."""

from __future__ import annotations

import functools
import inspect
import py_compile
import shutil
import subprocess
import tempfile
import textwrap
import traceback
from typing import Any, Callable

import anthropic

MAX_RETRIES = 3

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic()
    return _client


# ---------------------------------------------------------------------------
# Decorator
# ---------------------------------------------------------------------------

def lazy_synth(contract: Callable | None = None):
    """Decorator that catches NotImplementedError and generates the implementation via LLM.

    Args:
        contract: A callable that takes the function and runs property tests against it.
                  Should raise AssertionError or Exception if the contract is violated.
    """
    def decorator(func: Callable) -> Callable:
        skeleton_source = inspect.getsource(func)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if wrapper._is_synthesized:
                return wrapper._impl(*args, **kwargs)

            try:
                return func(*args, **kwargs)
            except NotImplementedError:
                print(f"\n\U0001f527 [{func.__name__}] NotImplementedError caught. Synthesizing...")

                context = {
                    "function_name": func.__name__,
                    "skeleton": skeleton_source,
                    "args": repr(args),
                    "kwargs": repr(kwargs),
                    "call_stack": traceback.format_stack()[:-1],
                }

                impl = _synthesize(context, contract)
                if impl is not None:
                    wrapper._impl = impl
                    wrapper._is_synthesized = True
                    wrapper._generated_source = impl._source
                    print(f"\u2705 [{func.__name__}] Synthesized and verified.")
                    return impl(*args, **kwargs)
                else:
                    raise RuntimeError(
                        f"Failed to synthesize {func.__name__} after {MAX_RETRIES} attempts"
                    )

        wrapper._is_synthesized = False
        wrapper._impl = None
        wrapper._generated_source = None
        return wrapper

    return decorator


# ---------------------------------------------------------------------------
# Synthesis engine
# ---------------------------------------------------------------------------

def _synthesize(context: dict, contract: Callable | None = None) -> Callable | None:
    """Try to generate a verified implementation. Returns the function or None."""
    errors: list[str] = []

    for attempt in range(1, MAX_RETRIES + 1):
        print(f"   Attempt {attempt}/{MAX_RETRIES}...")

        source = _call_llm(context, errors)
        if source is None:
            errors.append("LLM returned no code.")
            continue

        print(f"   Generated:\n{textwrap.indent(source, '   | ')}")

        # Gate 1: Type check (mypy)
        type_ok, type_err = _type_check(source)
        if not type_ok:
            print(f"   \u274c Type check failed: {type_err}")
            errors.append(f"Type check error: {type_err}")
            continue
        print("   \u2713 Type check passed")

        # Compile
        fn = _compile_function(source, context["function_name"])
        if fn is None:
            errors.append("Failed to compile generated code.")
            continue
        fn._source = source

        # Gate 2: Contract (Hypothesis PBT)
        if contract is not None:
            contract_ok, contract_err = _check_contract(fn, contract)
            if not contract_ok:
                print(f"   \u274c Contract failed: {contract_err}")
                errors.append(f"Contract error: {contract_err}")
                continue
            print("   \u2713 Contract passed")

        return fn

    return None


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _call_llm(context: dict, prior_errors: list[str]) -> str | None:
    """Call Claude to generate an implementation."""
    error_context = ""
    if prior_errors:
        error_context = (
            "\n\nPrevious attempts failed with these errors -- fix them:\n"
            + "\n".join(f"- {e}" for e in prior_errors)
        )

    prompt = f"""Generate a Python function implementation.

Here is the skeleton (signature, types, docstring):

```python
{context['skeleton']}
```

It was called with args={context['args']}, kwargs={context['kwargs']}.
{error_context}

Return ONLY the complete function definition (with `def` line). No explanation, no markdown fences.
The function must:
1. Match the exact signature and type hints
2. Satisfy the docstring specification
3. Handle edge cases
"""

    prefill = f"def {context['function_name']}("

    try:
        response = _get_client().messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": prefill},
            ],
        )
    except Exception as e:
        print(f"   Warning: API error: {e}")
        return None

    text = prefill + response.content[0].text.strip()

    lines = text.split("\n")
    func_lines: list[str] = []
    in_func = False
    for line in lines:
        if line.startswith("def "):
            in_func = True
        elif in_func and line and not line[0].isspace() and not line.startswith("#"):
            break
        if in_func:
            func_lines.append(line)

    if func_lines:
        return "\n".join(func_lines)

    print("   Warning: Could not parse function from response")
    return None


# ---------------------------------------------------------------------------
# Verification gates
# ---------------------------------------------------------------------------

def _type_check(source: str) -> tuple[bool, str]:
    """Gate 1: mypy type check (falls back to py_compile)."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(source)
        f.flush()

        if shutil.which("mypy"):
            result = subprocess.run(
                ["mypy", "--ignore-missing-imports", "--no-error-summary", f.name],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                return True, ""
            return False, result.stdout.strip()

        try:
            py_compile.compile(f.name, doraise=True)
            return True, ""
        except py_compile.PyCompileError as e:
            return False, str(e)


def _compile_function(source: str, func_name: str) -> Callable | None:
    """Compile source string into a callable function."""
    namespace: dict[str, Any] = {}
    try:
        exec(source, namespace)  # noqa: S102
        return namespace.get(func_name)
    except Exception as e:
        print(f"   \u274c Compile error: {e}")
        return None


def _check_contract(fn: Callable, contract: Callable) -> tuple[bool, str]:
    """Gate 2: Run Hypothesis property tests against the function."""
    try:
        contract(fn)
        return True, ""
    except BaseException as e:
        if hasattr(e, "exceptions"):
            msgs = [str(sub) for sub in e.exceptions]
            return False, "; ".join(msgs)
        return False, str(e)
