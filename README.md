# Lazy Code Synthesis

**Skeletons are cheap previews. Only the chosen path materializes.**

## Problem

Current LLM code generation is eager -- it generates everything upfront, wasting tokens on paths never taken. What if code only materialized when actually called, with the calling context as additional signal? Lazy code synthesis defers implementation to the moment of use, turning runtime context into a generation advantage. Instead of speculating about what code might be needed, the system waits until a function is actually invoked, captures the real arguments and call stack, and only then asks an LLM to fill in the skeleton. The result: less wasted computation, better-informed generation, and implementations that are minimal by construction.

## Core Loop

```
1. Define skeleton
   signature + types + docstring + raise NotImplementedError

2. Define contract
   Hypothesis property-based tests

3. Call the function
   exception caught by @lazy_synth decorator

4. Send skeleton + runtime context to LLM
   function name, source, args, kwargs, call stack

5. Gate 1: mypy type check
   static verification of generated code

6. Gate 2: Hypothesis property tests
   dynamic verification against contract

7. Both pass --> patch function, resume execution
   either fails --> retry with error feedback (up to N attempts)
```

## Demos

### Zakat Calculator

Domain-specific, contract-driven synthesis. The skeleton specifies zakat rules (2.5% above nisab), and the contract encodes Islamic finance properties as Hypothesis tests. The LLM generates an implementation that satisfies all properties on first attempt.

### Fibonacci

Algorithmic synthesis with a recurrence relation contract. The contract directly encodes `fib(n) = fib(n-1) + fib(n-2)` as a property test, forcing the LLM to produce a correct (and efficient) implementation rather than a naive recursive one.

### Multi-Function Pipeline: parse_csv --> clean_data --> compute_stats

The real payoff of lazy synthesis. Three skeleton functions form a pipeline. Each materializes on demand with actual runtime data flowing through:

1. `parse_csv` materializes first -- receives the raw CSV string as context
2. `clean_data` materializes second -- receives `parse_csv`'s actual output as context
3. `compute_stats` materializes third -- receives real cleaned data as context

Each function is generated with maximum runtime context. It knows the actual data flowing through, not just a type signature. This is the key advantage over eager generation.

## Key Insight

Not just lazy code generation -- it's a decision refinement engine. Skeletons are cheap previews of possible implementations. Only the chosen path (the one actually called) materializes. Minimal by construction = green by construction.

## Paper Angles

- **ICSE:** Lazy synthesis as a program construction paradigm. Skeletons as commitments, contracts as specifications, runtime context as refinement signal. Formal cost model comparing eager vs lazy token budgets across call graph topologies.

- **NIER:** Decision refinement through deferred materialization. The preview/choose variant (see `preview_choose_poc.ipynb`) generates N cheap skeleton variants at each decision level. Only the chosen path gets fully materialized. Linear cost (D x N sketches + 1 full) vs exponential eager cost (N^D full implementations).

- **CHI:** Human-AI collaborative programming via skeleton authoring. The programmer writes the "what" (skeleton + contract), the LLM writes the "how" (implementation). The contract serves as a communication protocol between human intent and machine generation.

## Usage

### Install

```bash
pip install -e .
export ANTHROPIC_API_KEY=sk-ant-...
```

### Use as a library

```python
from lazy_code_synthesis import lazy_synth
from hypothesis import given, settings
from hypothesis.strategies import floats

def my_contract(fn):
    @given(x=floats(min_value=0, max_value=100, allow_nan=False))
    @settings(max_examples=50)
    def test(x):
        assert fn(x) >= 0
    test()

@lazy_synth(contract=my_contract)
def my_function(x: float) -> float:
    """Double the input."""
    raise NotImplementedError

result = my_function(5.0)  # triggers synthesis
```

### Run the example notebooks

```bash
pip install -e ".[notebooks]"
jupyter notebook examples/
```

- **`examples/lazy_synthesis_poc.ipynb`** -- Core POC: decorator, synthesis engine, verification gates, three demos (zakat, fibonacci, pipeline)
- **`examples/executed_poc.ipynb`** -- Same as above with saved execution outputs for reference
- **`examples/preview_choose_poc.ipynb`** -- Preview/choose variant: generates N layout variants, user picks one, drills deeper, only the final chosen path materializes as a complete app

## Status

Research POC -- not production software. The synthesis loop works, contracts catch bad implementations, and the multi-function pipeline demonstrates lazy propagation. But there is no caching, no formal convergence guarantee, and the retry budget is fixed at 3 attempts.
