# Language Model Integration

The `llm` package provides the language-model integration used by DataPilot.

It separates model inference and prompt construction from the agent orchestration, SQL execution, and analytical business logic.

The current runtime uses Apple's MLX ecosystem through MLX-LM.

## Responsibilities

The LLM layer is responsible for:

- Loading the configured local model.
- Managing the model and tokenizer lifecycle.
- Formatting prompts for inference.
- Generating model responses.
- Returning a structured inference result.
- Building prompts for SQL and analytical planning.

The LLM layer does not execute SQL, calculate analytical results, validate evidence, or control the LangGraph workflow.

## Package Structure

```text
llm/
├── local.py
├── prompts.py
└── README.md
```

## Components

| Module | Responsibility |
|---|---|
| `local.py` | Implements the local MLX-LM inference runtime |
| `prompts.py` | Defines prompt construction for SQL and analytical planning |

## Local Inference

`LocalLLM` provides the current concrete inference implementation.

It uses:

- `mlx_lm.load` to load the configured model and tokenizer.
- The tokenizer's chat template to format the input.
- `mlx_lm.generate` to generate a response.

The model is loaded lazily when the first generation request is made.

### Default configuration

```python
from datapilot.llm.local import LocalLLM, LocalLLMConfig

config = LocalLLMConfig(
    model_name="Qwen/Qwen3-8B-MLX-8bit",
    max_tokens=512,
    temperature=0.0,
)

llm = LocalLLM(config)
```

The configured model name can be changed through `LocalLLMConfig`.

The current implementation is based on MLX-LM and is designed for Apple Silicon.

## Generating a Response

```python
response = llm.generate(
    "Explain the purpose of schema discovery."
)

print(response.text)
print(response.model_name)
```

The returned `LLMResponse` contains:

| Field | Description |
|---|---|
| `text` | Generated model response |
| `model_name` | Configured model identifier |

An empty prompt is rejected.

## Prompt Construction

`prompts.py` contains prompt-building functionality used by higher-level components.

Prompt construction is separate from execution and validation.

For example:

- SQL prompts provide the question and schema context to the SQL-generation component.
- Analytics-plan prompts provide the query-result context and analytical planning requirements to the planner.

A generated SQL statement or analytics plan remains untrusted until it passes the corresponding deterministic validation layer.

## Integration Boundaries

```mermaid
flowchart TD
    A["Agent Workflow"] --> B["LLM Prompt Builder"]
    B --> C["LocalLLM"]
    C --> D["Generated Text"]

    D --> E["SQL Validation"]
    D --> F["Analytics Plan Validation"]
    D --> G["Answer Validation and Grounding"]
```

The model generates text. Downstream components determine whether that output is safe, executable, or supported by evidence.

## Operational Considerations

- The first generation request loads the model into memory.
- Model download and storage requirements depend on the selected model.
- Inference latency depends on model size and hardware.
- The current implementation uses MLX-LM.
- Alternative inference backends are not currently implemented.
- Generated output must not bypass SQL, plan, or answer validation.

## Design Principles

1. Keep model-specific logic inside the LLM package.
2. Keep prompts explicit and task-specific.
3. Treat generated output as untrusted.
4. Avoid embedding deterministic business calculations in prompts.
5. Keep orchestration outside the model runtime.

## Testing

Run focused LLM-related tests:

```bash
pytest tests/test_local_llm.py -q
```

If a focused test module is not present in the current checkout, use the complete suite:

```bash
pytest -q
```

For the overall system design, see the [root README](../../../../README.md).