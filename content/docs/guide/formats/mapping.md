---
title: "Field and value mapping"
---


These tables describe Rosetta conversion behavior, not the complete capabilities of each API. Model-specific capabilities may further constrain conversion.

| IR semantics | Chat Completions | Responses | Messages | Google Generate Content |
| --- | --- | --- | --- | --- |
| Output token limit | max_completion_tokens (also reads max_tokens) | max_output_tokens | max_tokens | max_output_tokens |
| Reasoning effort | reasoning_effort | reasoning.effort | output_config.effort | thinking_config.thinking_level |
| JSON Schema | response_format.json_schema | text.format | See format page | response_schema |
| Candidate count | n | — | — | candidate_count |

IR reasoning modes are auto, enabled and disabled. Effort values are minimal, low, medium, high, xhigh and max; target capabilities and shims constrain the emitted value. Cache retention translates between IR in-memory and wire in_memory.

IR finish reasons are stop, length, tool_calls, content_filter, refusal, error and cancelled. Not every dialect can represent every value.

An upstream API field is not necessarily implemented by Rosetta. For example, Google logprobs fields currently have conversion limitations. See [conversion guide](../converters/).
