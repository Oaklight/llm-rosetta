---
title: Cross-Provider Conversation
---

# Cross-Provider Conversation

This example demonstrates a multi-turn conversation that alternates between two different LLM providers, using LLM-Rosetta to convert messages seamlessly.

## Concept

```mermaid
sequenceDiagram
    participant U as User
    participant H as IR History
    participant A as Provider A
    participant B as Provider B
    U->>A: Turn 1 request
    A->>H: IR response → append
    U->>H: Turn 2 (new message)
    H->>B: IR → Provider B request
    B->>H: IR response → append
    U->>H: Turn 3 (new message)
    H->>A: IR → Provider A request
    A->>H: IR response → append
```

The conversation history is maintained in IR format. Before each API call, the full history is converted to the target provider's format.

## Example: DeepSeek ↔ Anthropic

Install the optional SDKs with `pip install openai anthropic` and set `DEEPSEEK_API_KEY` and `ANTHROPIC_API_KEY`.

```python
from llm_rosetta import ChatCompletionsConverter, MessagesConverter
from llm_rosetta.ir.model import extract_text_content, IRRequest
import os
from openai import OpenAI
from anthropic import Anthropic

deepseek_client = OpenAI(base_url="https://api.deepseek.com", api_key=os.environ["DEEPSEEK_API_KEY"])
anthropic_client = Anthropic()

chat_conv = ChatCompletionsConverter()
anthropic_conv = MessagesConverter()

# Maintain history in IR format
ir_messages = []

def chat(user_text: str, use_provider: str = "deepseek"):
    # Add user message to IR history
    ir_messages.append({
        "role": "user",
        "content": [{"type": "text", "text": user_text}],
    })

    # Build IR request
    ir_request: IRRequest = {
        "model": "deepseek-flash" if use_provider == "deepseek" else "claude-sonnet-5-6",
        "messages": ir_messages,
        "generation": {"temperature": 0.7, "max_tokens": 1000},
    }

    # Convert to provider format and call API
    if use_provider == "deepseek":
        req, _ = chat_conv.request_to_provider(ir_request)
        response = deepseek_client.chat.completions.create(**req)
        ir_resp = chat_conv.response_from_provider(response.model_dump())
    else:
        req, _ = anthropic_conv.request_to_provider(ir_request)
        response = anthropic_client.messages.create(**req)
        ir_resp = anthropic_conv.response_from_provider(response.model_dump())

    # Append assistant response to history
    assistant_msg = ir_resp["choices"][0]["message"]
    ir_messages.append(assistant_msg)

    return extract_text_content(assistant_msg)

# Alternate between providers
print(chat("Hello!", "deepseek"))
print(chat("Tell me more.", "anthropic"))
print(chat("Thanks!", "deepseek"))
```
