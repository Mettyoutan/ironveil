# Generic OpenAI-Compatible Upstream Proxy Over Provider-Specific SDKs

IronVeil forwards sanitized OpenAI-format payloads directly over HTTP (`httpx`) to any OpenAI-compatible Upstream Provider endpoint (including Gemini's OpenAI-compatibility endpoint) rather than translating requests through provider-specific SDKs like `google-genai`. This avoids maintaining a brittle manual translator for streaming SSE chunks and error codes, and makes IronVeil immediately usable with OpenAI, Gemini, Groq, OpenRouter, vLLM, and Ollama by changing configuration alone.

## Considered Options

- **Dedicated `google-genai` SDK + OpenAI↔Gemini translator:** Unlocks Gemini-only API extensions, but adds significant translation complexity and couples the gateway's core streaming path to one vendor.

## Consequences

- Features unique to a specific provider's native API (outside the OpenAI chat completions spec) are not exposed unless explicitly added later.
- Minor schema quirks across OpenAI-compatible vendors (such as `stream_options.include_usage` support) must be handled defensively when parsing usage metadata for Audit Records.
