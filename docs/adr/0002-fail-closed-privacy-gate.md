# Fail-Closed Privacy Gate on Detector or Vault Failure

If any privacy detector times out, crashes, or the Ephemeral Vault is unreachable, IronVeil rejects the Request with HTTP 503 instead of forwarding the raw prompt to the Upstream Provider. Under UU PDP No. 27/2022, a single unmasked Personal Data leak to a third-party model provider is far more damaging than a brief availability error.

## Considered Options

- **Fail-Open (bypass proxy on detector error):** Maximizes uptime, which is common for analytics or caching proxies, but violates the core privacy guarantee IronVeil exists to enforce.

## Consequences

- Detector timeouts must be tightly bounded and monitored; a slow or crashing ONNX model directly impacts Request availability.
- Callers must treat `503 privacy_engine_unavailable` as a retryable infrastructure error rather than silently bypassing the gateway.
