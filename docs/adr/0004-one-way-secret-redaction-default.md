# One-Way Secret Redaction as Default With Opt-In Strict Blocking

When a Secret (API key, JWT, or database URI) is detected in a Request, IronVeil replaces it with an irreversible `<REDACTED_SECRET_N>` marker by default and never stores it in the Ephemeral Vault or rehydrates it. Tenants that require hard enforcement can enable `strict_block_secrets` to reject such Requests with HTTP 400.

## Considered Options

- **Always hard-block (HTTP 400):** Strictest security posture, but breaks developer workflows when someone accidentally pastes a stack trace or config snippet containing a token.
- **Mask and rehydrate like Personal Data:** Risks echoing sensitive credentials back through logs or UI surfaces and treats access material as benign user data.

## Consequences

- Downstream responses may reference `<REDACTED_SECRET_1>` instead of the leaked credential, which is intentional.
- Security teams can still track every redaction event via `audit_logs.secrets_redacted` and tighten individual Tenants to strict mode without code changes.
