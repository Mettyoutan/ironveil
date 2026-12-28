# IronVeil

A privacy, security, and usage-governance gateway that sits between client applications and external language model providers so Indonesian personal data and credentials never leave organizational control unprotected.

## Language

### Identity & Access

**Tenant**:
An application or team registered to route traffic through IronVeil under its own policies and usage limits.
_Avoid_: Client, user, account, organization

**Virtual Key**:
A credential issued by IronVeil that identifies a **Tenant** on every **Request** without exposing credentials for any **Upstream Provider**.
_Avoid_: API key, token, secret key

**Request**:
A single chat completion exchange sent by a **Tenant** through IronVeil to an **Upstream Provider**, including its conversation history and resulting response.
_Avoid_: Call, prompt, query, message

**Upstream Provider**:
An external language model service that receives a sanitized **Request** from IronVeil and returns a generated response.
_Avoid_: LLM, model, backend, vendor

### Privacy & Security

**Sensitive Entity**:
Any span of text inside a **Request** that must not reach an **Upstream Provider** verbatim; either **Personal Data** or a **Secret**.
_Avoid_: Match, hit, finding, PII

**Personal Data**:
Information that identifies or can identify an individual under UU PDP No. 27/2022 (such as NIK, NPWP, full name, phone number, address, or bank account), handled through **Masking** and optional **Rehydration**.
_Avoid_: PII, user info, private data

**Secret**:
Access material such as an API key, bearer credential, or database connection string, handled through irreversible **Redaction** or rejection rather than **Rehydration**.
_Avoid_: Credential, key, token, password

**Placeholder**:
A synthetic, deterministic stand-in substituted for a piece of **Personal Data** during **Masking** so the **Upstream Provider** can reason over structure without seeing the underlying value.
_Avoid_: Token, tag, mask, variable

**Masking**:
The reversible replacement of **Personal Data** with a **Placeholder** before a **Request** leaves IronVeil.
_Avoid_: Redaction, anonymization, scrubbing

**Redaction**:
The irreversible replacement of a **Secret** with a generic marker so the original value is neither sent to an **Upstream Provider** nor restored in the response.
_Avoid_: Masking, hiding, sanitization

**Rehydration**:
The restoration of original **Personal Data** in place of **Placeholders** as an **Upstream Provider** response is returned to the **Tenant**.
_Avoid_: Unmasking, decoding, restoring

**Ephemeral Vault**:
Short-lived storage scoped to a single **Request** that holds the **Placeholder**-to-**Personal Data** mapping only until **Rehydration** finishes.
_Avoid_: Cache, store, session

**Fail-Closed**:
The policy of rejecting a **Request** whenever privacy inspection, **Prompt Injection** inspection, or **Ephemeral Vault** storage cannot complete, rather than letting uninspected text reach an **Upstream Provider**.
_Avoid_: Fallback, safe mode, error handling

**Prompt Injection**:
An adversarial instruction embedded in untrusted **Request** messages attempting to override application behavior or extract sensitive context.
_Avoid_: Jailbreak, attack, malicious prompt

**Guardrail**:
A security check on a **Request** or **Upstream Provider** response—such as **Prompt Injection** detection or output **Secret** **Redaction**—distinct from **Personal Data** **Masking**.
_Avoid_: Filter, safety check, moderator

### Governance

**Audit Record**:
An immutable, **Personal Data**-free record capturing the privacy outcome, entity counts, requested model, and token usage metadata of a **Request**.
_Avoid_: Log, trace, history

**Token Budget**:
A monthly token usage ceiling enforced per **Tenant** across **Requests** to prevent one **Tenant** from exhausting shared **Upstream Provider** quota.
_Avoid_: Rate limit, cost cap, spend limit, quota
