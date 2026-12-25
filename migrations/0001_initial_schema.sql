CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- 1. Tenants (Virtual Keys & Policy Configuration)
CREATE TABLE IF NOT EXISTS tenants (
    id                   uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    name                 text NOT NULL,
    api_key_hash         text NOT NULL UNIQUE,
    api_key_prefix       text NOT NULL, -- e.g. 'iv_live_8f3a' for support lookup
    is_active            boolean NOT NULL DEFAULT true,
    strict_block_secrets boolean NOT NULL DEFAULT false,
    monthly_token_budget bigint CHECK (monthly_token_budget IS NULL OR monthly_token_budget > 0),
    created_at           timestamptz NOT NULL DEFAULT now(),
    updated_at           timestamptz NOT NULL DEFAULT now()
);

-- 2. Immutable Non-PII Audit Logs
CREATE TABLE IF NOT EXISTS audit_logs (
    id                 bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    request_id         uuid NOT NULL UNIQUE,
    tenant_id          uuid NOT NULL REFERENCES tenants(id),
    requested_model    text NOT NULL,
    routed_model       text NOT NULL,
    is_streaming       boolean NOT NULL,
    outcome            text NOT NULL CHECK (outcome IN (
                           'allowed',
                           'masked',
                           'blocked_secret',
                           'blocked_injection',
                           'rate_limited',
                           'fail_closed',
                           'upstream_error'
                       )),
    entity_counts      jsonb NOT NULL DEFAULT '{}'::jsonb, -- e.g. {"NIK": 1, "PERSON": 2}
    secrets_redacted   integer NOT NULL DEFAULT 0 CHECK (secrets_redacted >= 0),
    prompt_tokens      integer CHECK (prompt_tokens IS NULL OR prompt_tokens >= 0),
    completion_tokens  integer CHECK (completion_tokens IS NULL OR completion_tokens >= 0),
    estimated_cost_usd numeric(12, 8) CHECK (estimated_cost_usd IS NULL OR estimated_cost_usd >= 0),
    proxy_overhead_ms  integer NOT NULL CHECK (proxy_overhead_ms >= 0),
    total_latency_ms   integer NOT NULL CHECK (total_latency_ms >= 0),
    created_at         timestamptz NOT NULL DEFAULT now()
);

-- Indexes aligned with query patterns (tenant timeline & security incident lookup)
CREATE INDEX IF NOT EXISTS idx_audit_logs_tenant_created_at
    ON audit_logs (tenant_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_audit_logs_outcome_created_at
    ON audit_logs (outcome, created_at DESC)
    WHERE outcome <> 'allowed';

-- Append-only enforcement (prevents accidental UPDATE/DELETE of audit history)
CREATE OR REPLACE FUNCTION prevent_audit_log_mutation()
RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'audit_logs is append-only; UPDATE and DELETE are forbidden';
END;
$$;

DROP TRIGGER IF EXISTS trg_audit_logs_immutable ON audit_logs;
CREATE TRIGGER trg_audit_logs_immutable
    BEFORE UPDATE OR DELETE ON audit_logs
    FOR EACH ROW EXECUTE FUNCTION prevent_audit_log_mutation();
