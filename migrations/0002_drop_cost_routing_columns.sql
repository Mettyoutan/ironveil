-- Drop Cost Router and USD cost estimation columns per ADR-0007.
-- IronVeil passes requested_model through verbatim and tracks usage via token counts only.

ALTER TABLE audit_logs
    DROP COLUMN IF EXISTS routed_model,
    DROP COLUMN IF EXISTS estimated_cost_usd;
