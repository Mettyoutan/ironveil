# Parallel Two-Layer Privacy Detection With Deterministic Precedence

IronVeil runs Layer 1 deterministic/Secret detectors and Layer 2 neural NER in parallel against the same original Request text, then merges overlapping Sensitive Entity spans using a fixed precedence order (`Secret > Deterministic > Neural NER`, breaking ties by score, span length, and entity priority). Running both layers concurrently keeps proxy ingress latency bounded while preserving raw sentence context for neural NER, and deterministic precedence ensures checksum-validated identifiers (such as NIK, NPWP, and payment cards) and Secrets are never degraded or overridden by probabilistic model spans.

## Considered Options

- **Pure neural NER for all Sensitive Entities:** Simplifies the Privacy Engine to a single detector, but struggles with high-precision structured rules (such as Kemendagri NIK validation, Luhn checks, and high-entropy Secret scanning) and produces higher false positives on hard negatives like 16-digit order IDs.
- **Sequential pipeline (Layer 1 Masking/Redaction before Layer 2 NER):** Eliminates cross-layer overlap resolution, but adds serial latency to every Request and replaces substrings with synthetic Placeholders (`<IV_...>`) or Redaction markers before neural NER runs, which can distort tokenization and surrounding context.

## Consequences

- Any overlap between layers must be resolved deterministically in a single shared resolver; adding a new detector source requires an explicit precedence decision.
- Because both layers inspect the raw text concurrently, Layer 2 may still detect a span that Layer 1 already matched, so `resolve_overlaps` is a critical correctness invariant for both Masking accuracy and entity-count Audit Records.
- Any failure or timeout in either layer cancels pending work and triggers the Fail-Closed privacy gate (HTTP 503) rather than silently falling back to single-layer results.
