---
name: ask-faq
description: Answer a question about the current project grounded in its docs and code, then record the Q&A in docs/FAQ.md.
disable-model-invocation: true
---

# Ask & Record Project FAQ

Answer the user's question about the current project, then persist the distilled Q&A into `docs/FAQ.md` so the user can review it anytime.

## Steps

1. **Ground in project truth.**
   Read `docs/FAQ.md` (if it exists) to check for an existing answer and find the highest `Q{N}` number. Read the relevant project sources (`GLOSSARY.md`, `docs/ARCHITECTURE.md`, `docs/adr/`, or the relevant source files) before answering. Done when every claim you plan to make is verified against project files or explicitly flagged as an open design choice.

2. **Answer the user clearly.**
   Explain the answer concisely in Indonesian (keep code, identifiers, and technical terms in English). Use canonical terms from `GLOSSARY.md` when present, and use concrete flows or backend analogies (Spring Boot / NestJS / Redis / Postgres) when introducing unfamiliar concepts.

3. **Persist the Q&A to `docs/FAQ.md`.**
   - **New question:** Append a new entry using the next sequential number (`Q{N+1}`).
   - **Follow-up or refinement to an existing entry:** Update the existing `Q{N}` entry in place so `docs/FAQ.md` stays deduplicated and single-source-of-truth.
   - **Multiple questions in one turn:** Record each distinct question as its own `Q{N}` entry.
   - If `docs/FAQ.md` does not exist yet, create it with a short title header first.

   Entry format:

   ```markdown
   ---

   ### Q{N}: {Concise, searchable question}
   **Jawab:**
   {Clear, self-contained explanation using short paragraphs, bullets, or a brief ASCII flow.}
   ```

4. **Verify and link.**
   Confirm `docs/FAQ.md` was updated with sequential `Q{N}` numbering and no duplicate entry. End your reply with a clickable link to the added or updated section in `docs/FAQ.md`.
