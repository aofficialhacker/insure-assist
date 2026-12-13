-- 0004: structured, human-verified facts per plan, for exact comparisons.
-- An LLM extracts each value from the documents (status 'pending'); a person checks it against
-- the quoted source sentence and marks it 'verified' or 'rejected'. Only verified facts are
-- ever shown to users.

CREATE TABLE plan_facts (
    insurer          text NOT NULL,
    plan_name        text NOT NULL,
    fact_key         text NOT NULL,
    value_text       text NOT NULL,          -- the value as a person would say it
    value_number     numeric,                -- for months/days facts, so SQL can compare them
    unit             text,
    source_document  text,
    source_page      integer,
    source_quote     text,                   -- the exact sentence the value comes from
    check_note       text,                   -- why the automatic check flagged it, if it did
    status           text NOT NULL DEFAULT 'pending'
                     CHECK (status IN ('pending', 'verified', 'rejected')),
    extracted_by     text,                   -- which model extracted it
    extracted_at     timestamptz NOT NULL DEFAULT now(),
    verified_at      timestamptz,
    PRIMARY KEY (insurer, plan_name, fact_key),
    FOREIGN KEY (insurer, plan_name) REFERENCES plans (insurer, plan_name)
);
