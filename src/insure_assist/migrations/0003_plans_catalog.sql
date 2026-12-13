-- 0003: the catalog of plans, with the names people actually use.
-- Every document must belong to a known plan (foreign key), so a misnamed PDF fails at ingest
-- instead of becoming an orphan the agent can never route to.

CREATE TABLE plans (
    insurer          text NOT NULL,
    plan_name        text NOT NULL,
    insurer_display  text NOT NULL,
    plan_display     text NOT NULL,
    PRIMARY KEY (insurer, plan_name)
);

INSERT INTO plans (insurer, plan_name, insurer_display, plan_display) VALUES
    ('care',     'care-supreme',         'Care Health Insurance', 'Care Supreme'),
    ('hdfcergo', 'optima-secure',        'HDFC ERGO',             'my:Optima Secure'),
    ('nivabupa', 'reassure-2',           'Niva Bupa',             'ReAssure 2.0'),
    ('star',     'family-health-optima', 'Star Health',           'Family Health Optima');

ALTER TABLE documents
    ADD CONSTRAINT documents_plan_fkey
    FOREIGN KEY (insurer, plan_name) REFERENCES plans (insurer, plan_name);
