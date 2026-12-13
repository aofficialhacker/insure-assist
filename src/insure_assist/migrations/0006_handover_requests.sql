-- 0006: requests to talk to a person (claims, complaints, own-policy questions).
-- contact is personal data: it is never printed in full by the app, and in a real deployment
-- this table would have a retention period and restricted access.

CREATE TABLE handover_requests (
    id          bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    thread_id   text        NOT NULL,   -- the conversation, so a person can read its history
    question    text        NOT NULL,
    contact     text        NOT NULL,
    status      text        NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'closed')),
    created_at  timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX handover_requests_open ON handover_requests (created_at) WHERE status = 'open';
