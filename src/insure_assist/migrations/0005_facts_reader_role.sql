-- 0005: a least-privilege role for the agent's fact-lookup tool.
-- The tool switches to this role (SET LOCAL ROLE) for its one query, so whatever the model asks
-- for, the database itself only allows reading these two tables.

DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'facts_reader') THEN
        CREATE ROLE facts_reader NOLOGIN;  -- cannot log in; only usable via SET ROLE
    END IF;
END
$$;

GRANT USAGE ON SCHEMA public TO facts_reader;
GRANT SELECT ON plan_facts, plans TO facts_reader;

-- Let the application's own user switch into the role
GRANT facts_reader TO CURRENT_USER;
