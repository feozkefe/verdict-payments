-- Append-only decision log. One row per decision; also the idempotency record.

CREATE TABLE decisions (
    decision_id      uuid        PRIMARY KEY,
    idempotency_key  text        NOT NULL UNIQUE CHECK (length(idempotency_key) BETWEEN 1 AND 255),
    -- SHA-256 of the canonical request JSON: same key with another body is refused.
    request_sha256   bytea       NOT NULL CHECK (length(request_sha256) = 32),
    transaction_id   text        NOT NULL,
    verdict          text        NOT NULL CHECK (verdict IN ('APPROVE', 'REVIEW', 'DECLINE')),
    score            real        CHECK (score BETWEEN 0 AND 1),
    reasons          text[]      NOT NULL,
    model_version    text,
    policy_version   text        NOT NULL,
    amount_cents     bigint      NOT NULL CHECK (amount_cents > 0),
    latency_us       bigint      NOT NULL CHECK (latency_us >= 0),
    -- Exactly what the client received, returned again on a replay.
    response         jsonb       NOT NULL,
    created_at       timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX decisions_created_at ON decisions (created_at);
CREATE INDEX decisions_transaction_id ON decisions (transaction_id);

CREATE FUNCTION decisions_append_only() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'decisions is append-only: % is not allowed', TG_OP
        USING ERRCODE = 'insufficient_privilege';
END;
$$;

CREATE TRIGGER decisions_no_update_delete
    BEFORE UPDATE OR DELETE ON decisions
    FOR EACH ROW EXECUTE FUNCTION decisions_append_only();

CREATE TRIGGER decisions_no_truncate
    BEFORE TRUNCATE ON decisions
    FOR EACH STATEMENT EXECUTE FUNCTION decisions_append_only();
