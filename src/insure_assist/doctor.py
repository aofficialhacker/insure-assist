"""`uv run insure-assist-doctor`: checks that config, Postgres/pgvector and AWS are all reachable.

Run it first whenever something fails: it tells you which layer is broken.
"""

import sys

import boto3
import psycopg
from botocore.exceptions import BotoCoreError, ClientError
from pydantic import ValidationError

from insure_assist.config import Settings, get_settings


def _ok(name: str, detail: str) -> None:
    print(f"  OK    {name:<10} {detail}")


def _fail(name: str, detail: str) -> None:
    print(f"  FAIL  {name:<10} {detail}")


def check_settings() -> Settings | None:
    try:
        s = get_settings()
    except ValidationError as e:
        _fail("config", e.errors()[0]["msg"])
        return None
    _ok(
        "config",
        f"chat={s.llm_provider}:{s.chat_model_name}  "
        f"embed={s.embed_provider}:{s.embed_model_name} ({s.embed_dimensions} dims)",
    )
    return s


def check_postgres(s: Settings) -> bool:
    try:
        with psycopg.connect(s.database_url.get_secret_value(), connect_timeout=5) as conn:
            server = conn.execute("SHOW server_version").fetchone()
            ext = conn.execute(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            ).fetchone()
    except psycopg.OperationalError as e:
        _fail("postgres", f"{e}".strip().splitlines()[0] + "  (is `docker compose up -d` running?)")
        return False
    if not ext:
        _fail("postgres", "connected, but the pgvector extension is missing")
        return False
    _ok("postgres", f"PostgreSQL {server[0] if server else '?'}, pgvector {ext[0]}")
    return True


def check_aws(s: Settings) -> bool:
    try:
        session = boto3.Session(profile_name=s.aws_profile, region_name=s.aws_region)
        who = session.client("sts").get_caller_identity()
    except (BotoCoreError, ClientError) as e:
        _fail("aws", f"{e}  (try: aws sso login --profile {s.aws_profile})")
        return False
    role = who["Arn"].split(":", 5)[-1]
    _ok("aws", f"account {who['Account']}, {role}, region {s.aws_region}")
    return True


def main() -> None:
    print("InsureAssist doctor")
    s = check_settings()
    results = [s is not None]
    if s:
        results += [check_postgres(s), check_aws(s)]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
