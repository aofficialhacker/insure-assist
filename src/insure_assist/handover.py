"""Handing a conversation over to a person: contact checks and the request record."""

import re

from insure_assist.db import connect

_PHONE = re.compile(r"^(\+91)?[6-9]\d{9}$")  # Indian mobile: 10 digits starting 6-9
_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.IGNORECASE)


def normalize_contact(text: str) -> str | None:
    """A cleaned phone number or email, or None if it is neither."""
    raw = text.strip()
    phone = re.sub(r"[\s\-()]", "", raw)
    if _PHONE.match(phone):
        return phone
    if _EMAIL.match(raw):
        return raw.lower()
    return None


def mask_contact(contact: str) -> str:
    """For logs and screens: enough to recognise it, not enough to use it."""
    if "@" in contact:
        name, domain = contact.split("@", 1)
        return f"{name[:1]}***@{domain}"
    return f"{'*' * (len(contact) - 4)}{contact[-4:]}"


def create_request(thread_id: str, question: str, contact: str) -> int:
    with connect(vectors=False) as conn:
        row = conn.execute(
            "INSERT INTO handover_requests (thread_id, question, contact)"
            " VALUES (%s, %s, %s) RETURNING id",
            (thread_id, question, contact),
        ).fetchone()
    assert row is not None  # noqa: S101  # RETURNING always yields a row
    return int(row[0])
