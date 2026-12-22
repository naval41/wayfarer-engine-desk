"""The travel desk's tools. They run here, in our backend; the model only asks for them.

The "database" belongs to the visitor: the page shows it, the visitor can edit it, and every chat request
brings the current version with it (checked and size-limited here). So a change shows up in the very next
answer, and one visitor's edits never reach another visitor. DEFAULT_DB is what a new page starts with.
"""
import json
import re

DEFAULT_BOOKINGS = {
    "TRV-1042": {"passenger": "Priya Shah", "flight": "WF212", "route": "Bengaluru (BLR) to London Heathrow (LHR)",
                 "date": "14 Jan 2027", "departure": "09:40", "seat": "23A", "baggage": "2 x 23 kg",
                 "hotel": "The Strand Palace, 3 nights from 14 Jan", "status": "confirmed"},
    "TRV-2077": {"passenger": "Arjun Mehta", "flight": "WF118", "route": "Delhi (DEL) to Dubai (DXB)",
                 "date": "9 Jan 2027", "departure": "22:15", "seat": "none",
                 "status": "cancelled by the airline", "refund": "Rs 18,400, sent to the original card, 5 to 7 working days"},
    "TRV-3310": {"passenger": "Meera Iyer", "flight": "WF405", "route": "Mumbai (BOM) to Singapore (SIN)",
                 "date": "22 Jan 2027", "departure": "01:30", "seat": "waitlisted, position 4", "baggage": "1 x 30 kg",
                 "status": "confirmed, seat waitlisted"},
    "TRV-4588": {"passenger": "Kabir Rao", "flight": "WF77", "route": "Chennai (MAA) to Colombo (CMB)",
                 "date": "3 Feb 2027", "departure": "11:05", "seat": "12C", "baggage": "1 x 20 kg",
                 "hotel": "Galle Face Hotel, 2 nights from 3 Feb", "status": "payment pending, pay by 25 Jan or it is released"},
}

DEFAULT_FLIGHTS = {
    "WF212": {"status": "on time", "gate": "B7", "scheduled": "09:40", "terminal": "T2"},
    "WF118": {"status": "cancelled (crew shortage)", "next_option": "WF120 on 10 Jan at 06:30, seats available"},
    "WF405": {"status": "delayed by 45 minutes", "new_departure": "02:15", "gate": "3", "terminal": "T2"},
    "WF77": {"status": "on time", "gate": "not assigned yet", "scheduled": "11:05", "terminal": "T1"},
}

DEFAULT_DB = {"bookings": DEFAULT_BOOKINGS, "flights": DEFAULT_FLIGHTS}

TOOLS = [
    {"type": "function", "function": {
        "name": "lookup_booking",
        "description": "Look up a Wayfarer Travel booking by its booking reference (like TRV-1042). "
                       "Returns the passenger, flight, route, date, seat, baggage, hotel and booking status.",
        "parameters": {"type": "object",
                       "properties": {"booking_ref": {"type": "string", "description": "The booking reference, e.g. TRV-1042"}},
                       "required": ["booking_ref"]}}},
    {"type": "function", "function": {
        "name": "flight_status",
        "description": "Live status of a Wayfarer flight by flight number (like WF212): on time, delayed or "
                       "cancelled, gate and terminal.",
        "parameters": {"type": "object",
                       "properties": {"flight_number": {"type": "string", "description": "The flight number, e.g. WF212"}},
                       "required": ["flight_number"]}}},
]

BOOKING_RE = re.compile(r"\bTRV[-\s]?(\d{4})\b", re.I)
FLIGHT_RE = re.compile(r"\bWF\s?(\d{2,4})\b", re.I)

# limits for the visitor's database
MAX_RECORDS = 40
MAX_FIELDS = 16
MAX_KEY_CHARS = 32
MAX_VALUE_CHARS = 300


class DatabaseError(ValueError):
    """User-safe text about what is wrong with the visitor's database."""


def clean_db(db) -> dict:
    """The visitor's database, checked: {"bookings": {ref: {field: value}}, "flights": {...}}, small, flat,
    text or numbers only. None means the default."""
    if db is None:
        return DEFAULT_DB
    if not isinstance(db, dict) or set(db) - {"bookings", "flights"}:
        raise DatabaseError('The database must be an object with "bookings" and "flights".')
    out = {}
    for table in ("bookings", "flights"):
        rows = db.get(table, {})
        if not isinstance(rows, dict) or len(rows) > MAX_RECORDS:
            raise DatabaseError(f'"{table}" must be an object with at most {MAX_RECORDS} records.')
        clean_rows = {}
        for key, rec in rows.items():
            if not isinstance(key, str) or not 0 < len(key) <= MAX_KEY_CHARS:
                raise DatabaseError(f"A {table} key is empty or too long.")
            if not isinstance(rec, dict) or len(rec) > MAX_FIELDS:
                raise DatabaseError(f"{key[:32]}: a record must be an object with at most {MAX_FIELDS} fields.")
            clean = {}
            for field, value in rec.items():
                if not isinstance(field, str) or not 0 < len(field) <= MAX_KEY_CHARS:
                    raise DatabaseError(f"{key[:32]}: a field name is empty or too long.")
                if isinstance(value, bool) or not isinstance(value, (str, int, float)) or len(str(value)) > MAX_VALUE_CHARS:
                    raise DatabaseError(f"{key[:32]}.{field[:32]}: values must be text or numbers, "
                                        f"{MAX_VALUE_CHARS} characters at most.")
                clean[field] = value
            clean_rows[key.strip().upper()] = clean
        out[table] = clean_rows
    return out


def lookup_booking(booking_ref: str, db: dict) -> dict:
    m = BOOKING_RE.search(str(booking_ref))
    ref = f"TRV-{m.group(1)}" if m else str(booking_ref).strip().upper()[:20]
    found = db["bookings"].get(ref)
    return {"booking_ref": ref, **found} if found else {"booking_ref": ref, "error": "no booking with this reference"}


def flight_status(flight_number: str, db: dict) -> dict:
    m = FLIGHT_RE.search(str(flight_number))
    num = f"WF{m.group(1)}" if m else str(flight_number).strip().upper()[:20]
    found = db["flights"].get(num)
    return {"flight": num, **found} if found else {"flight": num, "error": "no flight with this number"}


FUNCTIONS = {"lookup_booking": (lookup_booking, "booking_ref"), "flight_status": (flight_status, "flight_number")}


def run(name: str, arguments: str, db: dict = DEFAULT_DB) -> dict:
    """Run one tool call the model asked for, against the visitor's database. Bad names or arguments become
    an error result the model can read, never an exception."""
    entry = FUNCTIONS.get(name)
    if entry is None:
        return {"error": f"unknown tool {name[:40]!r}"}
    fn, param = entry
    try:
        args = json.loads(arguments or "{}")
        if not isinstance(args, dict):
            raise ValueError
        return fn(str(args.get(param, ""))[:100], db)
    except (ValueError, TypeError):
        return {"error": "the tool arguments were not valid JSON"}


def references_in(text: str) -> set[str]:
    """Booking references and flight numbers mentioned in a message."""
    refs = {f"TRV-{d}" for d in BOOKING_RE.findall(text or "")}
    refs |= {f"WF{d}" for d in FLIGHT_RE.findall(text or "")}
    return refs
