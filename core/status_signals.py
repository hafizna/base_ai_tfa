"""Shared protection operate naming; commands/pickups are not trip evidence."""
import re


def is_protection_operate(name: str) -> bool:
    nm = name.upper()
    operate = (re.search(r"(?:^|[._\s])OP(?:[._\s]|$)", nm) is not None
               or "TRIP" in nm or re.search(r"\bTRP[ABC]?\b", nm) is not None
               or "OP_PROT" in nm.replace(" ", ""))
    standing = any(token in nm for token in (
        ".ON", ".OFF", ".VALID", ".READY", ".BLOCKED", "_OK", "PKP", "PICKUP", "PICK UP",
        "ALM", "ALARM", "MODE", "SWITCH", "HEALTHY", "INPROG", "ACTIVE", "SYNC", "GPS", "IRIG",
        "CLOCK", "TIME", "COMM", "CHANNEL", "TELE", "PLCC", "TRIP CIRCUIT", "TRIP CKT", "TC FAIL",
        "ENABLE", "ARM", "TRIP INIT", "TRIP BLOCK",
    ))
    return operate and not standing
