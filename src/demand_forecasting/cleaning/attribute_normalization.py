import re
import pandas as pd


CUSTOMER_ALIASES = {
    "apex tier one": "Apex Tier One",
    "atlas mideast components": "Atlas Mideast Components",
    "crestline manufacturing": "Crestline Manufacturing",
    "falcon gulf motors": "Falcon Gulf Motors",
    "helios auto parts": "Helios Auto Parts",
    "kestrel mobility": "Kestrel Mobility",
    "meridian assembly": "Meridian Assembly",
    "nexon motor group": "Nexon Motor Group",
    "orion driveline": "Orion Driveline",
    "quantum drive systems": "Quantum Drive Systems",
    "solaris automotive": "Solaris Automotive",
    "vantara auto": "Vantara Auto",

    # Known historical spelling errors from the attribute audit
    "meridia assembly": "Meridian Assembly",
    "falon gulf motors": "Falcon Gulf Motors",
    "atlas midast components": "Atlas Mideast Components",
    "atla mideast components": "Atlas Mideast Components",
    "quantum drive sytems": "Quantum Drive Systems",
    "kstrel mobility": "Kestrel Mobility",
    "nexon motor grop": "Nexon Motor Group",
    "apx tier one": "Apex Tier One",
    "apex tier oe": "Apex Tier One",
}


CHANNEL_ALIASES = {
    "after market": "Aftermarket",
    "aftermarket": "Aftermarket",
    "direct oem": "Direct OEM",
    "oem direct": "Direct OEM",
    "export": "Export",
    "t1 distributor": "Tier-1 Distributor",
    "tier 1 distributor": "Tier-1 Distributor",
}


def _normalize_text(value):
    if pd.isna(value):
        return value

    value = str(value).strip().casefold()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[.,]", "", value)
    value = re.sub(r"\s+(inc|incorporated)$", "", value)

    return value.strip()


def normalize_customer_name(value):
    normalized = _normalize_text(value)

    if pd.isna(normalized):
        return normalized

    return CUSTOMER_ALIASES.get(normalized, normalized)


def normalize_sales_channel(value):
    normalized = _normalize_text(value)

    if pd.isna(normalized):
        return normalized

    normalized = re.sub(r"[-_]+", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized).strip()

    return CHANNEL_ALIASES.get(normalized, normalized)
