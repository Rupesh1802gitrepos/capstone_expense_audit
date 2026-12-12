"""City tiers from the policy's Definitions table (Section 2).

Tier 1 is listed by name in the policy. Tier 2 is "other state capitals and cities with a
population above 1 million", which is vague, so we fix an explicit list here.
Everything else in India is Tier 3.
"""
from __future__ import annotations

import re
from typing import Optional

# alias -> canonical name
_ALIASES = {
    "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
    "bombay": "Mumbai", "mumbai": "Mumbai", "navi mumbai": "Mumbai", "thane": "Mumbai",
    "delhi": "Delhi NCR", "new delhi": "Delhi NCR", "delhi ncr": "Delhi NCR", "gurgaon": "Delhi NCR",
    "gurugram": "Delhi NCR", "noida": "Delhi NCR", "greater noida": "Delhi NCR", "ghaziabad": "Delhi NCR",
    "faridabad": "Delhi NCR",
    "madras": "Chennai", "chennai": "Chennai",
    "hyderabad": "Hyderabad", "secunderabad": "Hyderabad",
    "calcutta": "Kolkata", "kolkata": "Kolkata",
    "pune": "Pune", "poona": "Pune",
    "ahmedabad": "Ahmedabad",
    "cochin": "Kochi", "kochi": "Kochi", "ernakulam": "Kochi",
    "trivandrum": "Thiruvananthapuram", "thiruvananthapuram": "Thiruvananthapuram",
    "vizag": "Visakhapatnam", "visakhapatnam": "Visakhapatnam",
    "mysore": "Mysuru", "mysuru": "Mysuru",
    "allahabad": "Prayagraj", "prayagraj": "Prayagraj",
    "baroda": "Vadodara", "vadodara": "Vadodara",
    "benares": "Varanasi", "varanasi": "Varanasi",
    "panaji": "Panaji", "panjim": "Panaji",
}

TIER1 = {"Mumbai", "Delhi NCR", "Bengaluru", "Chennai", "Hyderabad", "Kolkata", "Pune", "Ahmedabad"}

TIER2 = {
    # examples named in the policy
    "Lucknow", "Jaipur", "Indore", "Kochi",
    # state / UT capitals
    "Bhopal", "Patna", "Chandigarh", "Bhubaneswar", "Thiruvananthapuram", "Guwahati", "Dispur", "Dehradun",
    "Ranchi", "Raipur", "Gandhinagar", "Shimla", "Panaji", "Srinagar", "Jammu", "Amaravati", "Imphal",
    "Shillong", "Aizawl", "Kohima", "Agartala", "Itanagar", "Gangtok", "Puducherry", "Port Blair", "Leh",
    # other cities above 1 million
    "Surat", "Vadodara", "Rajkot", "Nagpur", "Nashik", "Aurangabad", "Solapur", "Kanpur", "Agra", "Varanasi",
    "Meerut", "Prayagraj", "Ludhiana", "Amritsar", "Jodhpur", "Kota", "Gwalior", "Jabalpur",
    "Coimbatore", "Madurai", "Tiruchirappalli", "Visakhapatnam", "Vijayawada", "Mysuru", "Hubli",
    "Dhanbad", "Jamshedpur", "Asansol", "Howrah", "Vasai",
}

_KNOWN = {c.lower(): c for c in TIER1 | TIER2} | _ALIASES


def canonical_city(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    key = re.sub(r"[^a-z ]", " ", name.lower())
    key = re.sub(r"\s+", " ", key).strip()
    if key in _KNOWN:
        return _KNOWN[key]
    return name.strip().title()


def city_tier(city: Optional[str], international: bool = False) -> str:
    """'tier1' | 'tier2' | 'tier3' | 'international'."""
    if international:
        return "international"
    c = canonical_city(city)
    if c in TIER1:
        return "tier1"
    if c in TIER2:
        return "tier2"
    return "tier3"


def find_city_in_text(text: Optional[str]) -> Optional[str]:
    """Find a known city name inside an address, e.g. 'Main market, Jaipur 302001' -> 'Jaipur'.
    Longest names first so 'Navi Mumbai' wins over 'Mumbai'."""
    if not text:
        return None
    low = " " + re.sub(r"[^a-z ]", " ", text.lower()) + " "
    for key in sorted(_KNOWN, key=len, reverse=True):
        if f" {key} " in low:
            return _KNOWN[key]
    return None


def same_city(a: Optional[str], b: Optional[str]) -> bool:
    return bool(a and b and canonical_city(a) == canonical_city(b))
