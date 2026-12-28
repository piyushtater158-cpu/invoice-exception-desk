"""Parse model output that should be a JSON object.

Small local models often wrap JSON in markdown fences or emit a thinking block
before the object. Extraction and the judge both need one shared unwrap so a
fence is not scored as a hard parse failure when the object itself is valid.
"""
from __future__ import annotations

import json
import re

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_object(text: str) -> dict:
    if not isinstance(text, str):
        raise ValueError("Model response was not text")

    cleaned = _THINK_BLOCK.sub("", text).strip()
    if re.search(r"<think>", cleaned, re.IGNORECASE):
        raise ValueError("Model response opened a thinking block that never closed")
    cleaned = _FENCE.sub("", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Model response did not contain a JSON object")
    # Slicing from the first "{" to the last "}" and parsing that slice as
    # JSON can only ever succeed on an object -- no other JSON value (array,
    # string, number, bool, null) starts with "{", so a successful parse here
    # is always a dict; there is nothing left to validate.
    return json.loads(cleaned[start : end + 1])
