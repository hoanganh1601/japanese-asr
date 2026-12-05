"""Keep Japanese wording unless a second decode confirms an extra repetition."""

from __future__ import annotations

import re
import unicodedata


# Match a list item said at least three times with the same conjunction.
_REPEATED_ITEM = re.compile(
    r"(?P<item>[ぁ-ゖァ-ヺ㐀-鿿々ー]{2,12}?)(?P<join>[、,\s]*[とや][、,\s]*)"
    r"(?P=item)(?:(?P=join)(?P=item))+"
)


def _compact(text: str) -> str:
    return "".join(
        char for char in unicodedata.normalize("NFKC", text)
        if not char.isspace() and not unicodedata.category(char).startswith("P")
    )


def has_repeated_jap_item(text: str) -> bool:
    return _REPEATED_ITEM.search(text) is not None


def repair_jap_repeated_items(text: str, base_text: str) -> str:
    """Only remove surplus copies when the base decode agrees on both sides."""
    reference = _compact(base_text)
    for match in reversed(list(_REPEATED_ITEM.finditer(text))):
        before = _compact(text[:match.start()])[-8:]
        after = _compact(text[match.end():])[:8]
        if len(before) < 4 or len(after) < 3:
            continue
        item, join = match.group("item", "join")
        keep = item + join + item
        expected = before + _compact(keep) + after
        original = before + _compact(match[0]) + after
        if reference.count(expected) == 1 and original not in reference:
            text = text[:match.start()] + keep + text[match.end():]
    return text
