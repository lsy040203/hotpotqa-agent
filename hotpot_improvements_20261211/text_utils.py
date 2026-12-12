"""Lexical normalization shared by state and grounded semantic rules."""
import re
import unicodedata


def tokens(text):
    text = unicodedata.normalize('NFKD', text.casefold())
    return re.findall(r'[^\W_]+', ''.join(c for c in text if not unicodedata.combining(c)))


def alias(title):
    return re.sub(r'\s*\([^()]*\)\s*$', '', title).strip() or title


def same(a, b):
    return bool(tokens(a)) and tokens(a) == tokens(b)
