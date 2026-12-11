"""Shared, advisory controls for diagnostic HotpotQA comparisons.

This module never executes actions, reads answers, or changes official limits.
Both comparison methods receive identical tool and search-loop instructions.
"""
from collections import Counter
import re
import unicodedata

ACTION = re.compile(r"^(search|read|finish)\[(.+)\]$", re.I | re.S)
WORD = re.compile(r"[^\W_]+", re.UNICODE)


def query_key(text):
    folded = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(c for c in folded if not unicodedata.combining(c))
    # The official search is an OR of unique terms, so order cannot add evidence.
    stop = {'the', 'a', 'an', 'of', 'in', 'on', 'is', 'are', 'was', 'were',
            'and', 'or', 'to', 'which', 'what', 'who', 'did', 'does', 'do'}
    return tuple(sorted(set(WORD.findall(folded)) - stop))


def search_counts(state):
    counts = Counter()
    labels = {}
    for row in state.history:
        if row.get("valid") is not True:
            continue
        match = ACTION.fullmatch(str(row.get("action", "")).strip())
        if match and match[1].lower() == "search":
            key = query_key(match[2])
            counts[key] += 1
            labels[key] = match[2].strip()
    return counts, labels


def control_guidance(state):
    lines = [
        'ACTION CONTRACT: Every search, read, and final submission must be an actual '
        'hotpotqa_step tool call with JSON {"action":"verb[content]"}. '
        'Writing finish[...] in normal assistant text does not submit an answer. '
        'When ready, call hotpotqa_step with action finish[your concise answer]; '
        'do not end with a prose answer.',
        'EVIDENCE AUDIT: Identify the requested entity or attribute and the direction '
        'of each relation. Verify it from current-task tool returns. Two read '
        'documents do not guarantee a complete evidence chain. Continue reading '
        'or searching when the requested relation is still missing. For comparisons, '
        'verify the same attribute for both subjects; return the requested type, '
        'date, role, or name, rather than a related entity.',
        'SEARCH CONTROL: Repeating the same OR-search terms, even in another order, '
        'adds no evidence. After an unproductive search, read a relevant discovered '
        'candidate or search a different entity/relation supported by the evidence. '
        'Reconsider the first entity if later searches fail; do not assume every '
        'mentioned person, team, or organization is the requested one.',
    ]
    counts, labels = search_counts(state)
    repeated = sorted((key for key, count in counts.items() if count >= 2),
                      key=lambda key: (-counts[key], key))[:3]
    if repeated:
        queries = '; '.join(f'{labels[key][:180]} ({counts[key]} times)' for key in repeated)
        lines.insert(0, 'LOOP RECOVERY: Do not issue these already repeated queries again: '
                     + queries + '. Change the evidence branch or read an unread relevant '
                     'result. A word-order change is not a new search.')
    if re.search(r'\bwhat\s+(?:type|kind)\b', state.goal, re.I):
        lines.append('ANSWER FIELD: The question requests a type/category. Submit the '
                     'category stated in the evidence, not the subject\'s name.')
    return '\n'.join(lines)
