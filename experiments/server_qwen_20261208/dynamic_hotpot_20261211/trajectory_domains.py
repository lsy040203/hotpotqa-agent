"""Domain features and grounded hints for the official planning interface."""

from dataclasses import dataclass
import json
from math import log1p
import re


STOP = frozenset('a an and are as at be been by did do does for from had has have how i in into is it of on or that the their this to was were what when where which who with you your'.split())
WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
BRACKET = re.compile(r'^(search|click|read|finish)\[(.+)\]$', re.S | re.I)
ITEM = re.compile(r'(?=[a-z0-9]{10}$)(?=.*\d)[a-z0-9]+$', re.I)
PRICE_LIMIT = re.compile(
    r'\b(?:under|below|less than|lower than|no more than|at most|up to)\s*'
    r'(?:\$\s*([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?)\s*(?:dollars?|usd)\b)',
    re.I,
)
PAGE_PRICE = re.compile(r'\bprice\s*:\s*\$\s*([\d,.]+)', re.I)
TAKE = re.compile(r'^take (.+?) from (.+)$')
PLACE = re.compile(r'^(?:put|move|place) (.+?) (?:in/on|inside|in|on|to|into) (.+)$')
PROCESS = re.compile(r'^(heat|cool|clean) (.+?) with (.+)$')
ALIASES = {
    'take': 'acquire', 'put': 'place', 'move': 'place',
    'place': 'place', 'open': 'open', 'go': 'navigate', 'examine': 'inspect',
    'look': 'inspect', 'use': 'light', 'turn': 'light', 'clean': 'clean',
    'heat': 'heat', 'cool': 'cool',
}


ActionHints = tuple[str, ...]


@dataclass(frozen=True)
class Stage:
    steps: ActionHints
    hints: ActionHints


def keywords(text):
    return [w for w in WORD.findall(text.lower()) if w not in STOP]


def action_parts(value):
    match = BRACKET.fullmatch(value.strip())
    return (match[1].lower(), match[2].strip()) if match else ('', '')


def action_kind(domain, action):
    if domain == 'alfworld':
        return ALIASES.get(action.lower().split(' ', 1)[0], '')
    verb, label = action_parts(action)
    if domain == 'hotpotqa' or verb != 'click':
        return verb
    label = label.lower()
    if label == 'buy now':
        return 'buy'
    if label in {'next >', '< prev', 'back to search', 'next', 'prev'}:
        return 'navigate'
    if label in {'description', 'features', 'reviews', 'attributes'}:
        return 'inspect'
    return 'product' if ITEM.fullmatch(label) else 'option'


def goal_profile(domain, goal):
    lower = goal.lower()
    if domain == 'alfworld':
        for label, pattern in (
            ('heat', r'\b(?:heat|heated|hot|warm|warming)\b'),
            ('cool', r'\b(?:cool|cooled|cold|chilled|chill)\b'),
            ('clean', r'\b(?:clean|cleaned|washed|wash)\b'),
            ('light', r'\b(?:lamp|light|look at|examine)\b'),
            ('double', r'\b(?:two|2|pair of)\b'),
        ):
            if re.search(pattern, lower):
                return label
        return 'place'
    if domain == 'hotpotqa':
        if re.search(r'\b(?:both|either|neither|same|earlier|later|older|younger|more|less|higher|lower)\b', lower):
            return 'comparison'
        if re.match(r'^(?:is|are|was|were|did|do|does|has|have|can)\b', lower):
            return 'yes-no'
        return 'bridge'
    return 'budget' if PRICE_LIMIT.search(goal) else 'shopping'


def valid_history(state):
    return [entry['action'] for entry in state.history
            if entry.get('valid') is True and isinstance(entry.get('action'), str)]


def identity(entity):
    return ' '.join(keywords(re.sub(r'\s+\d+$', '', entity.strip())))


def mentions(entity, goal):
    name = identity(entity)
    if not name:
        return False
    terms = keywords(goal)
    normalized = ' '.join(terms)
    if re.search(rf'(?<!\w){re.escape(name)}(?:s|es)?(?!\w)', normalized):
        return True
    if ' ' in name:
        return False
    variants = {name, name + 's', name + 'es'}
    return any(''.join(terms[i:i + size]) in variants
               for size in (2, 3) for i in range(len(terms) - size + 1))


def one_command(actions, reason):
    if len(actions) == 1:
        return (f'{reason} Current available command: {actions[0]!r}.',)
    return ()


def alfworld_stage(state, profile):
    holding, processed = set(), set()
    for action in valid_history(state):
        lower = action.lower()
        if match := TAKE.fullmatch(lower):
            holding.add(match[1])
        elif match := PLACE.fullmatch(lower):
            holding.discard(match[1])
        elif match := PROCESS.fullmatch(lower):
            if match[1] == profile:
                processed.add(match[2])
    targets = {obj for obj in holding if mentions(obj, state.goal)}
    actions = [(raw, raw.lower()) for raw in state.available_actions]
    if not targets:
        picks = [raw for raw, text in actions if (m := TAKE.fullmatch(text)) and mentions(m[1], state.goal)]
        return Stage(('acquire', 'open', 'navigate'), one_command(picks, 'Pick up the requested object if it is not already placed.')
                     or ('Look for the target object first; inspect unvisited plausible receptacles before revisiting the same location.',))
    if profile in ('heat', 'clean', 'cool') and targets - processed:
        operations = [raw for raw, text in actions if (m := PROCESS.fullmatch(text))
                      and m[1] == profile and m[2] in targets - processed]
        device = {'heat': 'microwave', 'clean': 'sink basin', 'cool': 'fridge'}[profile]
        return Stage((profile, 'navigate', 'open'), one_command(operations, 'The target is held; perform its required operation.')
                     or (f'The target is held. Find the {device}, perform the required {profile} action, then move it to the final receptacle.',))
    if profile == 'light':
        return Stage(('light', 'inspect', 'navigate'), ('Keep holding the object while finding and using the lamp specified by the task.',))
    goal_parts = re.split(r'\b(?:in/on|into|inside|onto|in|on|to)\b', state.goal, flags=re.I)
    destination = goal_parts[-1] if len(goal_parts) > 1 else state.goal
    places = [raw for raw, text in actions if (m := PLACE.fullmatch(text)) and m[1] in targets
              and mentions(m[2], destination)]
    instruction = 'Place the held target in the requested receptacle; after placing one, find the second distinct object.' if profile == 'double' else 'Place the held target in the requested final receptacle and preserve any completed treatment.'
    return Stage(('place', 'open', 'navigate'), one_command(places, instruction) or (instruction,))


def amount(value):
    try:
        return float(value.replace(',', ''))
    except ValueError:
        return None


def webshop_stage(state):
    actions = set(state.available_actions)
    if 'click[buy now]' in actions:
        hints = ['Check requested options against the selected values, then buy only when the product and price match.']
        cap = PRICE_LIMIT.search(state.goal)
        price = PAGE_PRICE.search(state.observation)
        if cap and price:
            limit, current = amount(cap[1] or cap[2]), amount(price[1])
            if limit is not None and current is not None and current > limit:
                return Stage(('navigate', 'search'), ('The listed price exceeds the task budget. Return to the results and inspect a different product.',))
        options = [item for item in state.available_actions
                   if action_kind('webshop', item) == 'option' and mentions(action_parts(item)[1], state.goal)]
        selected = set(valid_history(state))
        hints.extend(one_command([item for item in options if item not in selected],
                                 'This visible option matches a requested specification. Check whether it is selected.'))
        return Stage(('option', 'inspect', 'buy'), tuple(hints))
    if any(action_kind('webshop', item) == 'product' for item in actions):
        return Stage(('product', 'inspect', 'navigate'), ('Compare visible product titles against the product type and distinctive attributes. Open a plausible new candidate and verify price and selectable options on its page.',))
    return Stage(('search', 'navigate'), ('Search with the product type and two or three distinctive attributes. If results are poor, vary an attribute or shorten the query. Use a visible back control when search is unavailable.',))


def json_value(text):
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


def contains_words(haystack, needle):
    return bool(needle) and f' {" ".join(needle)} ' in haystack


def rank_hotpot_reads(question, documents, previous, profile):
    """Rank visible hits only, optionally linking titles from a document read in this episode."""
    from rank_bm25 import BM25Okapi

    if not documents:
        return []
    query = keywords(question)
    query_phrase = f' {" ".join(query)} '
    qterms = set(query)
    features = [(hit, keywords(str(hit.get('title', ''))), keywords(str(hit.get('snippet', ''))[:1200]))
                for hit in documents]
    supports = [set(title) | set(body) for _, title, body in features]
    idf = {word: log1p(len(features) / (1 + sum(word in support for support in supports)))
           for word in qterms}
    known = set(keywords(str(previous.get('title', '')))) if previous else set()
    unmet = qterms - known if profile in ('comparison', 'yes-no') else qterms
    passage = f' {" ".join(keywords(str(previous.get("text", ""))[:3500]))} ' if previous else ''
    bm25 = BM25Okapi([title * 2 + body or ['empty'] for _, title, body in features])
    lexical = bm25.get_scores([word for word in query if word in unmet])
    floor = min(lexical)
    span = max(max(lexical) - floor, 1e-9)
    base = max(1.0, sum(idf.values()))
    ranked = []
    for (hit, title, body), bm25_score in zip(features, lexical):
        title_set = set(title)
        overlap = sum(idf[word] for word in sorted(unmet & title_set))
        context = sum(idf[word] for word in sorted(unmet & set(body))) / base
        exact = contains_words(query_phrase, title)
        mentions = bool(passage) and (len(title) > 1 or bool(title and len(title[0]) >= 5)) and contains_words(passage, title)
        precision = len(unmet & title_set) / max(1, len(title_set))
        bridge_weight = 1.30 if profile == 'bridge' else 0.40
        bridge = bridge_weight * mentions
        bm25_weight = 2.5 if not previous else 1.0
        score = (bm25_weight * (bm25_score - floor) / span + 1.6 * exact + 1.50 * overlap / base
                 + 0.85 * precision + 0.70 * context + bridge)
        ranked.append((score, hit, mentions))
    ranked.sort(key=lambda item: -item[0])
    if previous and not ranked[0][2]:
        # An unlinked title can break a close tie. A larger jump needs a title
        # mentioned in the document read in the current episode.
        static = rank_hotpot_reads(question, documents, None, profile)
        if ranked[0][1] not in static[:2]:
            return static
    return [hit for _, hit, _ in ranked]


def hotpot_evidence(state, actions, current):
    """Recover documents and result lists from this episode's actual tool returns."""
    windows, read = [], {}
    for record in state.history:
        if record.get('valid') is not True or not isinstance(record.get('action'), str):
            continue
        verb, _ = action_parts(record['action'])
        observed = json_value(record.get('observation'))
        if verb == 'search' and isinstance(observed, list):
            windows.append(observed)
        elif verb == 'read':
            # Older traces may store the preceding search only in `before`.
            before = json_value(record.get('before'))
            if isinstance(before, list):
                windows.append(before)
            if isinstance(observed, dict) and isinstance(observed.get('id'), str) and 'text' in observed:
                read[observed['id']] = observed
    if isinstance(current, list):
        windows.append(current)
    elif isinstance(current, dict) and isinstance(current.get('id'), str) and 'text' in current:
        read[current['id']] = current

    read_ids = {value for verb, value in actions if verb == 'read'}
    read_titles = {str(doc.get('title', '')).casefold().strip() for doc in read.values()}
    available = set(state.available_actions)
    candidates, seen_ids, seen_titles = [], set(read_ids), set(read_titles)
    for window in reversed(windows):
        for hit in window:
            if not isinstance(hit, dict) or not isinstance(hit.get('id'), str):
                continue
            doc_id = hit['id']
            title = str(hit.get('title', '')).casefold().strip()
            if doc_id in seen_ids or title in seen_titles or f'read[{doc_id}]' not in available:
                continue
            seen_ids.add(doc_id)
            seen_titles.add(title)
            candidates.append(hit)
        if len(candidates) >= 30:
            break
    return read_ids, tuple(read.values()), candidates[:30]


def hotpot_passages(documents, question_words):
    """Surface short quotations from documents actually read during this task."""
    qterms = set(question_words)
    scored = []
    for document in documents:
        title = str(document.get('title', '')).strip()
        if not title:
            continue
        relevant = qterms - set(keywords(title))
        sentences = re.split(r'(?<=[.!?])\s+|\n+', str(document['text'])[:4000])
        best = max(sentences, key=lambda sentence: len(relevant.intersection(keywords(sentence))), default='').strip()
        overlap = len(relevant.intersection(keywords(best)))
        if overlap:
            scored.append((overlap, title, ' '.join(best.split())[:150]))
    scored.sort(key=lambda row: -row[0])
    passages, emitted_titles = [], set()
    for _, title, passage in scored:
        key = title.casefold()
        if key not in emitted_titles:
            passages.append(f'{title[:55]} says: “{passage}”')
            emitted_titles.add(key)
        if len(passages) == 2:
            break
    return tuple(passages)


def hotpot_stage(state, profile):
    history = valid_history(state)
    actions = [action_parts(action) for action in history]
    current = json_value(state.observation)
    hints = []
    read_ids, read_docs, hits = hotpot_evidence(state, actions, current)
    previous = read_docs[-1] if read_docs else None
    question_words = keywords(state.goal)
    ranking = rank_hotpot_reads(state.goal, hits, previous, profile)
    if ranking:
        hit = ranking[0]
        title = str(hit.get('title', ''))[:100]
        if set(question_words).intersection(keywords(title + ' ' + str(hit.get('snippet', '')))) or previous:
            hints.append(f"An unread candidate is read[{hit['id']}] ({title}). Read it if it can verify the missing fact.")
    if previous and len(read_ids) == 1 and profile in {'comparison', 'yes-no'}:
        title = str(previous.get('title', ''))[:100]
        if title:
            hints.append(f'You already read {title}. Verify the corresponding attribute for the other subject before comparing.')
    if profile in {'comparison', 'yes-no'}:
        hints.append('Verify the same attribute for both subjects. Return the exact field the question asks for, such as a type, date, name, or yes/no.')
    elif len(read_ids) < 2:
        hints.append('Find the bridge entity first. Search that specific name from the current evidence, read the supporting document, then finish with only the requested short answer.')
    if not history:
        return Stage(('search', 'read'), ('Search for a distinctive named entity from the question before trying a longer query.', *hints))
    if len(read_ids) >= 2:
        hints.append('Document count is not evidence completeness. Follow intermediate entities even when their titles are absent from the question; an earlier read may be irrelevant.')
        hints.append('If the documents already establish the requested fact, submit the concise answer. Otherwise, search for the specific fact that is still missing.')
        hints.extend(hotpot_passages(read_docs, question_words))
    if actions[-1][0] == 'search':
        query = keywords(actions[-1][1])
        if any(verb == 'search' and keywords(value) == query for verb, value in actions[:-1]):
            hints.append('The current query has already been tried. Read a relevant result or search for a different entity.')
    if len(read_ids) >= 2:
        return Stage(('read', 'search', 'finish'), tuple(hints))
    return Stage(('read', 'search', 'finish') if isinstance(current, list) else ('search', 'read', 'finish'), tuple(hints))


def plan_stage(state, profile):
    if state.domain == 'alfworld':
        return alfworld_stage(state, profile)
    if state.domain == 'webshop':
        return webshop_stage(state)
    return hotpot_stage(state, profile)
