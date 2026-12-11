"""Train CPU document rankers on original HotpotQA train, then evaluate two reads."""

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi


WORD = re.compile(r'[^\W_]+', re.UNICODE)
LEGACY_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
STOP = frozenset('a an and are as at be been by did do does for from had has have how i in into is it of on or that the their this to was were what when where which who with you your'.split())
COMPARE = re.compile(r'\b(?:both|either|neither|same|earlier|later|older|younger|more|less|higher|lower)\b', re.I)
BOOLEAN = re.compile(r'^\s*(?:is|are|was|were|did|do|does|has|have|can)\b', re.I)


def fold(text):
    return ''.join(char for char in unicodedata.normalize('NFKD', text.casefold()) if not unicodedata.combining(char))


def tokens(text):
    return [word for word in WORD.findall(fold(text)) if word not in STOP]


def legacy_tokens(text):
    return [word for word in LEGACY_WORD.findall(text.lower()) if word not in STOP]


def phrase(sequence):
    return ' ' + ' '.join(sequence) + ' '


def exact(needle, haystack):
    return bool(needle) and phrase(needle) in haystack


def grams(text):
    return {text[i:i+3] for i in range(len(text)-2)}


def cosine(first, second):
    return len(first & second) / math.sqrt(len(first) * len(second)) if first and second else 0.0


def bm25(docs, query):
    return BM25Okapi([doc or ['empty'] for doc in docs]).get_scores(query)


@dataclass
class Case:
    question: str
    titles: list
    bodies: list
    gold: set
    index: str
    kind: str
    level: str

    @classmethod
    def from_row(cls, row):
        corpus = dict(zip(row['context']['title'], (' '.join(s) for s in row['context']['sentences'])))
        gold = set(row['supporting_facts']['title'])
        if len(gold) != 2 or not gold <= corpus.keys():
            return None
        return cls(row['question'], list(corpus), list(corpus.values()), gold, row['id'], row['type'], row['level'])


class Features:
    def __init__(self, case):
        self.case = case
        self.query = tokens(case.question)
        self.query_words = set(self.query)
        self.question_phrase = phrase(self.query)
        self.compare = bool(COMPARE.search(case.question))
        self.boolean = bool(BOOLEAN.search(case.question))
        self.titles = [tokens(title) for title in case.titles]
        self.aliases = [tokens(re.sub(r'\s*\([^()]*\)\s*$', '', title)) for title in case.titles]
        self.snippets = [' '.join(body.split(maxsplit=48)[:48]) for body in case.bodies]
        self.snippet_tokens = [tokens(snippet) for snippet in self.snippets]
        self.title_sets = [set(t) for t in self.titles]
        self.snippet_sets = [set(t) for t in self.snippet_tokens]
        self.title_grams = [grams(' '.join(t)) for t in self.aliases]
        self.window_phrases = [phrase(t) for t in self.snippet_tokens]
        self.idf = {word: math.log1p(len(self.titles) / (1 + sum(word in (t | s)
                    for t, s in zip(self.title_sets, self.snippet_sets)))) for word in self.query_words}
        query_grams = grams(' '.join(self.query))
        combined = [t * 2 + s for t, s in zip(self.titles, self.snippet_tokens)]
        combined_scores = bm25(combined, self.query)
        title_scores = bm25(self.titles, self.query)
        snippet_scores = bm25(self.snippet_tokens, self.query)
        self.base = []
        for i, (title, alias, snippet) in enumerate(zip(self.titles, self.aliases, self.snippet_sets)):
            shared = self.query_words & self.title_sets[i]
            snippet_shared = self.query_words & snippet
            alias_shared = self.query_words & set(alias)
            # Match source and destination mentions in the short snippets visible before any read.
            outlinks = sum(exact(other, self.window_phrases[i]) for j, other in enumerate(self.aliases) if j != i and len(other) >= 2)
            inlinks = sum(exact(alias, other) for j, other in enumerate(self.window_phrases) if j != i and len(alias) >= 2)
            self.base.append([
                combined_scores[i], title_scores[i], snippet_scores[i], float(exact(title, self.question_phrase)),
                float(exact(alias, self.question_phrase)), len(shared), len(alias_shared) / max(1, len(set(alias))),
                sum(self.idf[word] for word in sorted(shared)), sum(self.idf[word] for word in sorted(snippet_shared)),
                len(snippet_shared), cosine(query_grams, self.title_grams[i]), len(title), len(snippet),
                len(self.query), int(self.compare), int(self.boolean), outlinks, inlinks,
                float(exact(alias, self.window_phrases[i])),
            ])

    def second(self, first, full_text=True):
        # The selected article is the only full text accessed by this stage.
        source = self.case.bodies[first][:6500] if full_text else self.snippets[first]
        body = tokens(source)
        body_phrase = phrase(body)
        body_words = set(body)
        leading = phrase(body[:75])
        uncovered = self.query_words - self.title_sets[first]
        remaining = [i for i in range(len(self.titles)) if i != first]
        output = []
        for i in remaining:
            alias = self.aliases[i]
            linked = exact(alias, body_phrase)
            has_anchor = exact(self.aliases[first], self.window_phrases[i])
            new_words = self.title_sets[i] & uncovered
            output.append(self.base[i] + [
                float(linked), float(exact(self.titles[i], body_phrase)), float(exact(alias, leading)),
                float(has_anchor), len(set(alias) & body_words) / max(1, len(set(alias))),
                body_phrase.count(phrase(alias)) if alias else 0,
                len(self.title_sets[i] & self.title_sets[first]), cosine(self.title_grams[i], self.title_grams[first]),
                len(new_words), sum(self.idf[word] for word in sorted(new_words)),
                len(self.snippet_sets[i] & uncovered), len(self.snippet_sets[i] & body_words),
                self.base[first][3], self.base[first][4], self.base[first][5],
            ])
        return remaining, output

    def legacy(self):
        terms = legacy_tokens(self.case.question)
        titles = [legacy_tokens(title) for title in self.case.titles]
        snippets = [legacy_tokens(text) for text in self.snippets]
        base = bm25([t * 2 + s for t, s in zip(titles, snippets)], terms)
        title_order = sorted(range(len(titles)), key=lambda i: -len(set(titles[i]) & set(terms)))
        bm25_order = sorted(range(len(titles)), key=lambda i: -base[i])

        def rerank(indices, first=None):
            words = set(terms)
            supports = [set(titles[i]) | set(snippets[i]) for i in indices]
            idf = {word: math.log1p(len(indices) / (1 + sum(word in support for support in supports))) for word in words}
            unresolved = words - set(titles[first]) if first is not None and (self.compare or self.boolean) else words
            linked = phrase(legacy_tokens(self.case.bodies[first][:3500])) if first is not None else ''
            lexical = bm25([titles[i] * 2 + snippets[i] for i in indices], [word for word in terms if word in unresolved])
            floor = min(lexical)
            span = max(max(lexical) - floor, 1e-9)
            normalizer = max(1.0, sum(idf.values()))
            qphrase = phrase(terms)
            ranks, mentions = {}, {}
            for i, raw in zip(indices, lexical):
                title = titles[i]
                title_set = set(title)
                overlap = sum(idf[word] for word in sorted(unresolved & title_set))
                context = sum(idf[word] for word in sorted(unresolved & set(snippets[i]))) / normalizer
                mentions[i] = bool(linked) and (len(title) > 1 or bool(title and len(title[0]) >= 5)) and exact(title, linked)
                ranks[i] = ((2.5 if first is None else 1.0) * (raw - floor) / span + 1.6 * exact(title, qphrase)
                            + 1.50 * overlap / normalizer + 0.85 * len(unresolved & title_set) / max(1, len(title_set))
                            + 0.70 * context + (0.4 if self.compare or self.boolean else 1.3) * mentions[i])
            return sorted(indices, key=lambda i: -ranks[i]), mentions

        static, _ = rerank(list(range(len(titles))))
        first = static[0]
        remaining = [i for i in range(len(titles)) if i != first]
        dynamic, linked = rerank(remaining, first)
        fallback, _ = rerank(remaining)
        capped = fallback if not linked[dynamic[0]] and dynamic[0] not in fallback[:2] else dynamic
        return {'title_overlap': title_order[:2], 'bm25': bm25_order[:2], 'lexical_static': static[:2],
                'lexical_dynamic': [first, dynamic[0]], 'lexical_guarded': [first, capped[0]]}


def fit(cases, threads):
    import lightgbm as lgb

    first_x, first_y, first_groups = [], [], []
    second_x, second_snippet_x, second_y, second_groups = [], [], [], []
    for case in cases:
        features = Features(case)
        labels = [int(title in case.gold) for title in case.titles]
        first_x.extend(features.base)
        first_y.extend(labels)
        first_groups.append(len(labels))
        for first, label in enumerate(labels):
            if label:
                remaining, values = features.second(first)
                second_x.extend(values)
                second_snippet_x.extend(features.second(first, full_text=False)[1])
                second_y.extend(labels[i] for i in remaining)
                second_groups.append(len(remaining))

    def train(values, labels, groups):
        data = lgb.Dataset(np.asarray(values, dtype=np.float32), label=labels, group=groups)
        params = {'objective': 'lambdarank', 'metric': 'ndcg', 'ndcg_eval_at': [2],
                  'learning_rate': 0.07, 'num_leaves': 31, 'min_data_in_leaf': 50,
                  'lambdarank_truncation_level': 3, 'verbosity': -1, 'num_threads': threads,
                  'deterministic': True, 'force_col_wise': True, 'seed': 2027}
        return lgb.train(params, data, num_boost_round=160)

    return (train(first_x, first_y, first_groups), train(second_x, second_y, second_groups),
            train(second_snippet_x, second_y, second_groups))


def first_ranking(features, model):
    scores = model.predict(np.asarray(features.base), num_threads=1)
    return sorted(range(len(scores)), key=lambda i: (-scores[i], features.case.titles[i]))


def second_choice(features, model, first, full_text=True):
    remaining, values = features.second(first, full_text)
    scores = model.predict(np.asarray(values), num_threads=1)
    best = min(range(len(scores)), key=lambda i: (-scores[i], features.case.titles[remaining[i]]))
    return [first, remaining[best]]


def predict(case, models):
    features = Features(case)
    static = first_ranking(features, models[0])
    result = features.legacy()
    result['learned_static'] = static[:2]
    result['learned_second_only'] = second_choice(features, models[1], result['lexical_static'][0])
    result['learned_dynamic'] = second_choice(features, models[1], static[0])
    result['learned_second_snippet'] = second_choice(features, models[2], static[0], full_text=False)
    return result
