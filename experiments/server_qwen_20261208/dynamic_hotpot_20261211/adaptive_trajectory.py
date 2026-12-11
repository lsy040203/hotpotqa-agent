"""Offline trajectory retrieval and state-aware guidance for WSDM Cup 2027."""

from dataclasses import dataclass
from pathlib import Path

from algorithms.base import Guidance, PlanningAlgorithm
from algorithms.baselines.dense_static import BGEEncoder, MODEL_NAME, MODEL_REVISION, validate_corpus
from algorithms.baselines.hotpot_v2.trajectory_domains import action_kind, goal_profile, keywords, plan_stage


ROUTE_LABELS = {
    'acquire': 'pick up the target', 'place': 'place it in the destination',
    'open': 'open a relevant receptacle', 'navigate': 'navigate to the next relevant location or page',
    'inspect': 'inspect the current object or page', 'light': 'use the relevant light',
    'heat': 'heat the held target', 'cool': 'cool the held target', 'clean': 'clean the held target',
    'search': 'search using task-specific terms', 'product': 'open a plausible product',
    'option': 'select a required option', 'buy': 'buy after verifying the requirements',
    'read': 'read the relevant result', 'finish': 'submit the shortest answer supported by evidence',
}


@dataclass(frozen=True)
class Reference:
    task_id: str
    kind: str
    steps: tuple[str, ...]
    before: tuple[frozenset[str], ...]


def shortened(text, limit):
    if len(text) <= limit:
        return text
    return text[:limit * 3 // 4] + ' … ' + text[-limit // 4 + 3:]


def positive_option(options, name, default, minimum, maximum):
    value = options.get(name, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be an integer from {minimum} to {maximum}')
    return value


def switch(options, name, default):
    value = options.get(name, default)
    if type(value) is not bool:
        raise ValueError(f'{name} must be a boolean')
    return value


def consecutive_unique(values):
    result = []
    for value in values:
        if value and (not result or result[-1] != value):
            result.append(value)
    return result


class AdaptiveTrajectory(PlanningAlgorithm):
    def __init__(self, domain, options):
        if domain not in ('alfworld', 'webshop', 'hotpotqa'):
            raise ValueError(f'Unsupported domain: {domain}')
        self.domain = domain
        self.recall = positive_option(options, 'recall', 20, 1, 100)
        self.max_examples = positive_option(options, 'examples', 1, 0, 3)
        self.max_chars = positive_option(options, 'max_guidance_chars', 1100, 400, 8000)
        self.use_dense = switch(options, 'dense', True)
        self.use_state = switch(options, 'state_hints', True)
        self.evidence_hints = switch(options, 'evidence_hints', True)
        self.adaptive = switch(options, 'adaptive', True)
        self.embedding_path = options.get('model_path')
        self.threads = positive_option(options, 'threads', 2, 1, 4)
        self.encoder = None
        self.corpus = None
        self.task_id = None

    def prepare(self, corpus):
        from rank_bm25 import BM25Okapi

        validate_corpus(corpus)
        self.task_id = None
        self.corpus = None
        # Sort by ID for stable tie breaks. No feature uses the ID.
        ordered = sorted(corpus, key=lambda row: row['task_id'])
        self.rows = [Reference(
            row['task_id'], goal_profile(self.domain, row['goal']),
            tuple(action_kind(self.domain, action) for action in row['actions']),
            tuple(frozenset(keywords(shortened(obs, 1000))) for obs in row['observations'][:-1]),
        ) for row in ordered]
        texts = [keywords(row['goal']) * 2 + keywords(shortened(row['observations'][0], 900)) or ['empty']
                 for row in ordered]
        self.index = BM25Okapi(texts)
        if self.use_dense:
            if self.encoder is None:
                if self.embedding_path:
                    root = Path(self.embedding_path)
                else:
                    from huggingface_hub import snapshot_download

                    root = Path(snapshot_download(
                        MODEL_NAME, revision=MODEL_REVISION, local_files_only=True,
                        allow_patterns=['onnx/model.onnx', 'tokenizer.json'],
                    ))
                self.encoder = BGEEncoder(model_path=root, threads=self.threads, batch_size=24)
            self.vectors = self.encoder.encode([
                self.encoder.state_text(row['goal'], shortened(row['observations'][0], 1500))
                for row in ordered
            ])
        self.corpus = corpus

    def reset(self, initial, corpus):
        if initial.domain != self.domain:
            raise ValueError('Planning input does not match the algorithm domain')
        if self.corpus is not corpus:
            self.prepare(corpus)
        self.task_id = initial.task_id
        self.profile = goal_profile(self.domain, initial.goal)
        self.previous = None
        self.cached = Guidance()
        eligible = [i for i, ref in enumerate(self.rows) if ref.task_id != initial.task_id]
        terms = keywords(initial.goal) * 2 + keywords(shortened(initial.observation, 900))
        channels = [(self.index.get_scores(terms), 1.0)]
        if self.use_dense:
            query = self.encoder.state_text(initial.goal, shortened(initial.observation, 1500), query=True)
            channels.append((self.vectors @ self.encoder.encode([query])[0], 1.15))
        fused = {}
        for scores, weight in channels:
            for rank, idx in enumerate(sorted(eligible, key=lambda i: -float(scores[i]))[:self.recall], 1):
                fused[idx] = fused.get(idx, 0.0) + weight / (18 + rank)
        normalizer = sum(weight for _, weight in channels) / 19
        self.pool = [(idx, score / normalizer) for idx, score in fused.items()]
        self.pool.sort(key=lambda item: (-item[1], self.rows[item[0]].task_id))

    def rank_routes(self, state, stages):
        observed = set(keywords(shortened(state.observation, 1000)))
        priorities = {kind: 1.0 - position * 0.27 for position, kind in enumerate(stages)}
        ranked = []
        for idx, retrieval in self.pool:
            ref = self.rows[idx]
            matched = None
            for pos, (kind, before) in enumerate(zip(ref.steps, ref.before)):
                if kind not in ROUTE_LABELS:
                    continue
                if not self.adaptive:
                    matched = (0.0, pos)
                    break
                overlap = sum(max(0.0, self.index.idf.get(word, 0.0)) for word in sorted(observed & before))
                overlap = min(1.0, overlap / 12.0)
                stage_fit = priorities.get(kind, 0.0)
                candidate = (0.19 * stage_fit + 0.09 * overlap, pos)
                if matched is None or candidate[0] > matched[0]:
                    matched = candidate
            if matched is not None:
                bonus, pos = matched
                fit = 0.12 if ref.kind == self.profile else 0.0
                ranked.append((0.70 * retrieval + fit + bonus, ref, pos))
        ranked.sort(key=lambda item: (-item[0], item[1].task_id))
        return ranked

    def get_guidance(self, state):
        if self.task_id != state.task_id or self.domain != state.domain:
            raise ValueError('Call reset with the current task first')
        # The official service can ask twice without changing the environment.
        key = (len(state.history), state.observation, state.available_actions)
        if key == self.previous:
            return self.cached
        stage = plan_stage(state, self.profile)
        lines = list(stage.hints) if self.use_state else []
        if self.domain == 'hotpotqa' and not self.evidence_hints:
            # A learned evidence selector owns document recommendations. Keep
            # stage/workflow advice without issuing a second, conflicting read.
            lines = [line for line in lines if not line.startswith('An unread candidate is read[')]
        ids, seen_routes = [], set()
        if self.max_examples:
            for _, ref, start in self.rank_routes(state, stage.steps):
                route = tuple(consecutive_unique(ref.steps[start:])[:4])
                if route in seen_routes or len(route) < 2:
                    continue
                seen_routes.add(route)
                lines.append('Reference workflow from a different task: ' +
                             ' → '.join(ROUTE_LABELS[kind] for kind in route) + '.')
                ids.append(ref.task_id)
                if len(ids) == self.max_examples:
                    break
        if ids:
            lines.append('Adapt this workflow to the current observations. Only current-task tools provide evidence and valid IDs.')
        guidance = '\n'.join(lines)
        # Drop whole example lines first so IDs always describe visible references.
        while len(guidance) > self.max_chars and ids:
            lines.pop(-2)
            ids.pop()
            if not ids:
                lines.pop()
            guidance = '\n'.join(lines)
        self.cached = Guidance(shortened(guidance, self.max_chars), tuple(ids))
        self.previous = key
        return self.cached


def create_algorithm(config):
    return AdaptiveTrajectory(config['domain'], config.get('options', {}))
