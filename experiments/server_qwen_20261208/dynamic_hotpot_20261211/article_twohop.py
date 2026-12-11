"""Dynamic multi-round HotpotQA adaptation using the article's existing rankers."""
import json
from pathlib import Path

from algorithms.base import Guidance, PlanningAlgorithm
from algorithms.baselines.hotpot_v2.adaptive_trajectory import AdaptiveTrajectory
from algorithms.baselines.hotpot_v2.public_hotpot_reranker import Case, Features, tokens, phrase, exact
from algorithms.baselines.hotpot_v2.hotpot_control import control_guidance

class JsonTreeModel:
    """Evaluate exported LightGBM trees without a LightGBM runtime dependency."""
    def __init__(self, path):
        model = json.loads(Path(path).read_text(encoding="utf-8"))
        self.trees = model["tree_info"]

    def predict(self, rows):
        def walk(node, row):
            if "leaf_value" in node:
                return float(node["leaf_value"])
            value = float(row[node["split_feature"]])
            threshold = float(node["threshold"])
            if node["decision_type"] == "<=":
                left = value <= threshold
            else:
                left = value == threshold
            child = node["left_child"] if left else node["right_child"]
            return walk(child, row)
        return [sum(walk(tree["tree_structure"], row) for tree in self.trees) for row in rows]


def parse_json(text):
    try:
        return json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return None


class ArticleTwoHop(PlanningAlgorithm):
    """Combine article trajectory retrieval, state hints, and learned evidence ranking."""

    def __init__(self, domain, options):
        folder = Path(__file__).resolve().parent
        self.first_model = JsonTreeModel(folder / "article_first.json")
        self.second_model = JsonTreeModel(folder / "article_second.json")
        if domain != "hotpotqa":
            raise ValueError("ArticleTwoHop supports HotpotQA only")
        # Keep trajectory recall and stage-aware workflows; the learned selector
        # is the sole source of candidate-read recommendations.
        self.trajectory = AdaptiveTrajectory(domain, {**options, "evidence_hints": False})
        self.corpus = None
        self.task_id = None

    def prepare(self, corpus):
        self.trajectory.prepare(corpus)
        self.corpus = corpus

    def reset(self, initial, corpus):
        self.trajectory.reset(initial, corpus)
        self.corpus = corpus
        self.task_id = initial.task_id

    @staticmethod
    def candidates(state):
        docs, read_ids = {}, []
        for row in state.history:
            if row.get("valid") is not True:
                continue
            action = row.get("action", "")
            value = parse_json(row.get("observation", ""))
            if action.startswith("search[") and isinstance(value, list):
                for doc in value:
                    if isinstance(doc, dict) and doc.get("id") and doc.get("title"):
                        doc_id = str(doc["id"])
                        candidate = docs.setdefault(doc_id, {"id": doc_id})
                        candidate["title"] = str(doc["title"])
                        candidate["snippet"] = str(doc.get("snippet", candidate.get("snippet", "")))
            elif action.startswith("read[") and isinstance(value, dict) and value.get("id"):
                doc_id = str(value["id"])
                doc = docs.setdefault(doc_id, {"id": doc_id, "title": str(value.get("title", "")), "snippet": ""})
                doc["body"] = str(value.get("text", ""))
                if doc_id not in read_ids:
                    read_ids.append(doc_id)
        available = set(state.available_actions)
        current = parse_json(state.observation)
        if isinstance(current, list):
            for doc in current:
                if isinstance(doc, dict) and doc.get("id") and doc.get("title"):
                    doc_id = str(doc["id"])
                    candidate = docs.setdefault(doc_id, {"id": doc_id})
                    candidate["title"] = str(doc["title"])
                    candidate["snippet"] = str(doc.get("snippet", candidate.get("snippet", "")))
        return [doc for doc in docs.values()
                if doc["id"] in read_ids or f"read[{doc['id']}]" in available], read_ids

    @staticmethod
    def make_features(question, docs):
        case = Case(question, [d["title"] for d in docs],
                    [d.get("snippet", "") for d in docs],
                    set(), "contest-task", "", "")
        features = Features(case)
        # First-hop features use search snippets. Second-hop features can access
        # only bodies actually returned by read actions in this task.
        case.bodies = [d.get("body", d.get("snippet", "")) for d in docs]
        return features

    def first_choice(self, question, docs):
        features = self.make_features(question, docs)
        scores = self.first_model.predict(features.base)
        index = min(range(len(scores)), key=lambda i: (-scores[i], features.case.titles[i]))
        return index

    def second_choice(self, features, first, eligible=None):
        remaining, rows = features.second(first, full_text=True)
        selected = [i for i, doc_index in enumerate(remaining)
                    if eligible is None or doc_index in eligible]
        remaining = [remaining[i] for i in selected]
        rows = [rows[i] for i in selected]
        if not remaining:
            raise ValueError("Second-hop ranking requires an unread candidate")
        scores = self.second_model.predict(rows)
        best = min(range(len(scores)), key=lambda i: (-scores[i], features.case.titles[remaining[i]]))
        return remaining[best]

    def evidence_ranking(self, question, docs, read_ids):
        """Fuse learned ranks over observed anchors; reject ungrounded jumps.

        Tree scores from different anchors are not calibrated probabilities.
        Reciprocal ranks combine them without comparing raw scores across
        anchors. Only read bodies and search snippets enter these features.
        """
        features = self.make_features(question, docs)
        read_set = set(read_ids)
        eligible = [i for i, doc in enumerate(docs) if doc["id"] not in read_set]
        static_scores = self.first_model.predict(features.base)
        static_order = sorted(eligible, key=lambda i: (-static_scores[i], docs[i]["title"], docs[i]["id"]))
        fused = {i: 1.0 / (20 + rank) for rank, i in enumerate(static_order, 1)}
        by_id = {doc["id"]: i for i, doc in enumerate(docs)}
        # Keep the initial anchor and recent reads so an irrelevant first read
        # does not permanently determine every subsequent evidence selection.
        anchors = list(dict.fromkeys(read_ids[:1] + read_ids[-3:]))
        anchors = [by_id[doc_id] for doc_id in anchors if doc_id in by_id]
        for anchor in anchors:
            remaining, rows = features.second(anchor, full_text=True)
            pairs = [(i, row) for i, row in zip(remaining, rows) if i in fused]
            if not pairs:
                continue
            scores = self.second_model.predict([row for _, row in pairs])
            order = sorted(zip(pairs, scores), key=lambda item: (-item[1], docs[item[0][0]]["title"], docs[item[0][0]]["id"]))
            for rank, ((i, _), _) in enumerate(order, 1):
                fused[i] += 1.0 / max(1, len(anchors)) / (20 + rank)

        qwords = set(features.query)
        grounded = {}
        for i in eligible:
            alias = features.aliases[i]
            # Empty aliases cannot provide a structural connection. A one-word
            # name is accepted only with a substantial spelling, not initials.
            distinctive = len(alias) >= 2 or bool(alias and len(alias[0]) >= 5)
            links = []
            for anchor in anchors:
                body = phrase(tokens(docs[anchor].get("body", ""))[:1500])
                forward = distinctive and exact(alias, body)
                anchor_alias = features.aliases[anchor]
                backward = (len(anchor_alias) >= 2 or bool(anchor_alias and len(anchor_alias[0]) >= 5)) and exact(anchor_alias, features.window_phrases[i])
                if forward or backward:
                    links.append(docs[anchor]["title"])
            title_match = exact(alias, features.question_phrase)
            shared = qwords & (features.title_sets[i] | features.snippet_sets[i])
            relevant = bool(links) or title_match or len(shared) >= 2
            if relevant:
                grounded[i] = (bool(links), fused[i], tuple(links))
        ranked = sorted(grounded, key=lambda i: (-int(grounded[i][0]), -grounded[i][1], docs[i]["title"], docs[i]["id"]))
        return [(docs[i], grounded[i][2]) for i in ranked]

    def get_guidance(self, state):
        if self.task_id != state.task_id:
            raise ValueError("Call reset before requesting guidance")
        docs, read_ids = self.candidates(state)
        read_set = set(read_ids)
        remaining = [doc for doc in docs if doc["id"] not in read_set]
        hints = [control_guidance(state)]
        trajectory = self.trajectory.get_guidance(state)
        if trajectory.text:
            hints.append(trajectory.text)
        if not docs:
            hints.append("HotpotQA 多轮证据检索：先用问题中的关键实体搜索。"
                         "从题目提取最具体的实体名，不要截取开头的疑问词作为查询；"
                         "再根据真实搜索结果选择文章，不要猜测 ID。")
        elif not read_ids:
            first = self.first_choice(state.goal, docs)
            best = docs[first]
            hints.append("HotpotQA 首轮证据检索：使用训练好的首篇 LambdaRank 排序器，"
                         "根据问题、标题和搜索摘要选择第一篇。优先阅读："
                         f"read[{best['id']}]（{best['title']}）。ID 必须来自本题实际搜索结果。")
        elif remaining:
            ranked = self.evidence_ranking(state.goal, docs, read_ids)
            if ranked:
                candidates = []
                for best, anchors in ranked[:3]:
                    connection = f"；与已读 {', '.join(anchors)} 有标题提及联系" if anchors else "；与题面有词法联系"
                    candidates.append(f"read[{best['id']}]（{best['title']}{connection}）")
                hints.append("HotpotQA 后续证据：以已读正文为条件使用第二跳 LambdaRank，"
                             "融合首跳排序和多个已读锚点，优先考虑存在标题联系的候选。"
                             "若答案关系仍缺证据，从以下候选核对缺失关系：" + "；".join(candidates) +
                             "。排名和标题联系不是事实证明；若候选无关，沿实际证据中的实体换方向搜索。")
            else:
                hints.append("当前未读候选缺少可靠的题面或已读正文联系，不强行推荐无关文章。"
                             "先明确缺少哪条关系，再用已读证据中的具体实体和关系搜索；"
                             "若首个实体不符合题目条件，回退并更换实体。")
        else:
            hints.append(f"当前已阅读 {len(read_ids)} 篇不同文档。依据实际阅读内容回答；若证据不足，"
                          "围绕相关已读证据中的中间实体再搜索并读取，不要臆造事实。")
        return Guidance("\n".join(hints), trajectory.retrieved_ids)


def create_algorithm(config):
    return ArticleTwoHop(config['domain'], config.get('options', {}))
