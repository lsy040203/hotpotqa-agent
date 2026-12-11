"""Post-run audit; preserve official scores and inspect actual trace behavior."""
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path

BASE = Path('/root/rivermind-data/agent-bench')
ROOT = BASE / 'runs/dynamic_hotpot_10_20261211'


def main():
    state = json.loads((ROOT / 'status.json').read_text())
    if state['state'] != 'complete':
        raise RuntimeError('Evaluation has not completed')
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    tasks = manifest['tasks']
    episodes, stats = {}, defaultdict(lambda: {'events': Counter(), 'searches': Counter(),
                    'read_ids': set(), 'read_titles': [], 'post_two_read_ranking': 0,
                    'loop_warnings': 0, 'control_guidance': 0})
    for folder in (ROOT / 'article_twohop').iterdir():
        if not folder.is_dir():
            continue
        for line in (folder / 'episodes.jsonl').read_text().splitlines():
            row = json.loads(line)
            if row['task_id'] in episodes:
                raise ValueError('Duplicate evaluation result')
            episodes[row['task_id']] = row
        for line in (folder / 'traces.jsonl').read_text().splitlines():
            row = json.loads(line)
            stat = stats[row['task_id']]
            event = row['event']
            stat['events'][event] += 1
            if event == 'action':
                action = row.get('action', '')
                if action.startswith('search['):
                    stat['searches'][action] += 1
                elif action.startswith('read['):
                    try:
                        doc = json.loads(row['observation'])
                    except (ValueError, TypeError):
                        doc = None
                    if isinstance(doc, dict) and doc.get('id') and 'text' in doc:
                        if doc['id'] not in stat['read_ids']:
                            stat['read_ids'].add(doc['id'])
                            stat['read_titles'].append(doc.get('title', ''))
            elif event == 'planning':
                text = row.get('guidance', '')
                stat['loop_warnings'] += int('LOOP RECOVERY' in text)
                stat['control_guidance'] += int('ACTION CONTRACT' in text)
                stat['post_two_read_ranking'] += int(len(stat['read_ids']) >= 2 and 'HotpotQA 后续证据' in text)
    assert set(episodes) == {t['task_id'] for t in tasks}
    deployed = Path('/root/algorithm-runtime/app/algorithms/baselines/hotpot_v2')
    snapshots = ROOT / 'source_snapshots'
    source_match = {name: (deployed / name).read_bytes() == (snapshots / name).read_bytes()
                    for name in ['article_twohop.py', 'adaptive_trajectory.py',
                                 'trajectory_domains.py', 'hotpot_control.py', 'public_hotpot_reranker.py']}
    official_match = {}
    old_snapshots = BASE / 'runs/article_only_10_20261211/source_snapshots'
    for name, live in [('official_run.py', '/root/agent-runtime/app/run.py'),
                       ('official_agent.py', '/root/agent-runtime/app/environments/agent.py'),
                       ('official_hotpotqa.py', '/root/agent-runtime/app/environments/hotpotqa.py')]:
        official_match[name] = Path(live).read_bytes() == (old_snapshots / name).read_bytes()
    records = []
    for number, task in enumerate(tasks, 1):
        row = episodes[task['task_id']]
        stat = stats[task['task_id']]
        records.append({'number': number, 'task_id': task['task_id'], 'goal': task['goal'],
            **{k: row.get(k) for k in ['status', 'score', 'termination_reason', 'elapsed_seconds',
                                      'action_attempts', 'llm_requests', 'error', 'algorithm_error', 'model_failures']},
            'finish_actions': [a for a in row.get('actions', []) if a.startswith('finish[')],
            'trace_model_requests': stat['events']['api_request'],
            'trace_model_responses': stat['events']['api_response'],
            'unique_read_documents': len(stat['read_ids']), 'read_titles': stat['read_titles'],
            'most_repeated_searches': stat['searches'].most_common(2),
            'loop_warnings': stat['loop_warnings'], 'control_guidance': stat['control_guidance'],
            'post_two_read_ranking': stat['post_two_read_ranking']})
    total = sum(row['score'] for row in records)
    summary = {'state': 'complete', 'created': datetime.now(timezone(timedelta(hours=8))).isoformat(),
        'methods_evaluated': ['article_twohop'], 'tasks': len(records), 'total_score': total,
        'mean_em': total / len(records), 'maximum_total_score': len(records),
        'termination_reasons': dict(Counter(r['termination_reason'] for r in records)),
        'episode_seconds': sum(r['elapsed_seconds'] for r in records),
        'model_requests_from_trace': sum(r['trace_model_requests'] for r in records),
        'model': 'Qwen/Qwen3.5-9B', 'mode': 'local BF16', 'temperature': 0,
        'max_tokens': 2048, 'thinking': False, 'reused_weights': True, 'trained_new_model': False,
        'limits': {'max_actions': 50, 'max_model_calls': 50, 'episode_timeout_seconds': 300},
        'deployed_sources_match_frozen_snapshots': source_match,
        'official_sources_match_previous_snapshots': official_match,
        'cleanup': state, 'records': records,
        'limitations': ['Ten repeatedly used diagnostic tasks, not an independent held-out estimate.',
            'Existing two-document rankers reused for multi-anchor inference; no multi-round training.',
            'Trajectory recall pool fixed at reset; current-state step reranking remains dynamic.',
            'Controls are advisory; official agent tool_choice and scoring were not changed.',
            'Official exported runtime under proot, not a competition submission isolation run.']}
    (ROOT / 'audited_results.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    reasons = {'environment_finished': '已提交', 'model_stopped': '未提交便停止',
               'time_limit': '时间上限', 'action_limit': '动作上限', 'model_call_limit': '模型调用上限'}
    lines = ['# HotpotQA 改进算法：动态多轮检索复测', '',
        f'固定 10 道诊断题，官方最终答案 EM：{total:g}/10（{summary["mean_em"]:.0%}）。本轮只评测改进算法。', '',
        '| # | 任务 ID | EM | 结束原因 | 秒 | 实际读到的文档数 | 提交动作 |',
        '| --- | --- | ---: | --- | ---: | ---: | --- |']
    for row in records:
        finish = '; '.join(row['finish_actions']).replace('|', '\\|') or '—'
        lines.append(f'| {row["number"]} | {row["task_id"]} | {row["score"]:g} | '
                     f'{reasons.get(row["termination_reason"], row["termination_reason"])} | '
                     f'{row["elapsed_seconds"]:.1f} | {row["unique_read_documents"]} | {finish} |')
    lines += ['', f'任务执行耗时合计 {summary["episode_seconds"]:.1f} 秒；轨迹记录模型请求 '
              f'{summary["model_requests_from_trace"]} 次。任务耗时不包含模型启动和任务间准备。', '',
        '本地 Qwen3.5-9B BF16，temperature=0，max_tokens=2048，关闭 thinking。'
        '复用原有两个 160 棵树的 LightGBM 排序器，没有重新训练，没有使用外部付费 API。', '',
        '官方上限为每题 300 秒、50 次动作、50 次模型调用。所有分数沿用官方最终答案精确匹配，'
        '不把文本答案补交后重新计分。', '',
        '本次部署包含一致的入口、轨迹模块、阶段指导和控制模块；'
        '离线验证读过三篇后仍可重排，实际多轮行为详见 audited_results.json。'
        '控制是提示，不是硬性阻断或强制工具调用。', '',
        '这是基于文章的比赛适配扩展。轨迹候选池仍在开局召回，之后动态重排；'
        '没有训练多证据状态模型，也没有实现全经验库的逐轮重新召回。'
        '不能将文章十候选文档双证据命中率与本轮最终答案 EM 直接比较。', '',
        '同一批题已反复用于开发诊断，不能据此估计独立测试集性能。'
        '官方导出环境通过 proot 运行，非正式提交隔离环境。', '',
        '输出：comparison.json、audited_results.json、offline_checks.json、source_snapshots、'
        'article_twohop 下的官方 episodes.jsonl 和 traces.jsonl。']
    (ROOT / 'report.md').write_text('\n'.join(lines) + '\n')
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
