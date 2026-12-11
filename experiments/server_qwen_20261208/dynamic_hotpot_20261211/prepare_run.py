"""Create an improved-method-only run without modifying the official evaluator."""
import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys

BASE = Path('/root/rivermind-data/agent-bench')
REV = Path(__file__).resolve().parent
RUN_NAME = 'dynamic_hotpot_10_20261211'
ROOT = BASE / 'runs' / RUN_NAME
sys.path.insert(0, str(BASE))
from server_runtime import ALGORITHM, command, environment


def main():
    if (ROOT / 'manifest.json').exists():
        raise RuntimeError('An evaluation already exists in this output directory')
    ROOT.mkdir(exist_ok=True)
    destination = ALGORITHM / 'app/algorithms/baselines/hotpot_v2'
    files = ['article_twohop.py', 'adaptive_trajectory.py', 'trajectory_domains.py',
             'hotpot_control.py', 'public_hotpot_reranker.py', 'bm25_shared_control.py', 'offline_check.py']
    for name in files:
        ast.parse((REV / name).read_text())
    for name in ['article_first.json', 'article_second.json']:
        model = json.loads((BASE / name).read_text())
        assert len(model['tree_info']) == 160
    for name in files:
        shutil.copyfile(REV / name, destination / name)
    for name in ['article_first.json', 'article_second.json']:
        shutil.copyfile(BASE / name, destination / name)
    # Preserve the known runner, changing deployment and output selection only.
    runner = (BASE / 'run_article_only_10.py').read_text()
    runner = runner.replace("ROOT = BASE / 'runs/article_only_10_20261211'", "ROOT = BASE / 'runs/" + RUN_NAME + "'")
    runner = runner.replace("BASE / 'article_twohop.py'", "REVISION / 'article_twohop.py'")
    runner = runner.replace("BASE / 'article_sources/public_hotpot_reranker.py'", "REVISION / 'public_hotpot_reranker.py'")
    runner = runner.replace("BASE / 'revisions/hotpot_v2_20261211/hotpot_control.py'", "REVISION / 'hotpot_control.py'")
    runner = runner.replace("BASE / 'article_sources' / name", "REVISION / name")
    runner = runner.replace('results/article_only_10_20261211/', 'results/' + RUN_NAME + '/')
    runner = runner.replace('Article two-hop method only; scores are official answer EM on the fixed ten tasks.',
        'Improved article-based method only: dynamic multi-round reading with existing rankers and advisory controls; official answer EM on ten fixed diagnostic tasks.')
    runner = runner.replace("emit('complete', results=20)", "emit('complete', results=10)")
    runner = runner.replace('Expected all twenty fresh results', 'Expected all ten fresh results')
    assert "BASE / 'article_twohop.py'" not in runner
    assert "METHODS = ('article_twohop',)" in runner
    ast.parse(runner)
    (REV / 'run_dynamic_10.py').write_text(runner)
    snapshots = ROOT / 'source_snapshots'
    snapshots.mkdir(exist_ok=True)
    for name in files + ['prepare_run.py', 'run_dynamic_10.py']:
        shutil.copyfile(REV / name, snapshots / name)
    for name in ['article_first.json', 'article_second.json']:
        shutil.copyfile(BASE / name, snapshots / name)
    result = subprocess.run(command('algorithm', ['-m', 'algorithms.baselines.hotpot_v2.offline_check']),
                            env=environment(), capture_output=True, text=True, timeout=120)
    (ROOT / 'offline-check.log').write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError('Offline checks failed: ' + result.stdout[-2000:] + result.stderr[-2000:])
    checks = json.loads(result.stdout.strip().splitlines()[-1])
    (ROOT / 'offline_checks.json').write_text(json.dumps(checks, indent=2))
    print(json.dumps({'state': 'prepared', 'checks': checks, 'runner': str(REV / 'run_dynamic_10.py')}), flush=True)


if __name__ == '__main__':
    main()
