import argparse
import csv
import fcntl
import json
import re
import subprocess
from pathlib import Path

ROOT = Path.home() / 'V3'
BASE = ROOT / 'training'
COMPLETIONS = BASE / 'training_completions'
EXECUTIONS = BASE / 'training_executions'
RESULTS = BASE / 'training_results'
WRAPPER = ROOT / 'scripts/V3_local_benchmark_wrapper.py'
LANGS = {'c': ('C', 'localhost/agnostics-c:local'), 'cpp': ('C++', 'ghcr.io/nuprl/agnostics:cpp'), 'java': ('Java', 'ghcr.io/nuprl/agnostics:java'), 'python': ('Python', 'ghcr.io/nuprl/agnostics:python')}
PATTERN = re.compile(r'(C[1-6])_checkpoint([1-4])_(c|cpp|java|python)_completions\.jsonl')
N = 300

def read_rows(path, field):
    rows = {}
    with path.open(encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            qid = row['question_id']
            if qid in rows or field not in row:
                raise ValueError(f'Duplicate ID or missing {field}: {path}: {qid}')
            rows[qid] = row
    return rows

def check(path, ids, field, partial=False):
    rows = read_rows(path, field)
    if not set(rows) <= ids or (not partial and set(rows) != ids):
        raise ValueError(f'Unexpected or missing IDs: {path} ({len(rows)} records)')
    if field == 'result':
        for qid, row in rows.items():
            if any(str(row.get(k) or '').rstrip().endswith('failed to write to stdin') for k in ('stderr', 'raw_stderr')):
                raise RuntimeError(f'Execution infrastructure error: {path}: {qid}')
    return rows

def main(check_only):
    ids = set(read_rows(COMPLETIONS / 'training_baseline_python_completions.jsonl', 'solution'))
    if len(ids) != N:
        raise ValueError('Baseline must contain 300 unique IDs')
    jobs = []
    for path in COMPLETIONS.glob('*.jsonl'):
        match = PATTERN.fullmatch(path.name)
        if match:
            c, cp, lang = match.groups()
            jobs.append((c, int(cp), lang, path))
    jobs.sort(key=lambda j: (j[0], j[1], list(LANGS).index(j[2])))
    if not jobs:
        raise RuntimeError('No checkpoint completions found')
    if not WRAPPER.is_file():
        raise FileNotFoundError(WRAPPER)
    for c, cp, lang, path in jobs:
        rows = check(path, ids, 'solution')
        for qid, row in rows.items():
            reason = str(row.get('reasoning') or '').lower()
            if row['solution'] is None and reason.startswith('dspy error') and 'failed to parse the lm response' not in reason:
                raise RuntimeError(f'Unexpected DSPy error: {path}: {qid}: {reason}')
        dest = EXECUTIONS / path.name.replace('_completions.jsonl', '_executions.jsonl')
        if dest.exists():
            check(dest, ids, 'result', partial=True)
    print(f'CHECKS PASSED: {len(jobs)} completion files, {len(jobs)*N} programs', flush=True)
    if check_only:
        return
    EXECUTIONS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    def write_results():
        scores = {}
        for c, cp, lang, path in jobs:
            dest = EXECUTIONS / path.name.replace('_completions.jsonl', '_executions.jsonl')
            if dest.exists():
                rows = check(dest, ids, 'result', partial=True)
                if len(rows) == N:
                    scores[c, cp, lang] = sum(r['result'] == 'success' for r in rows.values())
        out = RESULTS / 'training_results.csv'
        tmp = out.with_suffix('.csv.tmp')
        with tmp.open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(['Curriculum','Checkpoint','Language','Total','Correct','Incorrect','Pass@1 (%)'])
            for c, cp in sorted({(j[0],j[1]) for j in jobs}):
                for lang, (label, _) in LANGS.items():
                    if (c,cp,lang) in scores:
                        n = scores[c,cp,lang]
                        w.writerow([c,cp,label,N,n,N-n,f'{100*n/N:.4f}'])
                if all((c,cp,l) in scores for l in LANGS):
                    n = sum(scores[c,cp,l] for l in LANGS)
                    w.writerow([c,cp,'Overall',4*N,n,4*N-n,f'{100*n/(4*N):.4f}'])
        tmp.replace(out)
    write_results()
    for i,(c,cp,lang,path) in enumerate(jobs,1):
        dest = EXECUTIONS / path.name.replace('_completions.jsonl', '_executions.jsonl')
        print(f'[{i}/{len(jobs)}] {c} checkpoint {cp} {LANGS[lang][0]}', flush=True)
        if not dest.exists() or len(check(dest,ids,'result',partial=True)) != N:
            subprocess.run(['uv','run',str(WRAPPER),'--subset','final','executions','--container-name',LANGS[lang][1],'--timeout-seconds','15','--generations-path',str(path),'--executions-path',str(dest),'--num-concurrent','1'], check=True)
        rows = check(dest,ids,'result')
        n = sum(r['result']=='success' for r in rows.values())
        print(f'Verified: {n}/{N} correct | Pass@1 = {100*n/N:.4f}%', flush=True)
        write_results()
    print('ALL AVAILABLE EXECUTIONS COMPLETE', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    with (BASE / '.execution.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main(args.check_only)
