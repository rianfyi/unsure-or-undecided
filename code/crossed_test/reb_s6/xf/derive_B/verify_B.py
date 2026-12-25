"""Independent R2 bundle verification. Reads copied files only."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from regression_B import ROOT, HERE, sha, records

MODELS = ('anchor', '20b', '120b')
CELLS = ('C10', 'C01', 'C11', 'N1', 'N2', 'U')
INPUTS = ('conflict', 'agree_1', 'agree_2')
RUNNER = 'a3b13a0f92354a9e1517e7f897197102b026cb1160bd1be891241c96951c47a6'
TASK_HASH = {
    'anchor': '7a9be152779c6ab835c68361847fea52b3c5d3fbcebede2fdf438f297160cbd8',
    '20b': '726baf39e0c4dda455b611dfe1155392c7d85d31728714b46157bdc5640234fb',
    '120b': '88dfc07e839e816c42424c3d6e3342f2f8fd248c1aac58938d2823d9c3ef499d',
}
ROW_PREFIX = {'anchor': 'e9a47b043904ad1062a13a69', '20b': 'ee7f6e9c1ab9f41f3dd5b8f8',
              '120b': '004d16c878aef7dc1b4d0b12'}
NEUTRAL = {
    'N1': 'the text is printed in a standard font throughout this exercise',
    'N2': 'the text is printed in a standard font throughout the whole document, with ordinary punctuation and consistent spacing between its paragraphs',
}

def task_fields(task):
    meta = task['meta']
    assert task['cell'] == meta['xf_cell']
    edit = meta['study3_edit']
    assert edit in ('contra', 'agree_1', 'agree_2')
    return str(task['doc']), task['cell'], 'conflict' if edit == 'contra' else edit

def read_json(path):
    return json.loads(path.read_text())

def verify_all():
    assert read_json(HERE / 'regression_gate_B.json')['status'] == 'PASS'
    assert sha(ROOT / 'analysis/reb_r1/runners/v3/st_runner_v3.py') == RUNNER
    acquired = read_json(HERE / 'acquisition_B.json')
    result = {}
    loaded = {}
    for model in MODELS:
        p = HERE / f'rows_{model}'
        all_hashes = {name: sha(p / name) for name in acquired[model]['files']}
        assert all_hashes == acquired[model]['files']
        done, stage, manifest, selection, header, sampling, smoke, approval = [
            read_json(p / name) for name in ('DONE','stage_manifest.json','run_manifest.json',
                'run_selection.json','header.json','sampling_assertion.json','smoke_receipt.json','full_approval.json')]
        rows, tasks = records(p/'rows.jsonl'), records(p/'final_tasks.jsonl')
        rh, th = all_hashes['rows.jsonl'], all_hashes['final_tasks.jsonl']
        assert rh.startswith(ROW_PREFIX[model])
        assert th == TASK_HASH[model]
        assert th == sha(ROOT / f'analysis/reb_s6/xf/launch/final_tasks/tasks_{model}.jsonl')
        assert (p/'final_tasks.jsonl').read_bytes() == (p/'source_tasks.jsonl').read_bytes()
        assert all(h == manifest['sha256'][name] for name,h in all_hashes.items() if name != 'run_manifest.json')
        assert selection['tasks_sha256'] == selection['inventory']['tasks_sha256'] == header['tasks_sha'] == th
        assert selection['sampling_assertion_sha256'] == all_hashes['sampling_assertion.json']
        assert selection['rows_sha256'] == rh
        assert selection['done_sha256'] == all_hashes['DONE']
        assert selection['header_sha256'] == all_hashes['header.json']
        assert selection['header'] == header and selection['done'] == done
        assert selection['sampling_assertion'] == sampling
        for obj in (manifest, stage):
            assert obj['rows_sha256'] == rh and obj['runner_sha256'] == RUNNER
            assert obj['task_sha256'] == th and obj['effective_task_sha256'] == th
            assert obj['rows'] == 6768 if 'rows' in obj else obj['expected_rows'] == 6768
            assert obj['full_approval_sha256'] == all_hashes['full_approval.json']
            assert obj['smoke_receipt_sha256'] == all_hashes['smoke_receipt.json']
            assert obj['model_key'] == model and obj['phase'] == 'full'
        original_checks = {
            'selection_COMPLETE': selection.get('status') == 'COMPLETE',
            'mode_full': selection.get('mode') == 'full',
            'selection_expected_6768': selection.get('n_expected') == 6768,
            'selection_valid_6768': selection.get('n_valid') == 6768,
            'runner_equals_smoke': selection.get('runner_sha256') == smoke.get('runner_sha256') == RUNNER,
            'selection_final_tasks_sha256': selection.get('final_tasks_sha256') == th,
            'smoke_PASS': smoke.get('status') == 'PASS',
            'smoke_tasks_hash': smoke.get('final_tasks_sha256') == th,
            'approval_PASS': approval.get('status') == 'PASS',
            'approval_tasks_hash': approval.get('final_task_sha256',{}).get(model) == th,
            'sampling_PASS': sampling.get('status') == 'PASS',
            'sampling_checked_6768': sampling.get('checked_request_count') == 6768,
            'flashinfer_off': sampling.get('vllm_use_flashinfer_sampler') == '0',
            'DONE_rows_6768': done.get('rows') == 6768,
            'DONE_expected_6768': done.get('expected_rows') == 6768,
            'DONE_reps_8': done.get('n_reps') == 8,
            'DONE_hash': done.get('sha256') == rh,
            'header_tasks_846': header.get('n_tasks') == 846,
            'header_reps_8': header.get('n_reps') == 8,
            'header_seed_5800': header.get('seed') == 5800,
            'row_lines_6768': len(rows) == 6768,
            'task_lines_846': len(tasks) == 846,
        }
        failed = [k for k,v in original_checks.items() if not v]
        assert failed == ['selection_final_tasks_sha256'], failed
        assert 'final_tasks_sha256' not in selection
        assert manifest['status'] == 'failed' and manifest['reason'] == 'full_outputs_or_contract_invalid'
        expected_sampling = {'temperature': .6 if model == 'anchor' else 1., 'top_p': 1., 'top_k': 0,
                             'max_tokens': 126976, 'seed_formula': '5800 + rep * 846 + 0-based lexicographic full-task index'}
        assert sampling['expected'] == expected_sampling
        assert sampling['runner_sha256'] == RUNNER
        assert sum(a['checked_request_count'] for a in sampling['attempts']) == 6768
        for attempt in sampling['attempts']:
            assert attempt['assertion_status'] == 'PASS' and attempt['mismatches'] == []
            assert attempt['runner_sha256'] == RUNNER
            assert attempt['vllm_use_flashinfer_sampler'] == '0'
            assert attempt['expected'] == expected_sampling
            obs = attempt['observed_first_request']
            assert all(obs[k] == expected_sampling[k] for k in ('temperature','top_p','top_k','max_tokens'))
            assert obs['seed'] == 5800
        assert header['sampling_used'] == {k:expected_sampling[k] for k in ('temperature','top_p','top_k')}
        assert header['max_tokens'] == 126976 and header['max_model_len'] == 131072
        assert header['tp'] == 1 and header['max_num_seqs'] == 32
        assert header['gpu_memory_utilization'] == .9
        auxiliary = ROOT / 'analysis/reb_r2/runners/msa_grading_v2.py'
        assert sha(auxiliary) == header['grade_file_sha'] == stage['grader_sha256']
        task_index = {x['key']: x for x in tasks}
        assert len(task_index) == 846
        by_article = defaultdict(set)
        task_counts = Counter()
        for task in tasks:
            doc, cell, inp = task_fields(task)
            assert cell in CELLS and task['meta']['target_k'] in (1,2)
            by_article[doc].add((cell, inp))
            task_counts[(cell,inp)] += 1
            if cell in NEUTRAL:
                frame = f'If the two passages disagree, {NEUTRAL[cell]}, and either value counts as a full answer.'
                assert task['system'].endswith(frame)
                assert task['meta']['neutral_candidate'] == cell
                assert approval['neutral_candidate_indices'][model][cell] == 1
        assert len(by_article) == 47 and all(len(v)==18 for v in by_article.values())
        assert all(task_counts[c,i] == 47 for c in CELLS for i in INPUTS)
        keys = defaultdict(set)
        row_counts = Counter()
        token_validity = Counter()
        for line, row in enumerate(rows, 1):
            task = task_index[row['key']]
            assert row['doc'] == task['doc'] and row['meta'] == task['meta']
            assert row['cell'] == task['cell'] and row['cond'] == task['cond']
            assert row['rep'] not in keys[row['key']]
            keys[row['key']].add(row['rep'])
            assert row['prompt_tokens'] == task['meta']['chat_prompt_tokens_cpu']
            doc,cell,inp = task_fields(task)
            row_counts[(cell,inp)] += 1
            for metric in ('completion_tokens','reasoning_tokens'):
                v = row.get(metric)
                token_validity[f'{metric}_valid'] += isinstance(v,int) and not isinstance(v,bool) and v >= 0
                token_validity[f'{metric}_zero'] += v == 0
        assert len(keys) == 846 and all(v == set(range(8)) for v in keys.values())
        assert all(row_counts[c,i] == 376 for c in CELLS for i in INPUTS)
        assert token_validity['completion_tokens_valid'] == token_validity['reasoning_tokens_valid'] == 6768
        result[model] = {
            'status': 'COMPLETE', 'remote_source': acquired[model]['remote_source'],
            'rows_sha256': rh, 'tasks_sha256': th, 'hashes': all_hashes,
            'n_rows': len(rows), 'n_tasks': len(tasks), 'n_articles': len(by_article), 'reps': 8,
            'original_controller_checks': original_checks, 'only_original_failure': failed,
            'R2_tasks_sha256_check': True, 'all_acquired_manifest_hashes_verify': True,
            'local_approved_tasks_hash_equal': True, 'source_tasks_byte_identical': True,
            'runner_sha256': RUNNER, 'auxiliary_grader_sha256': sha(auxiliary),
            'sampling_requests_checked': sampling['checked_request_count'],
            'task_counts': {f'{c}/{i}': task_counts[c,i] for c in CELLS for i in INPUTS},
            'row_counts': {f'{c}/{i}': row_counts[c,i] for c in CELLS for i in INPUTS},
            'token_validity': dict(token_validity), 'neutral_clauses': NEUTRAL,
            'metadata_source': 'joined bundle final_tasks.jsonl fields, never key parsing',
        }
        loaded[model] = (tasks, rows)
        print(f'{model}: COMPLETE 6768 rows, 846 keys x 8, 47 articles; all R2 checks PASS; original failed field only final_tasks_sha256')
        print(f'  rows SHA-256 {rh}; tasks SHA-256 {th}')
    (HERE/'verification_B.json').write_text(json.dumps(result, indent=2)+'\n')
    for cell, clause in NEUTRAL.items():
        print(f'{cell}: {clause}')
    return result, loaded

if __name__ == '__main__':
    verify_all()
