"""Audit saved benchmark artifacts without making any external requests."""
from collections import Counter
import json
import math

from run import CONFIGS, DATA, METRICS, OUT, match_answer, required_docs, sha


def validate():
    sample = json.loads((OUT / 'sample.json').read_text())
    manifest = json.loads((OUT / 'pdf_manifest.json').read_text())
    ingestion = json.loads((OUT / 'ingestion.json').read_text())
    items = json.loads((OUT / 'items.json').read_text())
    metadata = json.loads((OUT / 'metadata.json').read_text())
    assert len(sample) == len({r['financebench_id'] for r in sample}) == 50
    documents = set().union(*(required_docs(r) for r in sample))
    assert documents == {m['document'] for m in manifest}
    for pdf in manifest:
        if pdf['status'] == 'downloaded':
            assert sha(DATA / 'pdfs' / (pdf['document'] + '.pdf')) == pdf['sha256']
    assert sha(DATA / 'financebench_merged.jsonl') == metadata['dataset']['dataset_sha256']
    expected = {f"{r['financebench_id']}/{config}" for r in sample for config in CONFIGS}
    assert set(items) == expected, 'Missing per-item records'
    references = {r['financebench_id']: r for r in sample}
    completed = Counter()
    metric_counts = Counter()
    for item in items.values():
        row = references[item['id']]
        assert item['question'] == row['question'] and item['reference'] == row['answer']
        if item['status'] != 'ok':
            assert item.get('error'), 'Unexplained skipped or failed item'
            continue
        assert all(ingestion[d]['status'] == 'ok' for d in required_docs(row))
        assert math.isfinite(item['latency_seconds']) and item['latency_seconds'] > 0
        assert item['output']['answer']
        assert 0 < len(item['output']['context']) <= 5
        assert all(c['source'] in {d + '.pdf' for d in documents} for c in item['output']['context'])
        match = match_answer(item['output']['answer'], row['answer'])
        assert all(item[k] == v for k, v in match.items())
        completed[item['config']] += 1
        for name in METRICS:
            assert (name in item['metrics']) != (name in item['metric_errors']), f'Unaccounted metric: {item["id"]}/{name}'
            if name in item['metrics']:
                assert math.isfinite(item['metrics'][name])
                metric_counts[item['config'], name] += 1
    generation_calls = Counter()
    for line in (OUT / 'api_calls.jsonl').read_text().splitlines():
        call = json.loads(line)
        if call.get('phase') not in {'generation', 'judge'} or 'response' not in call:
            continue
        assert call['request']['model'] == metadata['model']
        assert call['request']['seed'] == metadata['seed']
        assert call['request']['temperature'] == (0.2 if call['phase'] == 'generation' else 0)
        if call['phase'] == 'generation':
            if call['response']['choices'][0]['finish_reason'] != 'stop':
                continue
            generation_calls[call['config']] += 1
            item = items[f"{call['id']}/{call['config']}"]
            if item['status'] == 'ok':
                assert item['output']['answer'] == call['response']['choices'][0]['message']['content']
    print(json.dumps({'sample_size': len(sample), 'pdfs': len(documents),
        'answered': dict(completed), 'successful_generation_calls': dict(generation_calls),
        'metrics': {f'{c}/{m}': n for (c, m), n in metric_counts.items()}}, indent=2))


if __name__ == '__main__':
    validate()
