"""Audit the measured three-way run, without network calls or model loading."""
from collections import Counter
import json
import math
from pathlib import Path
import sys

from run import sha

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'eval/results/routing_cross_encoder'
sys.path.insert(0, str(ROOT / 'backend'))
from document_routing import route_documents


def validate():
    sample = json.loads((OUT / 'sample.json').read_text())
    items = json.loads((OUT / 'items.json').read_text())
    meta = json.loads((OUT / 'metadata.json').read_text())
    catalog = json.loads((OUT / 'document_catalog.json').read_text())
    configs = ('vector', 'legacy_hybrid', 'routed_hybrid')
    metric_names = ('faithfulness', 'answer_relevancy', 'context_precision')
    assert len(sample) == 50
    assert sha(OUT / 'sample.json') == meta['sample_sha256'] == '356c374d9e2d730cff840e91856e8b65a9463f23703233512bcd80e36f90ae05'
    assert sha(ROOT / 'eval/results/items.json') == 'fdb288a23df1e55f01b56b6ee7b3095124d04dfd1c09883dbdec250b67ad2503', 'Historical answers changed'
    assert meta['generator'] != meta['judge']
    assert set(items) == {r['financebench_id'] + '/' + c for r in sample for c in configs}
    lookup = {r['financebench_id']: r for r in sample}
    known_docs = {d['document_name'] for d in catalog}
    counters = {c: Counter() for c in configs}
    for key, item in items.items():
        c = counters[item['config']]
        row = lookup[item['id']]
        assert item['question'] == row['question'] and item['reference'] == row['answer']
        if item['status'] != 'ok':
            assert item['error']
            c['generation_failed'] += 1
            continue
        c['completed'] += 1
        output = item['output']
        assert math.isfinite(item['latency_seconds']) and item['latency_seconds'] > 0
        assert 0 < len(output['context']) <= 5
        assert all(ctx['document_name'] in known_docs for ctx in output['context'])
        assert output['generation_attempts'][-1]['finish_reason'] == 'stop'
        if item['config'] == 'routed_hybrid':
            # This recomputation intentionally takes no reference, target doc or evidence.
            expected_route = route_documents(item['question'], catalog)
            assert output['routing'] == expected_route
            if expected_route['routing_applied']:
                assert all(ctx['document_name'] in expected_route['documents'] for ctx in output['context'])
            scores = [ctx['cross_encoder_score'] for ctx in output['context']]
            assert all(math.isfinite(v) for v in scores)
            assert scores == sorted(scores, reverse=True)
        else:
            assert not output['routing']['routing_applied']
            assert all(ctx['cross_encoder_score'] is None for ctx in output['context'])
        if 'correctness' in item:
            assert item['correctness']['label'] in ('correct', 'partially_correct', 'abstained', 'wrong')
            c[item['correctness']['label']] += 1
        else:
            assert item['correctness_error']
            c['correctness_unmeasured'] += 1
        for metric in metric_names:
            assert (metric in item['metrics']) != (metric in item['metric_errors']), f'Unaccounted metric: {key}/{metric}'
            if metric in item['metrics']:
                assert math.isfinite(item['metrics'][metric])
                c[metric + '_measured'] += 1
            else:
                c[metric + '_unmeasured'] += 1
    api_counts = Counter()
    for line in (OUT / 'api_calls.jsonl').read_text().splitlines():
        call = json.loads(line)
        if 'response' not in call:
            continue
        api_counts[call['phase']] += 1
        expected_model = meta['generator'] if call['phase'] == 'generation' else meta['judge']
        assert call['request']['model'] == expected_model
        assert call['request']['seed'] == meta['seed']
        assert call['request']['temperature'] == (0.2 if call['phase'] == 'generation' else 0)
        item = items[call['id'] + '/' + call['config']]
        response = call['response']['choices'][0]
        if call['phase'] == 'generation' and response['finish_reason'] == 'stop' and item['status'] == 'ok':
            assert response['message']['content'] == item['output']['answer']
        if call['phase'] == 'correctness' and 'correctness' in item:
            assert json.loads(response['message']['content']) == item['correctness']
            judge_input = json.loads(call['request']['messages'][1]['content'])
            assert set(judge_input) == {'question', 'reference', 'answer'}
            assert judge_input['reference'] == row_reference(item, lookup)
    result = {'sample_size': len(sample), 'configurations': {k: dict(v) for k, v in counters.items()},
        'actual_api_response_counts': dict(api_counts), 'original_outputs_unchanged': True,
        'routing_recomputed_without_gold': True, 'generator_and_judge_distinct': True}
    (OUT / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


def row_reference(item, lookup):
    return lookup[item['id']]['answer']


if __name__ == '__main__':
    validate()
