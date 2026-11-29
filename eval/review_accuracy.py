"""Offline diagnosis of the frozen benchmark; does not change benchmark scores.

Semantic labels are saved assistant-review annotations, not a new automated judge.
"""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

from run import OUT, normalize, sha, write_json

REVIEWED_ITEMS_SHA256 = 'fdb288a23df1e55f01b56b6ee7b3095124d04dfd1c09883dbdec250b67ad2503'
REVIEWED_SAMPLE_SHA256 = '356c374d9e2d730cff840e91856e8b65a9463f23703233512bcd80e36f90ae05'

# Sample-order annotations made by reading every saved answer against its reference.
# C = core answer agrees (extra detail not exhaustively verified); P = partial;
# W = wrong; A = abstention/non-answer; F = generation failure.
REVIEWS = [
    ('W', 'W', 'Answers for Amcor instead of the reference company Ulta; Ulta fiscal-year convention is also missed.'),
    ('A', 'A', 'Does not provide AMD quick ratio 1.57 or the reference liquidity conclusion.'),
    ('W', 'A', 'Vector names operations but attributes J&J cash-flow figures to AMD; a coincidentally correct category is not a reliable correct answer. Hybrid abstains.'),
    ('A', 'P', 'Hybrid identifies opioid litigation but omits usual/customary pricing and PBM disputes and the reference settlement amounts; vector abstains.'),
    ('P', 'F', 'Vector provides broad operating regions via subsidiary locations but does not cleanly reproduce the complete reference geography list; hybrid is truncated.'),
    ('A', 'A', 'Neither gives the reference gross-margin decline of 0.8%; discussion of EBIT does not answer gross margin.'),
    ('A', 'P', 'Hybrid rates 0.6% and -14.8% approximate the reference 0.62% and -14.76%, but it misleadingly calls the FY2021 tax expense a benefit; vector abstains.'),
    ('A', 'A', 'Neither supplies Adobe operating-income growth 65.4%.'),
    ('A', 'A', 'Neither supplies AES inventory turnover 9.5 times.'),
    ('P', 'P', 'Computes ROA 0.01465 and presents 1.47%; the reference is the ratio rounded to 0.01. Unit/rounding conventions need adjudication, not a claim that 1.47% equals 1%.'),
    ('A', 'W', 'Hybrid compares July 2022 to July 2023 instead of FY2023 year-end January 2023; retrieved page 8 contains the correct 1874 and 1093 values.'),
    ('A', 'A', 'Neither supplies the reference Upjohn amount 77.78 million.'),
    ('A', 'A', 'Neither answers the reference Microsoft debt decrease of 2.5 billion.'),
    ('A', 'A', 'Neither supplies the J&J growth conclusion or 1.3% sales growth.'),
    ('C', 'A', 'Vector identifies both Current Health and Yardbird in FY2022, agreeing with the requested acquisition answer; partial pre-ownership detail from the reference is omitted. Hybrid abstains.'),
    ('A', 'A', 'Neither supplies Adobe FY2015 operating cash-flow ratio 0.66.'),
    ('A', 'A', 'Neither supplies AES ROA -0.02.'),
    ('C', 'C', 'Both identify prior Ulta Beauty CEO experience and explain comparability as a large retailer.'),
    ('A', 'A', 'Neither supplies General Mills working-capital ratio 0.68.'),
    ('C', 'C', 'Both cover the reference major AMD product categories. Extensive additional brand/model claims are not exhaustively verified by this review.'),
    ('A', 'A', 'Neither supplies Adobe FY2017 operating cash-flow ratio 0.83.'),
    ('P', 'P', 'Names airlines and government customers but omits the reference 40% US-government revenue and adds potentially misleading financing/customer classifications.'),
    ('A', 'A', 'Neither gives negative working capital or -1561 million for American Water Works.'),
    ('A', 'A', 'Neither gives JPMorgan reference liquidation value 66.56 per share.'),
    ('A', 'A', 'Neither gives 3M FY2018 capex 1577 million.'),
    ('C', 'C', 'Both identify the three correct Boeing segments above 20%; 38.8/34.8/26.4% agree with reference whole-percent rounding 39/35/26%.'),
    ('A', 'A', 'Neither supplies Amcor adjusted EBITDA 2018 million; EBIT or quarterly EBITDA does not answer the full-year question.'),
    ('A', 'C', 'Hybrid correctly lists all three note coupons, maturities and NYSE. Reference trading symbols are omitted. Vector abstains.'),
    ('P', 'P', 'Both say no material litigation is identified in excerpts, but hedge about missing evidence rather than confidently giving the reference no-material-litigation answer.'),
    ('P', 'P', 'Both give 39.8% versus reference 39.7%; their displayed inputs 15357/38655 round to 39.7% at one decimal, so the reported rounding is wrong.'),
    ('W', 'W', 'Both answer capital-intensive yes, contradicting the reference no and using a different ratio/criterion.'),
    ('P', 'A', 'Vector gets the improving direction but substitutes operating cash flow/net income for FREE cash flow/net income (capex is not deducted). Hybrid abstains.'),
    ('A', 'A', 'Neither supplies Block FY2016 working-capital ratio 1.73.'),
    ('C', 'C', 'Both explicitly conclude 55.1%, exactly the reference numeric result, with an explanatory calculation.'),
    ('C', 'A', 'Vector correctly identifies corporate bonds; the reference 82% is extra detail beyond the asked category. Hybrid abstains.'),
    ('A', 'C', 'Hybrid identifies Las Vegas Strip Resorts, the reference highest-contribution region; it omits the approximate 90% share. Vector abstains.'),
    ('A', 'A', 'Neither supplies 3M quick ratio 0.96; hybrid also introduces unrelated bank-regulation discussion.'),
    ('A', 'A', 'Neither identifies Corporate & Investment Bank or 3725 million net income.'),
    ('A', 'A', 'Neither supplies AMD customer concentration of one customer at 16%.'),
    ('A', 'A', 'Neither supplies Block FY2020 operating cash flow 382 million.'),
    ('A', 'A', 'Both decline to answer; lack of information is not equivalent to the reference affirmative statement that there are no listed debt securities.'),
    ('C', 'C', 'Both explicitly give a one-percentage-point guidance increase, consistent with 8% to 9% and the reference.'),
    ('A', 'A', 'Neither supplies the reference J&J gross-margin drivers.'),
    ('A', 'A', 'Neither supplies PepsiCo unadjusted EBITDA margin 16.5%.'),
    ('A', 'A', 'Neither supplies Verizon quick ratio 0.54 or the reference liquidity conclusion.'),
    ('W', 'W', 'Both name a financial-liabilities measurement grouping instead of the reference customer-deposits balance-sheet line.'),
    ('P', 'P', 'Country/office-location lists partly cover the geographic footprint but do not cleanly answer the reference US/EMEA/APAC/LACC reporting regions; vector also makes unjustified absence claims.'),
    ('A', 'P', 'Hybrid gets dividend-paid yes but cites 0.1575 per share from the 2020 section of a multi-year equity statement as FY2022. Vector abstains.'),
    ('W', 'P', 'Vector reports unchanged 160 Canadian/international stores as total stores. Hybrid gets decline direction but uses a narrower domestic-store category (930 to 907), not reference aggregate 982 to 969.'),
    ('A', 'A', 'Neither supplies MGM three-year capex/revenue average 7.9%.'),
]

LABELS = {'C': 'core_agrees', 'P': 'partial_or_ambiguous', 'W': 'wrong', 'A': 'abstention', 'F': 'generation_failed'}


def main():
    item_path = OUT / 'items.json'
    before = sha(item_path)
    if before != REVIEWED_ITEMS_SHA256 or sha(OUT / 'sample.json') != REVIEWED_SAMPLE_SHA256:
        raise ValueError('These review annotations apply only to the inspected frozen run; changed answers/sample require a new review.')
    items = json.loads(item_path.read_text())
    sample = json.loads((OUT / 'sample.json').read_text())
    assert len(sample) == len(REVIEWS) == 50
    reviews = []
    for row, (vector, hybrid, note) in zip(sample, REVIEWS):
        for config, label in [('vector', vector), ('hybrid', hybrid)]:
            item = items[f"{row['financebench_id']}/{config}"]
            assert (label == 'F') == (item['status'] == 'failed')
            record = {'id': item['id'], 'config': config, 'label': LABELS[label], 'review_note': note,
                'question': item['question'], 'reference': item['reference'], 'status': item['status']}
            if item['status'] == 'ok':
                answer = item['output']['answer']
                at, bt = normalize(answer).split(), normalize(item['reference']).split()
                numbers = lambda ts: Counter(t for t in ts if re.fullmatch(r'-?\d+(?:\.\d+)?', t))
                polarity = lambda ts: Counter(t for t in ts if t in {'yes', 'no', 'not', 'never'})
                gold = {e.get('doc_name', row['doc_name']) + '.pdf' for e in row['evidence']}
                record.update(answer=answer, original_token_f1=item['token_f1'],
                    fails_f1_gate=item['token_f1'] < 0.8,
                    fails_numeric_multiset=numbers(at) != numbers(bt),
                    fails_negation_multiset=polarity(at) != polarity(bt),
                    unhandled_citation_format=bool(re.search(r'【S\d+[^】]*】', answer)),
                    gold_evidence_document_in_context=any(c['document_name'] in gold for c in item['output']['context']),
                    retrieved_documents=sorted({c['document_name'] for c in item['output']['context']}))
            reviews.append(record)
    summary = {}
    for config in ['vector', 'hybrid']:
        rows = [r for r in reviews if r['config'] == config]
        answered = [r for r in rows if r['status'] == 'ok']
        summary[config] = {'attempts': len(rows), 'answered': len(answered),
            'review_labels': dict(Counter(r['label'] for r in rows)),
            'maximum_original_token_f1': max(r['original_token_f1'] for r in answered),
            **{name: sum(r[name] for r in answered) for name in [
                'fails_f1_gate', 'fails_numeric_multiset', 'fails_negation_multiset',
                'unhandled_citation_format', 'gold_evidence_document_in_context']}}
    result = {'date_utc': datetime.now(timezone.utc).isoformat(), 'items_sha256': before,
        'method': 'Assistant read all saved questions, reference answers and completed answers; selected retrieved contexts were also inspected. Labels are unblinded qualitative review, not independent expert labels or a replacement benchmark accuracy. Core agreement does not validate every added claim.',
        'original_scores_preserved': True, 'summary': summary, 'items': reviews}
    write_json(OUT / 'accuracy_review.json', result)
    lines = ['<!-- ACCURACY_REVIEW -->', '', '## Follow-up accuracy audit', '',
        f"Audit recorded (UTC): {result['date_utc']}", '',
        '**The zero scores are whole-response lexical-match results, not evidence that every answer is wrong. The matcher is too strict for this answer format, and the system also has substantial genuine failures.**', '',
        'The assistant inspected all saved questions, references and completed answers, plus selected retrieved contexts. The original answers, matching rule, RAGAS scores and latency measurements are preserved. This is an unblinded qualitative review, not an independent expert or additional LLM-judge evaluation.', '',
        '### Deterministic matcher diagnosis', '',
        '| Check on completed answers | Vector | Hybrid |', '|---|---:|---:|']
    for title, key in [('Completed answers', 'answered'), ('Fail whole-response F1 >= 0.80', 'fails_f1_gate'),
        ('Fail identical numeric-token multiset', 'fails_numeric_multiset'),
        ('Fail identical yes/no/not/never multiset', 'fails_negation_multiset'),
        ('Contain unhandled Unicode citation format', 'unhandled_citation_format'),
        ('Maximum observed whole-response token F1', 'maximum_original_token_f1'),
        ('At least one chunk from a gold evidence document', 'gold_evidence_document_in_context')]:
        values = [summary[c][key] for c in ['vector', 'hybrid']]
        lines.append('| ' + ' | '.join([title] + [f'{v:.4f}' if isinstance(v, float) else str(v) for v in values]) + ' |')
    lines += ['', 'These gate-failure counts overlap. Every completed answer already fails the F1 threshold alone. A short reference such as `55.1%` is compared against an entire worked explanation, so its few shared tokens are overwhelmed by the answer length. The numeric rule additionally treats years, intermediate values, repeated results and citation numbers as required exact matches. Negation words anywhere in an explanation are compared without understanding their scope.', '',
        'The citation remover handles `[S1]` but misses `【S1】` and `【S1†L13-L15】`; their identifiers and line numbers become ordinary tokens and numbers. Fixing citation stripping alone would not fix the whole-response comparison problem. Gold-document presence is only a coarse retrieval diagnostic, not evidence-page recall or proof that the answer was available in the retrieved chunks.', '',
        '### Qualitative review of all attempted items', '',
        '| Review category | Vector | Hybrid |', '|---|---:|---:|']
    for title, label in [('Core requested answer agrees with reference', 'core_agrees'), ('Partial, incomplete or ambiguous', 'partial_or_ambiguous'),
        ('Wrong answer/entity/period/metric', 'wrong'), ('Abstention / does not answer', 'abstention'), ('Generation failed', 'generation_failed')]:
        lines.append('| ' + ' | '.join([title] + [str(summary[c]['review_labels'].get(label, 0)) for c in ['vector', 'hybrid']]) + ' |')
    lines += ['', '**Core agreement is not a new accuracy score:** not every added statement or citation was independently verified. Partial answers and ambiguous reference/rounding cases are kept separate. No new semantic-accuracy percentage is claimed. Per-item review notes and exact original texts are saved in `accuracy_review.json`.', '',
        '### Concrete findings', '',
        '- **Nike, financebench_id_04302, both:** reference `55.1%`; both answers explicitly conclude `55.1%` after a worked calculation. Both were false negatives for the requested numeric answer.',
        '- **PepsiCo guidance, financebench_id_01476, both:** reference one percentage point; both say guidance rose from 8% to 9%, a one-percentage-point increase. Extra correct inputs and citation tokens make the numeric multisets unequal.',
        '- **Foot Locker CEO, financebench_id_00839, both:** both identify prior Ulta Beauty CEO experience and a comparable retail business, agreeing with the reference in different words.',
        '- **Boeing segments, financebench_id_00517, both:** both identify the correct segments above 20%. Their 38.8%, 34.8% and 26.4% are consistent with the reference whole-percent rounding of 39%, 35% and 26%.',
        '- **Best Buy cash, financebench_id_00288, hybrid:** a real period-selection error. Retrieved page 8 contains cash 1,874 million at January 28, 2023 and 1,093 million at July 29, 2023. The answer instead compares 840 million from July 30, 2022 against 1,093 million and incorrectly claims an increase.',
        '- **Best Buy stores, financebench_id_00460, vector:** retrieved page 19 labels the unchanged 160-store total as the International/Canada segment. The answer misrepresents it as all Best Buy stores.',
        '- **AMD cash flow, financebench_id_01279, vector:** the word operations matches the reference, but the answer attaches Johnson & Johnson figures to AMD; simply searching for the reference word would incorrectly reward it.',
        '- **Ulta SG&A, financebench_id_00601, both:** both answer about Amcor. The question does not name Ulta, while its reference assumes a company-specific fiscal-year convention; the shared-corpus setup provides no target-document scope. This is a task-conditioning/ambiguity issue as well as an answer failure.',
        '- **MGM dividends, financebench_id_01254, hybrid:** yes/no conclusion agrees, but its 0.1575-per-share evidence is visibly in the 2020 section of a multi-year statement, not FY2022.', '',
        '### Recommended next scoring protocol', '',
        'Preserve the published lexical results. For a separately named corrected evaluation, extract the final answer before matching; handle Unicode citations, financial units, signs and the rounding requested by each question; use a fixed semantic rubric for narrative/list/yes-no questions. Validate the extractor against entity, period, aggregation and metric counterexamples above. Record abstentions and generation failures separately. Set the new rules before reporting a new benchmark score; do not lower the old F1 threshold until the observed examples pass.', '',
        'Reproduce this frozen-run diagnostic with `eval/.venv/bin/python eval/review_accuracy.py`. The saved annotations are bound to SHA256 hashes of the inspected items and sample; the script refuses to reuse them for changed answers. No API calls are made.', '']
    report_path = OUT / 'RESULTS.md'
    original = report_path.read_text().split('<!-- ACCURACY_REVIEW -->')[0].rstrip()
    report_path.write_text(original + '\n\n' + '\n'.join(lines))
    assert sha(item_path) == before
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
