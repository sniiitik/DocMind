"""Question-only routing over uploaded document metadata; no benchmark labels."""
from pathlib import Path
import re
import sys


ALIASES = {
    'JOHNSONJOHNSON': ['johnson & johnson', 'johnson and johnson', 'johnson johnson', 'jnj', 'j&j'],
    'JPMORGAN': ['jpmorgan chase', 'jp morgan', 'jpmorgan', 'jpm'],
    'PEPSICO': ['pepsico', 'pepsi'],
    'BLOCK': ['block', 'square'],
    'COCACOLA': ['coca cola', 'coca-cola'],
    'CVSHEALTH': ['cvs health', 'cvs'],
    'MGMRESORTS': ['mgm resorts', 'mgm'],
    'ULTABEAUTY': ['ulta beauty', 'ulta'],
    'AMERICANWATERWORKS': ['american water works', 'american waterworks'],
    'AMERICANEXPRESS': ['american express', 'amex'],
    'BESTBUY': ['best buy', 'bestbuy'],
    'FOOTLOCKER': ['foot locker', 'footlocker'],
    'GENERALMILLS': ['general mills'],
}


def invalidate_document_catalog():
    module = sys.modules.get('retriever')
    if module and hasattr(module, 'document_catalog'):
        module.document_catalog.cache_clear()


def document_metadata(filename):
    """Recognize descriptive filing filenames; unknown fields remain unknown."""
    stem = Path(filename).stem
    match = re.match(r'^(?P<company>.+?)[_ -](?P<year>20\d{2})(?:Q(?P<quarter>[1-4]))?[_ -](?P<kind>10K|10Q|8K|EARNINGS)(?:_|$)', stem, re.I)
    if not match:
        return {}
    values = match.groupdict()
    result = {'company': re.sub(r'[^A-Z0-9]', '', values['company'].upper()),
              'company_name': values['company'].replace('_', ' '),
              'fiscal_year': int(values['year']), 'filing_type': values['kind'].upper()}
    if values['quarter']:
        result['fiscal_quarter'] = int(values['quarter'])
    return result


def catalog_from_metadatas(metadatas):
    documents = {}
    for metadata in metadatas:
        name = metadata.get('document_name') or metadata.get('source')
        if not name:
            continue
        documents[name] = {'document_name': name, **document_metadata(name),
            **{k: metadata[k] for k in ['company', 'company_name', 'fiscal_year', 'fiscal_quarter', 'filing_type'] if metadata.get(k)}}
    return sorted(documents.values(), key=lambda x: x['document_name'])


def route_documents(question, catalog):
    q = question.casefold().replace('’', "'")
    companies = set()
    for doc in catalog:
        company = doc.get('company')
        if not company:
            continue
        aliases = ALIASES.get(company, [doc.get('company_name', company).casefold(), company.casefold()])
        for alias in aliases:
            # Spaces, hyphens and ampersands are interchangeable in company names.
            terms = re.findall(r'[a-z0-9]+', alias.casefold())
            pattern = r'(?<![a-z0-9])' + r'[\s&_-]*'.join(map(re.escape, terms)) + r'(?![a-z0-9])'
            if re.search(pattern, q):
                companies.add(company)
                break
    years = {int(y) for y in re.findall(r'\b(20\d{2})\b', q)}
    years |= {2000 + int(y) for y in re.findall(r'\bfy\s*[\'’]?(\d{2})(?!\d)', q)}
    # FY2023 is not preceded by a word boundary before its digits.
    years |= {int(y) for y in re.findall(r'\bfy\s*(20\d{2})', q)}
    for start, end in re.findall(r'(20\d{2})\s*[-–—]\s*(20\d{2})', q):
        if 0 <= int(end) - int(start) <= 10:
            years.update(range(int(start), int(end) + 1))
    quarters = {int(v) for v in re.findall(r'\bq([1-4])\b', q)}
    quarters |= {int(v) for v in re.findall(r'20\d{2}\s*q([1-4])', q)}
    filing_types = {f'10{v.upper()}' for v in re.findall(r'\b10\s*[- ]?\s*([kq])\b', q)}
    if re.search(r'\b8\s*[- ]?\s*k\b', q):
        filing_types.add('8K')
    if 'annual report' in q:
        filing_types.add('10K')
    if re.search(r'earnings (?:release|report)', q):
        filing_types.add('EARNINGS')
    candidates = [d for d in catalog if not companies or d.get('company') in companies]
    reasons = []
    # Prefer explicit matches, but retain company scope when a requested older
    # period is only present inside a newer filing rather than in its title.
    for field, values in [('fiscal_year', years), ('filing_type', filing_types)]:
        if values:
            matched = [d for d in candidates if d.get(field) in values]
            if matched:
                candidates = matched
            else:
                reasons.append(f'{field}_not_in_catalog_retained_scope')
    if quarters:
        matched = [d for d in candidates if d.get('fiscal_quarter') in quarters]
        if matched:
            candidates = matched
        else:
            reasons.append('quarter_not_in_catalog_retained_scope')
    elif years:
        annual = [d for d in candidates if not d.get('fiscal_quarter') or d.get('fiscal_quarter') == 4]
        if annual:
            candidates = annual
    active = bool(companies or years or filing_types or quarters)
    if not companies:
        reasons.append('company_not_named_no_company_filter')
    return {'companies': sorted(companies), 'fiscal_years': sorted(years),
        'filing_types': sorted(filing_types), 'quarters': sorted(quarters),
        'documents': [d['document_name'] for d in candidates] if active else [],
        'routing_applied': active and bool(candidates), 'notes': reasons}
