import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'backend'))
from document_routing import catalog_from_metadatas, route_documents


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.catalog = catalog_from_metadatas([{'document_name': s + '.pdf'} for s in [
            'ADOBE_2015_10K', 'ADOBE_2016_10K', 'ADOBE_2022_10K',
            'JPMORGAN_2021Q1_10Q', 'JPMORGAN_2022Q2_10Q',
            'JOHNSON_JOHNSON_2022_10K', 'PEPSICO_2023Q1_EARNINGS',
            'PEPSICO_2022_10K', 'AMD_2022_10K']])

    def test_company_and_year(self):
        result = route_documents('What was Adobe operating cash flow in FY2015?', self.catalog)
        self.assertEqual(result['documents'], ['ADOBE_2015_10K.pdf'])

    def test_ticker_alias_quarter_and_year(self):
        result = route_documents('Which JPM segment led in 2021 Q1?', self.catalog)
        self.assertEqual(result['documents'], ['JPMORGAN_2021Q1_10Q.pdf'])

    def test_fiscal_year_short_form(self):
        self.assertEqual(route_documents('AMD liquidity in FY22?', self.catalog)['documents'], ['AMD_2022_10K.pdf'])

    def test_multiple_periods(self):
        self.assertEqual(route_documents('Adobe growth FY2015 to FY2016', self.catalog)['documents'], ['ADOBE_2015_10K.pdf', 'ADOBE_2016_10K.pdf'])

    def test_jnj_alias(self):
        self.assertEqual(route_documents('What drove margins at JnJ in FY2022?', self.catalog)['companies'], ['JOHNSONJOHNSON'])

    def test_quarter_earnings_not_forced_to_10q(self):
        self.assertEqual(route_documents('PepsiCo FY2023Q1 guidance?', self.catalog)['documents'], ['PEPSICO_2023Q1_EARNINGS.pdf'])

    def test_absent_company_does_not_invent_one(self):
        result = route_documents('What drove SG&A changes in FY2022?', self.catalog)
        self.assertEqual(result['companies'], [])
        self.assertGreater(len(result['documents']), 1)

    def test_filing_type(self):
        result = route_documents('Compare JPMorgan 10-Q filings', self.catalog)
        self.assertEqual(result['filing_types'], ['10Q'])


if __name__ == '__main__':
    unittest.main()
