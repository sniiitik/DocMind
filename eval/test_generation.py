"""Exercise the production query's truncation recovery without model imports."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock
import os

from fastapi import HTTPException


def query_with(completions):
    # Importing retriever normally initializes two large external resources.
    # Compile its actual query handler alone; supply deterministic boundary stubs.
    source = Path(__file__).resolve().parents[1] / 'backend/retriever.py'
    tree = ast.parse(source.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'query')
    fn.decorator_list = []
    create = Mock(side_effect=completions)
    retrieved = [{'text': 'Evidence', 'id': 'chunk', 'metadata': {'document_name': 'test.pdf', 'source': 'test.pdf', 'page': 1}}]
    environment = {'QueryRequest': object, 'os': os, 'HTTPException': HTTPException,
        'detect_mode': lambda r: 'qa', 'detect_intents': lambda *a: [],
        'vector_search': lambda *a: retrieved, 'build_where_filter': lambda r: None,
        'build_context_block': lambda r: ('Evidence', [{'citation_id': 'S1'}]),
        'build_memory_block': lambda c: '', 'build_prompt': lambda *a: 'Prompt',
        'format_source_label': lambda m: 'test.pdf', 'build_traceability': lambda *a: [],
        'groq_client': NS(chat=NS(completions=NS(create=create)))}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), 'exec'), environment)
    request = NS(retrieval_pipeline='vector', question='Question', top_k=5, conversation=[], document_names=[], document_name=None)
    return environment['query'], request, create


def completion(reason, text):
    return NS(choices=[NS(finish_reason=reason, message=NS(content=text))])


class GenerationTests(unittest.TestCase):
    def test_truncation_retries_with_larger_budget_and_returns_completed_answer(self):
        query, request, create = query_with([completion('length', 'Partial'), completion('stop', 'Complete')])
        result = query(request)
        self.assertEqual(result['answer'], 'Complete')
        self.assertEqual([c.kwargs['max_completion_tokens'] for c in create.call_args_list], [8192, 16384])
        self.assertEqual(result['generation_attempts'][-1]['finish_reason'], 'stop')

    def test_repeated_truncation_is_a_failure_never_a_partial_answer(self):
        query, request, _ = query_with([completion('length', 'Partial'), completion('length', 'Still partial')])
        with self.assertRaises(HTTPException) as caught:
            query(request)
        self.assertEqual(caught.exception.status_code, 502)


if __name__ == '__main__':
    unittest.main()
