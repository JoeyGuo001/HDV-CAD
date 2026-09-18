"""Release contracts: standalone generation, index integrity and parallel evidence."""
from __future__ import annotations
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from hdv_cad.api import deepseek_message
from hdv_cad.config import PipelineConfig
from hdv_cad.generator import generate
from hdv_cad.pipeline import HDVCADPipeline
from hdv_cad.retrieval import sha256_file, validate_index
from test_feedback import successful_compile, semantic_output, visual_output

CODE = 'sk0 = Sketch(plane={})\nshape0 = Extrude(sk0, distance=10)\n# End of code\n'
RAW = {"choices": [{"message": {"content": CODE, "reasoning_content": "Use one circle and extrude it."}}]}

class GenerationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root/'data'
        self.data.mkdir()
        for name in ('rag_database.jsonl', 'rag_embeddings_bge_m3.npy', 'index_manifest.json', 'Knowledge_Cons.txt'):
            (self.data/name).write_text('fixture')
        self.work = self.root/'output'
        self.work.mkdir()
        self.config = PipelineConfig()
        self.examples = [{"description": "example", "code": CODE}]*3

    def tearDown(self):
        self.temporary.cleanup()

    def run_generation(self, response=RAW):
        with patch('hdv_cad.generator.DATA_DIR', self.data), \
             patch.dict('os.environ', {"DEEPSEEK_API_KEY": "test-only"}), \
             patch('hdv_cad.generator.retrieve', return_value=self.examples) as rag, \
             patch('hdv_cad.generator.call_deepseek', return_value=response) as api:
            result = generate('target', self.work, self.config)
            return result, rag.call_count, api.call_count

    def test_resuming_initial_candidate_does_not_repeat_retrieval_or_api(self):
        first, rag_calls, api_calls = self.run_generation()
        self.assertEqual((rag_calls, api_calls), (1, 1))
        second, rag_calls, api_calls = self.run_generation()
        self.assertEqual(first, second)
        self.assertEqual((rag_calls, api_calls), (0, 0))

    def test_modified_initial_candidate_is_rejected(self):
        self.run_generation()
        (self.work/'round_0/ssr_code.py').write_text('changed')
        with self.assertRaisesRegex(ValueError, 'modified'):
            self.run_generation()

    def test_changed_knowledge_is_rejected_on_resume(self):
        self.run_generation()
        (self.data/'Knowledge_Cons.txt').write_text('different constraints')
        with self.assertRaisesRegex(ValueError, 'different inputs'):
            self.run_generation()

    def test_invalid_raw_response_is_retained_and_retry_can_progress(self):
        with self.assertRaisesRegex(ValueError, 'reasoning_content'):
            self.run_generation({"choices": [{"message": {"content": CODE}}]})
        self.assertTrue((self.work/'round_0/invalid_initial_responses/attempt_1.json').exists())
        _, rag_calls, api_calls = self.run_generation()
        self.assertEqual((rag_calls, api_calls), (0, 1))

    def test_truncated_response_is_not_accepted_as_complete_ssr(self):
        with self.assertRaisesRegex(RuntimeError, 'truncated'):
            deepseek_message({"choices": [{"finish_reason": "length", "message": RAW['choices'][0]['message']}]})

class ArchitectureTests(unittest.TestCase):
    def test_only_chapter_three_settings_are_accepted(self):
        for name, value in [('rag_top_k', 1), ('lambda_weight', 1),
                            ('max_refinement_rounds', 3), ('syntax_repair_attempts', 0),
                            ('semantic_soft_threshold', 0.9)]:
            config = PipelineConfig()
            setattr(config.generation, name, value)
            with self.assertRaises(ValueError):
                config.validate()

    def test_verifiers_start_in_parallel_with_separate_evidence(self):
        barrier = threading.Barrier(2, timeout=5)
        pipeline = HDVCADPipeline(PipelineConfig(), qwen_client=Mock())
        pipeline._compile_and_render = Mock(side_effect=successful_compile)
        def semantic(target, ssr, cot):
            self.assertEqual((target, ssr, cot), ('target', CODE, 'full cot'))
            barrier.wait()
            return semantic_output(True)
        def visual(target, cot, images):
            self.assertEqual((target, cot), ('target', 'full cot'))
            self.assertTrue(images[-1].name.endswith('MU.png'))
            barrier.wait()
            return visual_output(True)
        pipeline.semantic_verifier.verify = semantic
        pipeline.visual_verifier.verify = visual
        with tempfile.TemporaryDirectory() as temporary:
            summary = pipeline.verify_and_refine('target', CODE, Path(temporary), cot='full cot')
            self.assertTrue(summary['final_verdict']['is_correct'])
            self.assertEqual(summary['feedback_iteration_count'], 0)

class IndexTests(unittest.TestCase):
    def test_corpus_reordering_invalidates_same_size_index(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            database, embeddings, manifest = root/'data.jsonl', root/'vectors.npy', root/'manifest.json'
            records = [{"description": str(i), "code": CODE} for i in range(3)]
            database.write_text('\n'.join(json.dumps(r) for r in records))
            np.save(embeddings, np.eye(3, 1024, dtype=np.float32))
            manifest.write_text(json.dumps({"model": "fixture", "revision": "1",
                "database_sha256": sha256_file(database), "embeddings_sha256": sha256_file(embeddings)}))
            loaded, matrix = validate_index(database, embeddings, manifest, model='fixture', revision='1')
            self.assertEqual(len(loaded), 3)
            database.write_text('\n'.join(json.dumps(r) for r in reversed(records)))
            with self.assertRaisesRegex(ValueError, 'Corpus differs'):
                validate_index(database, embeddings, manifest, model='fixture', revision='1')
