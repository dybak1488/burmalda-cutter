"""Launch and Groq request-limit regressions."""

import unittest
import urllib.error
from unittest import mock

import app


class EndpointTests(unittest.TestCase):
    def test_local_endpoint_uses_hostname_not_substrings(self):
        for url in ("http://localhost:11434/api", "http://127.0.0.1:11434",
                    "http://0.0.0.0:11434", "http://[::1]:11434",
                    "http://host.docker.internal:11434/v1"):
            self.assertTrue(app._is_local_endpoint(url), url)
        for url in ("https://localhost.example.com/v1", "https://example.com/?localhost",
                    "https://127.0.0.1.example.com", "not a url"):
            self.assertFalse(app._is_local_endpoint(url), url)

    def test_groq_hosts_are_matched_by_domain(self):
        self.assertTrue(app._endpoint_matches("https://api.groq.com/openai/v1", ("groq.com",)))
        self.assertFalse(app._endpoint_matches("https://groq.com.example/v1", ("groq.com",)))
        self.assertFalse(app._endpoint_matches("https://example.com/groq.com", ("groq.com",)))


class GroqLimitTests(unittest.TestCase):
    def candidates(self):
        return [dict(start=i * 100., end=i * 100. + 30., duration=30., score=80,
                     text="fragment %d" % i, context_before="", context_after="")
                for i in range(3)]

    def settings(self, base_url):
        return dict(base_url=base_url, api_key="key", model="m", local=False)

    def run_stage(self, base_url):
        answer = lambda *a, **k: {"items": [dict(id=1, score=80, is_ad=False, title="x")]}
        with mock.patch.object(app, "load_llm_verdict", return_value=None), \
                mock.patch.object(app, "save_llm_verdict"), \
                mock.patch.object(app, "_chunk_candidates", side_effect=lambda items: [[x] for x in items]), \
                mock.patch.object(app, "call_llm_json", side_effect=answer), \
                mock.patch.object(app.time, "sleep") as sleep:
            summary = app.apply_llm_scores(self.settings(base_url), self.candidates())
        return summary, sleep.call_count

    def test_only_groq_gets_tpm_pause_and_long_budget(self):
        groq, groq_sleep = self.run_stage("https://api.groq.com/openai/v1/chat/completions")
        other, other_sleep = self.run_stage("https://api.cerebras.ai/v1/chat/completions")
        self.assertEqual(groq["budget_seconds"], app.LLM_GROQ_BUDGET_SECONDS)
        self.assertEqual(other["budget_seconds"], app.LLM_CLOUD_BUDGET_SECONDS)
        self.assertEqual(groq_sleep, 2 * app.LLM_TPM_PAUSE_SECONDS)
        self.assertEqual(other_sleep, 0)

    def test_rate_limit_wait_stops_at_deadline(self):
        error = urllib.error.HTTPError("https://api.groq.com", 429, "limit", {}, None)
        with mock.patch.object(app.urllib.request, "urlopen", side_effect=error), \
                mock.patch.object(app.time, "time", return_value=1000.), \
                mock.patch.object(app.time, "sleep") as sleep:
            result = app.call_llm_json("https://api.groq.com/openai/v1/chat/completions",
                                       "key", "model", "prompt", deadline=1001.)
        self.assertIsNone(result)
        sleep.assert_not_called()


class LaunchWiringTests(unittest.TestCase):
    def test_cancelable_profile_step_is_queued(self):
        event = next(fn for fn in app.demo.fns.values() if fn.fn is app.prepare_content_profile)
        self.assertTrue(event.queue)


if __name__ == "__main__":
    unittest.main()
