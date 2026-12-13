import io
import json
import subprocess
import unittest
from unittest.mock import Mock, patch

from mtq.notebook_setup import setup_ollama

from mtq.challenge import ChallengeClient
from mtq.ollama import OllamaClient
from mtq.ollama_worker import main as worker_main


class ClientTests(unittest.TestCase):
    def test_ollama_alias_setup_pulls_the_source_only_when_needed(self):
        source = "hf.co/mistralai/Ministral-3-14B-Reasoning-2512-GGUF:Q4_K_M"
        alias = "ministral-reasoning:14b"
        url = "http://localhost:11434"
        for installed, remote, needs_pull, needs_copy in (
            ([], True, True, True),
            ([source.lower()], False, False, True),
            ([alias], True, False, False),
        ):
            with self.subTest(installed=installed), patch("requests.get") as get, patch(
                "mtq.ollama.pull_model",
            ) as pull, patch("mtq.ollama.requests.post") as post, patch("builtins.print"):
                get.return_value.json.return_value = {"models": [{"name": tag} for tag in installed]}

                setup_ollama(True, False, url, alias, False, True, remote=remote, source_model=source)

                if needs_pull:
                    pull.assert_called_once_with(source, url)
                else:
                    pull.assert_not_called()
                if needs_copy:
                    post.assert_called_once_with(f"{url}/api/copy", timeout=10,
                                                 json={"source": installed[0] if installed else source,
                                                       "destination": alias})
                else:
                    post.assert_not_called()

    @patch("mtq.ollama_worker.requests.post")
    def test_worker_disables_thinking(self, post):
        post.return_value.json.return_value = {"response": "hello"}
        with patch("sys.stdin", io.StringIO(json.dumps({"base_url": "http://localhost", "model": "example", "prompt": "hi", "think": False}))), patch("sys.stdout", new_callable=io.StringIO) as output:
            worker_main()
        self.assertEqual(json.loads(output.getvalue()), {"response": "hello"})
        self.assertFalse(post.call_args.kwargs["json"]["think"])
        post.return_value.raise_for_status.assert_called_once()

    @patch("mtq.ollama_worker.requests.post")
    def test_worker_forwards_structured_output_schema(self, post):
        schema = {"type": "object", "properties": {"option_id": {"type": "integer"}}}
        payload = {"base_url": "http://localhost", "model": "example", "prompt": "hi", "think": False, "format": schema}
        post.return_value.json.return_value = {"response": '{"option_id": 1}'}
        with patch("sys.stdin", io.StringIO(json.dumps(payload))), patch("sys.stdout", new_callable=io.StringIO):
            worker_main()
        self.assertEqual(post.call_args.kwargs["json"]["format"], schema)

    @patch("mtq.ollama_worker.requests.post")
    def test_worker_preload_omits_prompt_and_preserves_context(self, post):
        request = {"base_url": "http://localhost", "model": "example",
                   "keep_alive": "10m", "num_ctx": 2048}
        post.return_value.json.return_value = {"done_reason": "load"}
        with patch("sys.stdin", io.StringIO(json.dumps(request))), patch("sys.stdout", new_callable=io.StringIO):
            worker_main()
        self.assertEqual(post.call_args.kwargs["json"], {
            "model": "example", "stream": False, "keep_alive": "10m", "options": {"num_ctx": 2048},
        })

    @patch("mtq.ollama_worker.requests.post")
    def test_worker_reports_native_thinking_without_recording_its_text(self, post):
        payload = {"base_url": "http://localhost", "model": "example", "prompt": "hi",
                   "think": True, "num_predict": 1024}
        post.return_value.json.return_value = {"response": '{"option_id": 1}', "thinking": "private draft",
                                               "done_reason": "stop", "eval_count": 40}
        with patch("sys.stdin", io.StringIO(json.dumps(payload))), patch("sys.stdout", new_callable=io.StringIO) as output:
            worker_main()
        self.assertEqual(json.loads(output.getvalue()), {"response": '{"option_id": 1}', "thinking_present": True,
                                                         "done_reason": "stop", "eval_count": 40})
        self.assertTrue(post.call_args.kwargs["json"]["think"])
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_predict"], 1024)

    @patch("mtq.ollama_worker.requests.post")
    def test_worker_uses_imported_model_defaults_on_thinking_flag_rejection(self, post):
        payload = {"base_url": "http://localhost", "model": "example", "prompt": "hi", "think": True,
                   "allow_default_thinking": True, "format": {"type": "object"}, "num_predict": 1024}
        refused = Mock(status_code=400, text='{"error":"example does not support thinking"}')
        accepted = Mock()
        accepted.json.return_value = {"response": '[THINK] scratch [/THINK]\n{"option_id": 1}'}
        post.side_effect = [refused, accepted]
        with patch("sys.stdin", io.StringIO(json.dumps(payload))), patch("sys.stdout", new_callable=io.StringIO) as output:
            worker_main()
        self.assertEqual(json.loads(output.getvalue()), {"response": '{"option_id": 1}',
                                                         "thinking_present": True, "used_default_thinking": True})
        self.assertTrue(post.call_args_list[0].kwargs["json"]["think"])
        self.assertNotIn("think", post.call_args.kwargs["json"])
        self.assertNotIn("format", post.call_args.kwargs["json"])
        self.assertEqual(post.call_args.kwargs["json"]["options"]["num_predict"], 1024)

    @patch("mtq.ollama_worker.requests.post")
    def test_stream_returns_complete_json_and_omits_scratch_text(self, post):
        payload = {"base_url": "http://localhost", "model": "example", "prompt": "hi", "think": True,
                   "stream": True, "format": {"required": ["option_id", "check"]}}
        response = post.return_value
        response.__enter__.return_value = response

        def chunks():
            yield json.dumps({"thinking": "private draft", "done": False})
            yield json.dumps({"response": '{"option_id":1,', "done": False})
            yield json.dumps({"response": '"check":"done"}', "done": False})
            self.fail("Should close the stream as soon as the JSON is complete")

        response.iter_lines.side_effect = chunks
        with patch("sys.stdin", io.StringIO(json.dumps(payload))), patch(
            "sys.stdout", new_callable=io.StringIO,
        ) as output:
            worker_main()
        self.assertTrue(post.call_args.kwargs["stream"])
        self.assertNotIn("private draft", output.getvalue())
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(lines[0]["progress"]["thinking_chunks"], 1)
        self.assertEqual(lines[-1]["done_reason"], "complete_answer")
        self.assertEqual(json.loads(lines[-1]["response"]), {"option_id": 1, "check": "done"})
        response.__exit__.assert_called_once()

    @patch("mtq.ollama.subprocess.run")
    def test_stream_timeout_preserves_progress_counts(self, run):
        run.side_effect = subprocess.TimeoutExpired("ollama", 2, output=(
            b'{"progress":{"thinking_chunks":4,"response_chunks":0}}\n{"pro'
        ))
        with self.assertRaises(TimeoutError) as error:
            OllamaClient("example", think=True, stream=True).generate("hi", timeout=2)
        self.assertEqual(error.exception.progress, {"thinking_chunks": 4, "response_chunks": 0})

    @patch("mtq.ollama_worker.requests.post")
    def test_imported_reasoner_stream_validates_json_after_generation(self, post):
        payload = {"base_url": "http://localhost", "model": "example", "prompt": "hi", "think": True,
                   "allow_default_thinking": True, "stream": True,
                   "format": {"required": ["option_id", "check", "baseline_rejection"]}}
        response = post.return_value
        response.__enter__.return_value = response
        verdict = {"option_id": 1, "check": "Proof.", "baseline_rejection": "Mismatch."}
        response.iter_lines.return_value = iter([
            json.dumps({"response": " \n", "done": False}),
            json.dumps({"response": json.dumps(verdict), "done": False}),
        ])
        with patch("sys.stdin", io.StringIO(json.dumps(payload))), patch(
            "sys.stdout", new_callable=io.StringIO,
        ) as output:
            worker_main()
        sent = post.call_args.kwargs["json"]
        self.assertNotIn("format", sent)
        self.assertIn("Think briefly", sent["system"])
        progress, _, final = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(progress["progress"]["response_nonspace_chars"], 0)
        self.assertTrue(final["response_json_started"])
        self.assertEqual(json.loads(final["response"]), verdict)

    @patch("mtq.ollama.subprocess.run")
    def test_generation_has_wall_clock_timeout(self, run):
        run.return_value.stdout = '{"response": "hello"}'
        self.assertEqual(OllamaClient("example").generate("hi", timeout=3), "hello")
        self.assertEqual(run.call_args.kwargs["timeout"], 3)
        OllamaClient("example", think=True).generate("hi", timeout=3, format_schema={"type": "object"})
        self.assertTrue(json.loads(run.call_args.kwargs["input"])["think"])
        self.assertEqual(json.loads(run.call_args.kwargs["input"])["format"], {"type": "object"})
        run.side_effect = subprocess.TimeoutExpired("ollama", 3)
        with self.assertRaises(TimeoutError):
            OllamaClient("example").generate("hi", timeout=3)

    @patch("mtq.challenge.requests.Session")
    def test_login_and_status_share_session(self, session_class):
        session = session_class.return_value
        session.get.return_value.json.return_value = {"open": False}
        client = ChallengeClient()
        client.login("team", "password")
        self.assertEqual(client.status(), {"open": False})
        self.assertEqual(session.post.call_args.kwargs["timeout"], 5)
        self.assertEqual(session.get.call_args.kwargs["timeout"], 5)
        session.post.return_value.raise_for_status.assert_called_once()
        session.get.return_value.raise_for_status.assert_called_once()

    def test_empty_credentials_are_rejected(self):
        client = ChallengeClient()
        with self.assertRaises(ValueError):
            client.login("", "")
        client.close()


if __name__ == "__main__":
    unittest.main()
