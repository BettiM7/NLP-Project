import base64
import io
import json
import tempfile
import time
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

from mtq.challenge import ChallengeClient
from mtq.live import run_live
from mtq.parakeet_worker import decode_request, hypothesis_text, silent_wav, wav_duration
from mtq.speech import ParakeetClient, worker_url
from mtq.strategies import create_strategy


def wav(seconds=0.5, rate=24000):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"\1\0" * int(seconds * rate))
    return buffer.getvalue()


class WorkerRequestTests(unittest.TestCase):
    def test_decodes_base64_wavs_in_order(self):
        recordings = [wav(0.5), wav(1.0)]
        body = json.dumps({"audio": [base64.b64encode(r).decode() for r in recordings]}).encode()
        self.assertEqual(decode_request(body), recordings)
        self.assertAlmostEqual(wav_duration(recordings[1]), 1.0)
        self.assertAlmostEqual(wav_duration(silent_wav()), 1.0)

    def test_rejects_malformed_requests(self):
        for body in (b"not json", b"[]", json.dumps({"audio": []}).encode(),
                     json.dumps({"audio": ["***"]}).encode(),
                     json.dumps({"audio": [base64.b64encode(b"RIFFnotwave").decode()]}).encode(),
                     json.dumps({"audio": [base64.b64encode(wav()).decode()] * 9}).encode()):
            with self.assertRaises(ValueError):
                decode_request(body)

    def test_hypothesis_text_accepts_objects_and_strings(self):
        self.assertEqual(hypothesis_text(Mock(text=" Piano. ")), "Piano.")
        self.assertEqual(hypothesis_text(" Harp "), "Harp")
        self.assertEqual(hypothesis_text(Mock(text=None)), "")


class ParakeetClientTests(unittest.TestCase):
    def test_url_must_be_local_or_https(self):
        self.assertEqual(worker_url("http://127.0.0.1:18100/"), "http://127.0.0.1:18100")
        for url in ("http://example.com:18100", "http://127.0.0.1:18100/v1", "ftp://localhost"):
            with self.assertRaises(ValueError):
                worker_url(url)

    @patch("mtq.speech.requests.Session")
    def test_transcribe_sends_one_batch(self, session_class):
        session = session_class.return_value.__enter__.return_value
        session.post.return_value = Mock(status_code=200)
        session.post.return_value.json.return_value = {"texts": ["Q?", "A"], "seconds": 0.2}
        client = ParakeetClient()
        recordings = [wav(), wav()]
        self.assertEqual(client.transcribe(recordings, timeout=10)["texts"], ["Q?", "A"])
        payload = session.post.call_args.kwargs["json"]
        self.assertEqual([base64.b64decode(item) for item in payload["audio"]], recordings)
        self.assertEqual(session.post.call_args.args[0], "http://127.0.0.1:18100/v1/transcribe")
        client.close()

    @patch("mtq.speech.requests.Session")
    def test_rejects_wrong_transcript_count_and_errors(self, session_class):
        session = session_class.return_value.__enter__.return_value
        session.post.return_value = Mock(status_code=200)
        session.post.return_value.json.return_value = {"texts": ["only one"]}
        client = ParakeetClient()
        with self.assertRaises(RuntimeError):
            client.transcribe([wav(), wav()], timeout=10)
        session.post.return_value = Mock(status_code=400)
        session.post.return_value.json.return_value = {"error": "bad audio"}
        with self.assertRaisesRegex(RuntimeError, "bad audio"):
            client.transcribe([wav()], timeout=10)
        client.close()

    @patch("mtq.speech.requests.Session")
    def test_enforces_wall_clock_timeout(self, session_class):
        session = session_class.return_value.__enter__.return_value
        session.post.side_effect = lambda *args, **kwargs: time.sleep(0.5)
        client = ParakeetClient()
        with self.assertRaises(TimeoutError):
            client.transcribe([wav()], timeout=0.05)
        client.close()


class ChallengeAudioTests(unittest.TestCase):
    @patch("mtq.challenge.requests.Session")
    def test_voice_request_and_download(self, session_class):
        session = session_class.return_value
        client = ChallengeClient()
        client.request_question("entertainment", mode="voice")
        self.assertEqual(session.post.call_args.kwargs["json"],
                         {"category": "entertainment", "mode": "voice"})
        session.get.return_value.content = wav()
        self.assertEqual(client.download_audio("/api/challenge/questions/7/options/2/audio",
                                               timeout=3), wav())
        self.assertEqual(session.get.call_args.args[0],
                         "https://mai-nlp-course.usi.ch/api/challenge/questions/7/options/2/audio")
        for path in ("https://evil.example/audio", "/api/challenge/questions/../x/audio",
                     "/api/challenge/questions/7"):
            with self.assertRaises(ValueError):
                client.download_audio(path, timeout=3)
        session.get.return_value.content = b"<html>"
        with self.assertRaises(ValueError):
            client.download_audio("/api/challenge/questions/7/audio", timeout=3)
        with self.assertRaises(ValueError):
            client.request_question("entertainment", mode="video")


class VoiceLiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "voice.json"
        self.client = Mock(timeout=5)
        self.client.status.return_value = {"open": True, "round": {"id": 2, "practice": True},
                                           "pending": None}
        self.client.request_question.return_value = {"remainingMs": 60000, "question": {
            "id": 9, "category": "entertainment", "mode": "voice",
            "audio": "/api/challenge/questions/9/audio",
            "options": [{"id": 0, "audio": "/api/challenge/questions/9/options/0/audio"},
                        {"id": 1, "audio": "/api/challenge/questions/9/options/1/audio"}]}}
        self.client.download_audio.side_effect = lambda path, timeout: path.encode()
        self.client.answer.return_value = {"outcome": "correct", "points": 1}
        self.transcriber = Mock()
        self.transcriber.transcribe.return_value = {
            "texts": [" Which instrument has 88 keys? ", "Violin.", "Piano."], "seconds": 0.3}
        self.llm = Mock(model="local", think=False)
        self.llm.generate.return_value = '{"option_id": 1, "confidence": 0.9}'
        self.strategy = create_strategy(1, self.llm)

    def run_voice(self, **kwargs):
        return run_live(self.client, self.strategy, category="entertainment", count=1,
                        round_id=2, practice=True, trace_path=self.path, mode="voice",
                        transcriber=self.transcriber, **kwargs)

    def test_transcripts_reach_the_strategy_and_trace(self):
        audio_dir = Path(self.temp.name) / "audio"
        report = self.run_voice(audio_dir=audio_dir)
        self.assertEqual(report["stop_reason"], "completed")
        self.assertEqual(report["mode"], "voice")
        self.client.request_question.assert_called_once_with("entertainment", mode="voice")
        recordings = self.transcriber.transcribe.call_args.args[0]
        self.assertEqual(recordings[0], b"/api/challenge/questions/9/audio")
        self.assertEqual(len(recordings), 3)
        prompt = self.llm.generate.call_args.args[0]
        self.assertIn("Which instrument has 88 keys?", prompt)
        self.assertIn("Piano.", prompt)
        self.client.answer.assert_called_once()
        self.assertEqual(self.client.answer.call_args.args[:2], (9, 1))
        transcript = json.loads(self.path.read_text())["questions"][0]["transcript"]
        self.assertEqual(transcript["question_text"], "Which instrument has 88 keys?")
        self.assertEqual(transcript["option_texts"], ["Violin.", "Piano."])
        self.assertEqual(sorted(p.name for p in audio_dir.iterdir()),
                         ["9_option0.wav", "9_option1.wav", "9_question.wav"])

    def test_empty_transcript_leaves_question_unanswered(self):
        self.transcriber.transcribe.return_value = {"texts": ["Question?", "", "Piano"]}
        report = self.run_voice()
        self.assertEqual(report["questions"][0]["outcome"], "inference_or_validation_failed")
        self.assertEqual(report["questions"][0]["transcript"]["option_texts"], ["", "Piano"])
        self.client.answer.assert_not_called()
        self.llm.generate.assert_not_called()

    def test_transcription_failure_and_missing_transcriber(self):
        self.transcriber.transcribe.side_effect = RuntimeError("Parakeet returned HTTP 500 boom")
        report = self.run_voice()
        self.assertEqual(report["questions"][0]["error_type"], "RuntimeError")
        self.assertEqual(report["questions"][0]["error_message"], "Parakeet returned HTTP 500 boom")
        self.client.answer.assert_not_called()
        with self.assertRaises(ValueError):
            run_live(self.client, self.strategy, category="entertainment", count=1, round_id=2,
                     practice=True, trace_path=Path(self.temp.name) / "x.json", mode="voice")

    def test_text_question_is_rejected_in_voice_mode(self):
        self.client.request_question.return_value["question"]["mode"] = "text"
        report = self.run_voice()
        self.assertEqual(report["questions"][0]["outcome"], "inference_or_validation_failed")
        self.transcriber.transcribe.assert_not_called()


if __name__ == "__main__":
    unittest.main()
