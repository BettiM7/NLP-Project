import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from mtq.live import run_live
from mtq.strategies import create_strategy
from mtq.transcripts import TranscriptRepair, merge_word_edits, strip_fillers


def question(text, *options, category="ancient_history"):
    return {"id": 3, "category": category, "mode": "voice", "text": text,
            "options": [{"id": index, "text": option} for index, option in enumerate(options)]}


class StripFillerTests(unittest.TestCase):
    def test_removes_noise_seen_in_live_transcripts(self):
        cases = {
            "Throw glass in the trash? Heh heh.": "Throw glass in the trash?",
            "Ha ha ha ha ha! A compass.": "A compass.",
            "Ha, 625.": "625.",
            "Uh-huh, when six hundred forty-eight?": "When six hundred forty-eight?",
            "Ha ha jazz and Syria.": "Jazz and Syria.",
            "Uh Lucas?": "Lucas?",
            "Hehehehe": "",
            "Uh, the Hague.": "The Hague.",
            "Haha ha, a boosted fission weapon.": "A boosted fission weapon.",
            "Hehehehehehe MGM Grand.": "MGM Grand.",
        }
        for raw, expected in cases.items():
            self.assertEqual(strip_fillers(raw), expected, raw)

    def test_leaves_real_words_alone(self):
        for text in ("Ha Long Bay", "Ho Chi Minh City", "Hamlet", "He said he would go home.",
                     "What is the role of the mummy in Egypt?", "Four?", "Organophosphates.",
                     "May Vide 125 100 648."):
            self.assertEqual(strip_fillers(text), text)


class TranscriptRepairTests(unittest.TestCase):
    def setUp(self):
        self.question = question("Which term refers to the dwelling place of a deity?",
                                 "Pain him.", "Uh Tamplum", "Ha ha ha", "Lucas?")

    def test_cleanup_without_model_keeps_noise_only_options(self):
        repaired, details = TranscriptRepair().apply(self.question, timeout=10)
        self.assertEqual([o["text"] for o in repaired["options"]],
                         ["Pain him.", "Tamplum", "Ha ha ha", "Lucas?"])
        self.assertNotIn("repair_status", details)
        self.assertEqual(repaired["id"], 3)

    def test_model_repair_is_used_and_cleaned_text_is_sent(self):
        llm = Mock(model="ministral-3:14b")
        llm.generate.return_value = json.dumps({
            "question": "Which term refers to the dwelling place of a deity?",
            "options": ["Pantheon", "Templum", "Ha ha ha", "Lucus"]})
        repaired, details = TranscriptRepair(llm, seconds=5).apply(self.question, timeout=40)
        # "Pain him." -> "Pantheon" is too far in spelling to be told from a rewrite.
        self.assertEqual([o["text"] for o in repaired["options"]],
                         ["Pain him.", "Templum", "Ha ha ha", "Lucus"])
        self.assertEqual(details["repair_status"], "repaired")
        prompt = llm.generate.call_args.args[0]
        self.assertIn("Option 2: Tamplum", prompt)
        self.assertIn("Category: ancient_history", prompt)
        kwargs = llm.generate.call_args.kwargs
        self.assertEqual(kwargs["timeout"], 5)
        self.assertEqual(kwargs["temperature"], 0)
        self.assertEqual(kwargs["format_schema"]["properties"]["options"]["minItems"], 4)

    def test_failures_keep_the_cleaned_transcript(self):
        for effect, status in ((TimeoutError(), "timeout"), (ValueError("bad"), "failed")):
            llm = Mock(model="m")
            llm.generate.side_effect = effect
            repaired, details = TranscriptRepair(llm).apply(self.question, timeout=40)
            self.assertEqual(details["repair_status"], status)
            self.assertEqual(repaired["options"][1]["text"], "Tamplum")
        llm = Mock(model="m")
        llm.generate.return_value = json.dumps({"question": "Q", "options": ["a", "b"]})
        self.assertEqual(TranscriptRepair(llm).apply(self.question, timeout=40)[1]["repair_status"],
                         "failed")
        _, details = TranscriptRepair(llm).apply(self.question, timeout=0)
        self.assertEqual(details["repair_status"], "no_time")

    def test_guards_reject_answers_merges_and_invented_options(self):
        llm = Mock(model="m")
        llm.generate.return_value = json.dumps({
            "question": "Which term refers to the dwelling place of a deity?",
            "options": ["Pantheon", "Templum, which is the correct answer because the Romans "
                        "used it for the consecrated space of a god's house",
                        "Ha ha ha", "Lucus"]})
        repaired, details = TranscriptRepair(llm).apply(self.question, timeout=40)
        self.assertEqual(repaired["options"][1]["text"], "Tamplum")
        self.assertEqual(details["rejected_edits"], 2)  # Pantheon and the explanation.

        llm.generate.return_value = json.dumps({
            "question": "Q?", "options": ["Templum", "Templum", "Ha ha ha", "Lucus"]})
        repaired, _ = TranscriptRepair(llm).apply(self.question, timeout=40)
        self.assertEqual(repaired["options"][0]["text"], "Pain him.")

        empty = question("Which?", "A", "", "C", "D")
        llm.generate.return_value = json.dumps({"question": "Which?",
                                                "options": ["A", "Invented", "C", "D"]})
        repaired, _ = TranscriptRepair(llm).apply(empty, timeout=40)
        self.assertEqual(repaired["options"][1]["text"], "")


class WordEditGuardTests(unittest.TestCase):
    """Cases from the first live run with repair (voice_20261130T134506_135335Z)."""

    def test_keeps_recognition_fixes(self):
        for original, repaired, expected in (
                ("Platinism.", "Platonism.", "Platonism."),
                ("Cast grain reflector?", "Cassegrain reflector", "Cassegrain reflector?"),
                ("Born Invasion by the Hicksos", "Foreign invasion by the Hyksos.",
                 "Born Invasion by the Hyksos."),
                ("It represents the dentity matrix.", "It represents the identity matrix.",
                 "It represents the identity matrix."),
                ("Leninism views the lumpin', pro tariat as the force.",
                 "Leninism views the lumpenproletariat as the force.",
                 "Leninism views the lumpenproletariat as the force.")):
            self.assertEqual(merge_word_edits(original, repaired)[0], expected)

    def test_rejects_answer_changing_rewrites(self):
        for original, repaired in (
                ("Rick Peels", "Rick Rorty"),
                ("Globalism?", "Nativism"),
                ("Carbon forms ionic bonds exclusively.", "Carbon forms covalent bonds exclusively."),
                ("To find ways for animals to live longer.", "To find ways for humans to live longer."),
                ("A territory ruled by a monarch?", "A territory ruled by a single sovereign authority."),
                ("The curvature of space due to gravitational forces.",
                 "The relative velocity between two inertial frames."),
                ("Argument from reason.", "The argument from illusion."),
                ("Hehehehehehehehehehe", "Horror")):
            self.assertEqual(merge_word_edits(original, repaired)[0], original)

    def test_strips_labels_and_markdown(self):
        self.assertEqual(merge_word_edits("True, true.", "Option 1: True, true.")[0], "True, true.")
        self.assertEqual(merge_word_edits("Flamin Daielis rules", "**Flamen Dialis** rules")[0],
                         "Flamen Dialis rules")


class VoiceRepairLiveTests(unittest.TestCase):
    def test_repaired_text_reaches_strategy_and_trace(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "voice.json"
        client = Mock(timeout=5)
        client.status.return_value = {"open": True, "round": {"id": 2, "practice": True},
                                      "pending": None}
        client.request_question.return_value = {"remainingMs": 60000, "question": {
            "id": 9, "category": "high_school_science", "mode": "voice",
            "audio": "/api/challenge/questions/9/audio",
            "options": [{"id": 0, "audio": "/api/challenge/questions/9/options/0/audio"},
                        {"id": 1, "audio": "/api/challenge/questions/9/options/1/audio"}]}}
        client.download_audio.side_effect = lambda address, timeout: address.encode()
        client.answer.return_value = {"outcome": "correct", "points": 1}
        transcriber = Mock()
        transcriber.transcribe.return_value = {
            "texts": ["From 0 degrees Selsius to 50.", "Ha ha ha! A ruler.", "Hehehe"]}
        repair_llm = Mock(model="ministral-3:14b")
        repair_llm.generate.return_value = json.dumps({
            "question": "From 0 degrees Celsius to 50.", "options": ["A ruler.", "Hehehe"]})
        llm = Mock(model="local", think=False)
        llm.generate.return_value = '{"option_id": 0, "confidence": 0.9}'
        report = run_live(client, create_strategy(1, llm), category="high_school_science",
                          count=1, round_id=2, practice=True, trace_path=path, mode="voice",
                          transcriber=transcriber,
                          transcript_repair=TranscriptRepair(repair_llm))
        self.assertEqual(report["stop_reason"], "completed")
        self.assertEqual(report["transcript_repair"]["llm_model"], "ministral-3:14b")
        self.assertIn("0 degrees Celsius", llm.generate.call_args.args[0])
        self.assertIn("Option 1: A ruler.", repair_llm.generate.call_args.args[0])
        repair = json.loads(path.read_text())["questions"][0]["transcript"]["repair"]
        self.assertEqual(repair["cleaned_options"], ["A ruler.", "Hehehe"])
        self.assertEqual(repair["question_text"], "From 0 degrees Celsius to 50.")


if __name__ == "__main__":
    unittest.main()
