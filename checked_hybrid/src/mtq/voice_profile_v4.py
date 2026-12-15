"""Experimental CPU voice composition with explicit missing speech and strict math."""
import time
from mtq.partial_speech import PartialTranscriptAdapter,UnintelligiblePlaceholderTranscriber
from mtq.speech_quality_v2 import QualityTriggeredTranscriber
from mtq.voice_text import LabelBoundaryTranscriber
from mtq.voice_statement_grid import TruthGridLabelTranscriber
from mtq.numeric_statements_v2 import NumericStatementSolver
from mtq.voice_quality_gate import QualityGuardedTextSolver
from mtq.voice_pipeline import VoiceQuestionSolver


def build_voice_profile(primary,secondary,text_solver,archive_root,*,clock=time.monotonic):
    partial=PartialTranscriptAdapter(primary,clock=clock)
    quality=QualityTriggeredTranscriber(partial,secondary,clock=clock)
    explicit=UnintelligiblePlaceholderTranscriber(quality)
    transcriber=TruthGridLabelTranscriber(LabelBoundaryTranscriber(explicit))
    solver=QualityGuardedTextSolver(NumericStatementSolver(text_solver,clock=clock))
    return VoiceQuestionSolver(transcriber,solver,archive_root,clock=clock)
