"""Persistent Parakeet speech-to-text worker for voice-mode questions.

The worker loads NVIDIA Parakeet-TDT-0.6B-v2 once and serves transcriptions over
HTTP, bound to 127.0.0.1 by default. It runs in its own Python environment with
NeMo (see VASTAI_setup.md, section 7), so that NeMo's PyTorch pin cannot clash
with vLLM. The module imports only the standard library at load time and does not
depend on the rest of ``mtq``: the file can be copied alone to the GPU machine.

    GET  /health         -> {"status": "ok", "model": ..., "dtype": ..., "peak_vram_mb": ...}
    POST /v1/transcribe  {"audio": ["<base64 WAV>", ...]} -> {"texts": [...], "seconds": ...}

All files in one request are transcribed in one call, in request order. By default
the model runs them one at a time (``--batch-size 1``): a batch pads every file to the
longest one, and on a GPU shared with vLLM and Ollama that padding can run out of memory.
"""

import argparse
import base64
import binascii
import io
import json
import logging
import os
import tempfile
import time
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer

DEFAULT_MODEL = "nvidia/parakeet-tdt-0.6b-v2"
DEFAULT_PORT = 18100
MAX_FILES = 8
MAX_REQUEST_BYTES = 32 * 1024 * 1024
MAX_SECONDS_PER_FILE = 120

log = logging.getLogger("parakeet_worker")


def wav_duration(data: bytes) -> float:
    """Return the duration of a PCM WAV recording, rejecting anything else."""
    try:
        with wave.open(io.BytesIO(data)) as reader:
            frames, rate = reader.getnframes(), reader.getframerate()
    except (wave.Error, EOFError):
        raise ValueError("Audio item is not a PCM WAV file") from None
    if rate <= 0:
        raise ValueError("Audio item has no sample rate")
    duration = frames / rate
    if duration > MAX_SECONDS_PER_FILE:
        raise ValueError(f"Audio item is longer than {MAX_SECONDS_PER_FILE} s")
    return duration


def decode_request(body: bytes) -> list[bytes]:
    """Parse a transcription request into validated WAV recordings."""
    try:
        request = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        raise ValueError("Request body is not JSON") from None
    audio = request.get("audio") if isinstance(request, dict) else None
    if (not isinstance(audio, list) or not 1 <= len(audio) <= MAX_FILES
            or not all(isinstance(item, str) for item in audio)):
        raise ValueError(f"audio must be a list of 1 to {MAX_FILES} base64 strings")
    recordings = []
    for item in audio:
        try:
            data = base64.b64decode(item, validate=True)
        except binascii.Error:
            raise ValueError("Audio item is not valid base64") from None
        wav_duration(data)
        recordings.append(data)
    return recordings


def silent_wav(seconds: float = 1.0, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(rate)
        writer.writeframes(b"\0\0" * int(seconds * rate))
    return buffer.getvalue()


def hypothesis_text(hypothesis) -> str:
    text = getattr(hypothesis, "text", hypothesis)
    return text.strip() if isinstance(text, str) else ""


class ParakeetTranscriber:
    """Hold one NeMo ASR model in memory and transcribe batches of WAV files."""

    def __init__(self, model_name=DEFAULT_MODEL, *, device="cuda", dtype="bfloat16",
                 batch_size=1):
        import torch
        import nemo.collections.asr as nemo_asr

        if dtype not in ("bfloat16", "float32"):
            raise ValueError("dtype must be bfloat16 or float32")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available; pass --device cpu to run on the CPU")
        self.torch = torch
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        started = time.monotonic()
        # Restore and cast on the CPU: restoring onto the GPU holds the float32 checkpoint and
        # the float32 model there at once (about 4.4 GB), more than vLLM and Ollama leave free.
        self.model = nemo_asr.models.ASRModel.from_pretrained(model_name, map_location="cpu")
        self.model.eval()
        self._chunk_subsampling()
        self._disable_cuda_graph_decoding()
        self.dtype = "float32"
        self.cuda_failed = False
        self._hooks = []
        if dtype == "bfloat16" and device == "cuda":
            self._use_bfloat16()
        self.model.to(device)
        try:
            self.transcribe([silent_wav()])
        except Exception:
            if self.dtype == "float32" or self.cuda_failed:
                raise
            # Fall back rather than fail the worker if a module rejects bfloat16.
            log.exception("bfloat16 warmup failed; switching the encoder to float32")
            self._use_float32()
            self.transcribe([silent_wav()])
        self._release_memory()
        self.load_seconds = round(time.monotonic() - started, 2)
        log.info("Loaded %s on %s (%s) in %.1f s", model_name, device, self.dtype, self.load_seconds)

    def _chunk_subsampling(self):
        # The convolutional subsampling of a long recording is the largest activation;
        # chunking it (factor 1 = automatic) lowers the peak without changing the output.
        for owner in (self.model, getattr(self.model, "encoder", None)):
            change = getattr(owner, "change_subsampling_conv_chunking_factor", None)
            if change is not None:
                try:
                    change(subsampling_conv_chunking_factor=1)
                    log.info("Subsampling convolution chunking enabled")
                    return
                except Exception:
                    log.exception("Could not enable subsampling convolution chunking")
                    return
        log.warning("This NeMo version cannot chunk the subsampling convolution")

    def _disable_cuda_graph_decoding(self):
        # CUDA graphs keep raw pointers to the weights; any later change of dtype or device
        # makes a replay read freed memory ("illegal memory access"). Five short files per
        # question do not need the speed-up.
        try:
            from omegaconf import open_dict

            decoding = self.model.cfg.decoding
            with open_dict(decoding):
                decoding.greedy.use_cuda_graph_decoder = False
            self.model.change_decoding_strategy(decoding, verbose=False)
            log.info("CUDA graph decoding disabled")
        except Exception:
            log.exception("Could not disable CUDA graph decoding")

    def _release_memory(self):
        # Return activation memory to the GPU so that Ollama and vLLM keep their headroom.
        if self.device == "cuda":
            self.torch.cuda.empty_cache()

    def _use_bfloat16(self):
        """Run only the encoder, nearly all of the weights, in bfloat16.

        NeMo's decoder and joint network turn autocast off, so a fully bfloat16 model fails
        with a dtype mismatch. Hooks cast the encoder's input to bfloat16 and its output back
        to float32, leaving the preprocessor, decoder and joint network in float32.
        """
        torch = self.torch
        encoder = self.model.encoder

        def cast(value, dtype):
            return value.to(dtype) if torch.is_tensor(value) and value.is_floating_point() else value

        def cast_inputs(module, args, kwargs):
            return (tuple(cast(arg, torch.bfloat16) for arg in args),
                    {key: cast(value, torch.bfloat16) for key, value in kwargs.items()})

        def cast_outputs(module, args, output):
            if isinstance(output, tuple):
                return tuple(cast(item, torch.float32) for item in output)
            return cast(output, torch.float32)

        encoder.to(torch.bfloat16)
        self._hooks = [encoder.register_forward_pre_hook(cast_inputs, with_kwargs=True),
                       encoder.register_forward_hook(cast_outputs)]
        self.dtype = "bfloat16"

    def _use_float32(self):
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        self.model.float()
        self.dtype = "float32"

    def transcribe(self, recordings: list[bytes]) -> list[str]:
        texts = [""] * len(recordings)
        with tempfile.TemporaryDirectory(prefix="parakeet-") as directory:
            paths, positions = [], []
            for index, data in enumerate(recordings):
                if wav_duration(data) <= 0:
                    continue  # An empty recording has no speech to transcribe.
                path = os.path.join(directory, f"{index}.wav")
                with open(path, "wb") as stream:
                    stream.write(data)
                paths.append(path)
                positions.append(index)
            if not paths:
                return texts
            # NeMo loads each path and resamples it to the model's 16 kHz rate.
            if self.cuda_failed:
                raise RuntimeError("The CUDA context failed earlier; restart the worker")
            try:
                with self.torch.inference_mode():
                    result = self.model.transcribe(paths, batch_size=min(self.batch_size, len(paths)),
                                                   verbose=False)
            except Exception as exc:
                # After a CUDA fault every later call fails too; report it until a restart.
                if "CUDA error" in str(exc) or type(exc).__name__ == "AcceleratorError":
                    self.cuda_failed = True
                    log.critical("CUDA context failed; restart the worker")
                raise
            finally:
                if not self.cuda_failed:
                    self._release_memory()
        if isinstance(result, tuple):  # Some NeMo versions return (best, all) hypotheses.
            result = result[0]
        if len(result) != len(paths):
            raise RuntimeError("NeMo returned a different number of transcriptions")
        for index, hypothesis in zip(positions, result):
            texts[index] = hypothesis_text(hypothesis)
        return texts

    def health(self) -> dict:
        if self.cuda_failed:
            return {"status": "cuda_error", "model": self.model_name,
                    "error": "The CUDA context failed; restart the worker"}
        report = {"status": "ok", "model": self.model_name, "device": self.device,
                  "dtype": self.dtype, "batch_size": self.batch_size,
                  "load_seconds": self.load_seconds}
        if self.device == "cuda":
            report["peak_vram_mb"] = round(self.torch.cuda.max_memory_reserved() / 2**20)
        return report


def make_handler(transcriber):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ParakeetWorker/1"

        def _reply(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                report = transcriber.health()
                self._reply(200 if report["status"] == "ok" else 503, report)
            else:
                self._reply(404, {"error": "route_not_found"})

        def do_POST(self):
            if self.path != "/v1/transcribe":
                self._reply(404, {"error": "route_not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", ""))
            except ValueError:
                self._reply(411, {"error": "Content-Length required"})
                return
            if not 0 < length <= MAX_REQUEST_BYTES:
                self._reply(413, {"error": "Request body is empty or too large"})
                return
            try:
                recordings = decode_request(self.rfile.read(length))
                started = time.monotonic()
                texts = transcriber.transcribe(recordings)
            except ValueError as exc:
                self._reply(400, {"error": str(exc)})
                return
            except Exception:
                log.exception("Transcription failed")
                self._reply(500, {"error": "Transcription failed; see the worker log"})
                return
            self._reply(200, {"texts": texts, "seconds": round(time.monotonic() - started, 3)})

        def log_message(self, format, *args):
            log.info("%s %s", self.address_string(), format % args)

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", default=os.getenv("PARAKEET_MODEL", DEFAULT_MODEL))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"),
                        default=os.getenv("PARAKEET_DTYPE", "bfloat16"))
    parser.add_argument("--batch-size", type=int,
                        default=int(os.getenv("PARAKEET_BATCH_SIZE", "1")),
                        help="Files per forward pass; 1 keeps peak memory lowest.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        log.warning("Binding to %s exposes the worker beyond this machine; prefer an SSH tunnel",
                    args.host)
    transcriber = ParakeetTranscriber(args.model, device=args.device, dtype=args.dtype,
                                      batch_size=args.batch_size)
    # A single-threaded server runs one batch at a time on the GPU.
    server = HTTPServer((args.host, args.port), make_handler(transcriber))
    log.info("Serving on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
