import argparse
import json
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import Empty, Queue
from threading import Event, Thread
from pathlib import Path

from nanovllm import LLM, SamplingParams


class InferenceLoop:
    def __init__(self, engine):
        self.engine = engine
        self.pending = Queue()
        self.failed = Event()

    def submit(self, token_ids, params, stream):
        events = Queue()
        self.pending.put((token_ids, params, stream, events))
        return events

    def run(self):
        active = {}

        def admit(job):
            token_ids, params, stream, events = job
            if self.failed.is_set():
                events.put(("error", {"error": "engine needs restart"}))
                return
            try:
                self.engine.add_request(token_ids, params)
            except ValueError as exc:
                events.put(("invalid", {"error": str(exc)}))
                return
            seq = self.engine.scheduler.waiting[-1]
            active[seq.seq_id] = (seq, stream, events)

        while True:
            if not active:
                admit(self.pending.get())
            # Bound admission per iteration so queued HTTP work cannot delay Decode indefinitely.
            for _ in range(8):
                try:
                    job = self.pending.get_nowait()
                except Empty:
                    break
                admit(job)
            if not active:
                continue

            before = {seq_id: seq.num_completion_tokens
                      for seq_id, (seq, _, _) in active.items()}
            try:
                _, decode, prefill = self.engine.step_mixed()
                if decode and prefill:
                    print(f"MIXED | Decode {decode} | Prefill {prefill}", flush=True)
                for seq_id, (seq, stream, events) in list(active.items()):
                    count = seq.num_completion_tokens
                    if count > before[seq_id] and (stream or seq.is_finished):
                        text = self.engine.tokenizer.decode(
                            seq.completion_token_ids, skip_special_tokens=True,
                        )
                        kind = "snapshot" if stream else "result"
                        events.put((kind, {"text": text, "output_tokens": count}))
                    if seq.is_finished:
                        if stream:
                            events.put(("done", {"output_tokens": count}))
                        del active[seq_id]
            except Exception:
                traceback.print_exc()
                self.failed.set()
                for _, _, events in active.values():
                    events.put(("error", {"error": "generation failed; check server terminal"}))
                active.clear()


def make_handler(engine, max_model_len, inference):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path != "/health":
                self.reply(404, {"error": "unknown route"})
                return
            ready = not inference.failed.is_set()
            self.reply(200 if ready else 503, {"ready": ready})

        def stream_events(self, events):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            try:
                while True:
                    kind, payload = events.get()
                    data = json.dumps(payload, ensure_ascii=False)
                    self.wfile.write(f"event: {kind}\ndata: {data}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    if kind in ("done", "error", "invalid"):
                        return
            except OSError:
                # The inference loop can finish and release the request's pages.
                return

        def do_POST(self):
            if self.path != "/generate":
                self.reply(404, {"error": "unknown route"})
                return
            if inference.failed.is_set():
                self.reply(503, {"error": "engine needs restart"})
                return

            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 64 * 1024:
                    raise ValueError("request body must be between 1 byte and 64 KiB")
                data = json.loads(self.rfile.read(size))
                if not isinstance(data, dict):
                    raise ValueError("request body must be a JSON object")
                prompt = data.get("prompt")
                max_tokens = data.get("max_tokens", 64)
                stream = data.get("stream", False)
                if type(stream) is not bool:
                    raise ValueError("stream must be a boolean")
                if not isinstance(prompt, str) or not prompt.strip():
                    raise ValueError("prompt must be a non-empty string")
                if type(max_tokens) is not int or not 1 <= max_tokens <= 128:
                    raise ValueError("max_tokens must be an integer from 1 to 128")

                token_ids = engine.tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                if len(token_ids) + max_tokens > max_model_len:
                    raise ValueError("prompt plus max_tokens exceeds the context limit")
            except (ValueError, UnicodeError) as exc:
                self.reply(400, {"error": str(exc)})
                return

            params = SamplingParams(max_tokens=max_tokens, temperature=0.3)
            events = inference.submit(token_ids, params, stream)
            if stream:
                self.stream_events(events)
            else:
                kind, payload = events.get()
                status = {"result": 200, "invalid": 400, "error": 500}[kind]
                self.reply(status, payload)

    return Handler


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--kv-dtype", choices=["bf16", "fp8_e4m3"], default="fp8_e4m3")
    parser.add_argument("--reserve-decode-pages", action="store_true")
    args = parser.parse_args()

    max_model_len = 2304
    engine = LLM(
        str(Path.home() / "huggingface" / "Qwen3-0.6B"),
        tensor_parallel_size=1, enforce_eager=False,
        max_model_len=max_model_len, max_num_batched_tokens=2048, max_num_seqs=8,
        gpu_memory_utilization=0.65, kv_cache_budget_mib=1024,
        mixed_scheduling=True, mixed_prefill_token_limit=1024,
        decode_backend="triton_paged", kv_cache_dtype=args.kv_dtype,
        reserve_decode_pages=args.reserve_decode_pages,
    )
    original_preempt = engine.scheduler.preempt

    def log_preempt(seq):
        print(f"PREEMPT | seq_id={seq.seq_id}", flush=True)
        original_preempt(seq)

    engine.scheduler.preempt = log_preempt
    print(f"Decode 页预留: {args.reserve_decode_pages}", flush=True)
    inference = InferenceLoop(engine)
    handler = make_handler(engine, max_model_len, inference)
    with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
        server_thread = Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        print(f"Ready at http://127.0.0.1:{args.port}", flush=True)
        try:
            inference.run()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server_thread.join()


if __name__ == "__main__":
    main()
