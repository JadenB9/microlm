"""Local control surface for the model.

Standard library only - no web framework. Holds two copies of the weights: the
pristine checkpoint and a live working copy the UI is free to mutate. Every
edit hits the live copy, so "revert" is always one click away.

Run: python -m server.app   then open http://127.0.0.1:8000
"""

import argparse
import json
import math
import mimetypes
import os
import posixpath
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

import numpy as np

from microlm.model import Controls, block_key, forward, load, param_count
from microlm.sample import generate, next_token_distribution
from microlm.tokenizer import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
STATIC = os.path.join(HERE, "static")
CKPT = os.path.join(ROOT, "checkpoints", "model.npz")
TOKENIZER = os.path.join(ROOT, "checkpoints", "tokenizer.json")

MAX_CELLS = 160          # heatmaps are downsampled to at most this per side
MAX_BODY = 4 * 1024 * 1024
MAX_NEW_TOKENS = 256     # the UI slider stops at 64; this is the hard ceiling


class HttpError(Exception):
    """Becomes a JSON error response instead of a dropped connection."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class BadRequest(HttpError):
    def __init__(self, message):
        super().__init__(400, message)


def _finite(x, what="value"):
    """float() with the NaN/inf escape hatches closed.

    json.loads happily turns 1e400 into inf, and one inf weight turns the next
    forward pass into NaN soup, so every number that reaches the model goes
    through here.
    """
    v = float(x)
    if not math.isfinite(v):
        raise BadRequest(f"{what} must be a finite number")
    return v


class ModelState:
    """Everything the server mutates, behind one lock."""

    def __init__(self, ckpt_path, tokenizer_path):
        self.lock = threading.Lock()
        self.base_params, self.cfg = load(ckpt_path)
        self.params = {k: v.copy() for k, v in self.base_params.items()}
        self.tok = Tokenizer.load(tokenizer_path)
        self.controls = Controls.neutral(self.cfg)
        self.edits = []

    # --- introspection -------------------------------------------------
    def tensor_names(self):
        order = ["tok_emb", "pos_emb"]
        for i in range(self.cfg.n_layer):
            order += [block_key(i, n) for n in
                      ("ln1_g", "ln1_b", "w_qkv", "b_qkv", "w_proj", "b_proj",
                       "ln2_g", "ln2_b", "w_fc", "b_fc", "w_out", "b_out")]
        order += ["lnf_g", "lnf_b"]
        return [n for n in order if n in self.params]

    def tensor_summary(self):
        out = []
        for name in self.tensor_names():
            live = self.params[name]
            base = self.base_params[name]
            drift = float(np.abs(live - base).max())
            out.append({
                "name": name,
                "shape": list(live.shape),
                "size": int(live.size),
                "mean": float(live.mean()),
                "std": float(live.std()),
                "min": float(live.min()),
                "max": float(live.max()),
                "drift": drift,
                "modified": drift > 0,
            })
        return out

    def heatmap(self, name):
        """Downsample a tensor to a grid the browser can draw."""
        arr = np.atleast_2d(self.params[name])
        rows, cols = arr.shape

        row_step = max(1, int(np.ceil(rows / MAX_CELLS)))
        col_step = max(1, int(np.ceil(cols / MAX_CELLS)))

        if row_step > 1 or col_step > 1:
            pad_r = (-rows) % row_step
            pad_c = (-cols) % col_step
            padded = np.pad(arr, ((0, pad_r), (0, pad_c)), constant_values=np.nan)
            grid = np.nanmean(
                padded.reshape(padded.shape[0] // row_step, row_step,
                               padded.shape[1] // col_step, col_step),
                axis=(1, 3),
            )
        else:
            grid = arr

        limit = float(np.abs(arr).max()) or 1.0
        return {
            "name": name,
            "shape": [rows, cols],
            "grid": np.nan_to_num(grid).round(6).tolist(),
            "rowStep": row_step,
            "colStep": col_step,
            "limit": limit,
            "downsampled": row_step > 1 or col_step > 1,
        }

    # --- mutation ------------------------------------------------------
    def edit(self, name, op, **kw):
        arr = self.params[name]
        view = arr.reshape(1, -1) if arr.ndim == 1 else arr
        rows, cols = view.shape

        r0 = int(kw.get("row", 0))
        c0 = int(kw.get("col", 0))
        r1 = r0 + int(kw.get("rowSpan", 1))
        c1 = c0 + int(kw.get("colSpan", 1))
        # A negative index would silently wrap around to the far end of the
        # tensor, so the block has to start inside it.
        if not (0 <= r0 < rows and 0 <= c0 < cols and r1 > r0 and c1 > c0):
            raise BadRequest("row/col block is outside the tensor")
        r1, c1 = min(rows, r1), min(cols, c1)
        target = (slice(r0, r1), slice(c0, c1))
        before = view[target].copy()

        if op == "set":
            value = _finite(kw["value"])
            view[target] = value
            detail = f"= {value:.4g}"
        elif op == "scale":
            value = _finite(kw["value"])
            with np.errstate(over="ignore"):   # overflow is caught below
                view[target] *= value
            detail = f"x {value:.4g}"
        elif op == "zero":
            view[target] = 0.0
            detail = "-> 0"
        elif op == "noise":
            amount = _finite(kw["value"])
            sigma = amount * (float(arr.std()) or 1.0)
            rng = np.random.default_rng()
            block = view[target]
            view[target] = block + rng.normal(0, sigma, block.shape)
            detail = f"+ noise {amount:.3g}s"
        elif op == "prune":
            frac = _finite(kw["value"])
            flat = np.abs(arr).reshape(-1)
            if 0 < frac < 1 and flat.size:
                cut = np.quantile(flat, frac)
                arr[np.abs(arr) <= cut] = 0.0
            detail = f"prune {frac:.0%} smallest"
            self.edits.append({"tensor": name, "op": op, "detail": detail})
            return detail
        elif op == "reset":
            arr[...] = self.base_params[name]
            detail = "reset to checkpoint"
            self.edits.append({"tensor": name, "op": op, "detail": detail})
            return detail
        else:
            raise BadRequest(f"unknown op {op}")

        # Scaling by 1e300 overflows to inf and sampling falls over on the next
        # request. Refuse the edit instead and put the block back.
        if not np.isfinite(view[target]).all():
            view[target] = before
            raise BadRequest("edit would make weights non-finite")

        span = "" if (r1 - r0 == 1 and c1 - c0 == 1) else f" [{r1-r0}x{c1-c0}]"
        self.edits.append({
            "tensor": name, "op": op,
            "detail": f"[{r0},{c0}]{span} {detail}",
        })
        return detail

    def set_controls(self, payload):
        """Replace any of the three gain arrays; shapes must match the model."""
        cfg = self.cfg
        shapes = {
            "headGain": (cfg.n_layer, cfg.n_head),
            "attnGain": (cfg.n_layer,),
            "mlpGain": (cfg.n_layer,),
        }
        new = {}
        for key, shape in shapes.items():
            if key not in payload:
                continue
            try:
                arr = np.asarray(payload[key], dtype=float)
            except (TypeError, ValueError):
                raise BadRequest(f"{key} must be a list of numbers") from None
            if arr.size != math.prod(shape):
                raise BadRequest(f"{key} needs {math.prod(shape)} values")
            if not np.isfinite(arr).all():
                raise BadRequest(f"{key} must be finite")
            new[key] = arr.reshape(shape)
        # Only commit once everything validated, so a bad request can't leave
        # the controls half-updated.
        if "headGain" in new:
            self.controls.head_gain = new["headGain"]
        if "attnGain" in new:
            self.controls.attn_gain = new["attnGain"]
        if "mlpGain" in new:
            self.controls.mlp_gain = new["mlpGain"]

    def reset_all(self):
        for k, v in self.base_params.items():
            self.params[k][...] = v
        self.controls = Controls.neutral(self.cfg)
        self.edits = []

    def dirty(self):
        return any(
            not np.array_equal(self.params[k], self.base_params[k])
            for k in self.params
        )


STATE = None


def build_prompt_ids(state, history):
    ids = []
    for turn in history:
        marker = state.tok.user_id if turn.get("role") == "user" else state.tok.bot_id
        ids.extend([marker] + state.tok.encode(turn.get("text", "")) + [state.tok.end_id])
    ids.append(state.tok.bot_id)
    return ids


def top_tokens(state, probs, logits, n=12):
    idx = np.argsort(probs)[::-1][:n]
    return [
        {
            "token": state.tok.vocab[int(i)],
            "id": int(i),
            "prob": float(probs[int(i)]),
            "logit": float(logits[int(i)]),
        }
        for i in idx if probs[int(i)] > 0
    ]


def read_sampling(payload, temperature, top_p, repetition_penalty):
    """Pull the decoding knobs out of a request. Anything odd is a 400."""
    s = payload.get("sampling", {})
    if not isinstance(s, dict):
        raise BadRequest("sampling must be an object")
    kwargs = {
        "temperature": _finite(s.get("temperature", temperature), "temperature"),
        "top_k": int(s.get("topK", 0)),
        "top_p": _finite(s.get("topP", top_p), "topP"),
        "repetition_penalty": _finite(
            s.get("repetitionPenalty", repetition_penalty), "repetitionPenalty"),
    }
    return s, kwargs


def handle_chat(state, payload):
    history = payload.get("history", [])
    if not isinstance(history, list) or not all(
        isinstance(t, dict) and isinstance(t.get("text", ""), str) for t in history
    ):
        raise BadRequest("history must be a list of {role, text} objects")
    s, kwargs = read_sampling(payload, temperature=0.8, top_p=0.95, repetition_penalty=1.1)
    seed = s.get("seed")
    rng = np.random.default_rng(int(seed)) if seed not in (None, "") else np.random.default_rng()
    max_new = max(1, min(int(s.get("maxTokens", 32)), MAX_NEW_TOKENS))

    with state.lock:
        ids = build_prompt_ids(state, history)
        try:
            produced = generate(
                state.params, state.cfg, state.tok, ids,
                max_new_tokens=max_new, controls=state.controls, rng=rng, **kwargs,
            )
            # Re-run once on the prompt to report the first-step distribution
            # and attention, so the UI shows what drove the reply.
            probs, raw, attn = next_token_distribution(
                state.params, state.cfg, ids, controls=state.controls,
                capture_attn=True, **kwargs,
            )
        except (ValueError, FloatingPointError) as exc:
            # Gains of 1e6 and the like get past validation (they are finite)
            # but still blow the forward pass up. Say so instead of hanging up.
            raise HttpError(500, f"model run failed: {exc}") from exc
        reply = state.tok.decode(produced)
        window = ids[-state.cfg.block_size:]
        attn_last = [layer[0, :, -1, :].round(5).tolist() for layer in attn]
        context = [state.tok.vocab[i] for i in window]

    return {
        "reply": reply,
        "tokens": [state.tok.vocab[i] for i in produced],
        "tokenIds": produced,
        "topTokens": top_tokens(state, probs, raw),
        "attention": attn_last,
        "context": context,
        "promptLength": len(ids),
    }


def handle_probe(state, payload):
    """Run raw text through the model and report next-token stats + attention."""
    text = payload.get("text", "")
    if not isinstance(text, str):
        raise BadRequest("text must be a string")
    _, kwargs = read_sampling(payload, temperature=1.0, top_p=1.0, repetition_penalty=1.0)
    with state.lock:
        ids = state.tok.encode(text) or [state.tok.user_id]
        try:
            probs, raw, attn = next_token_distribution(
                state.params, state.cfg, ids, controls=state.controls,
                capture_attn=True, **kwargs,
            )
        except (ValueError, FloatingPointError) as exc:
            raise HttpError(500, f"model run failed: {exc}") from exc
        window = ids[-state.cfg.block_size:]
        return {
            "topTokens": top_tokens(state, probs, raw, n=16),
            "attention": [layer[0].round(5).tolist() for layer in attn],
            "context": [state.tok.vocab[i] for i in window],
            "entropy": float(-(probs[probs > 0] * np.log(probs[probs > 0])).sum()),
        }


def handle_perplexity(state):
    """Quick health metric so weight edits have a visible cost."""
    from microlm.corpus import encode_stream, get_batch, load_conversations
    from microlm.ops import cross_entropy

    path = os.path.join(ROOT, "data", "chitchat.jsonl")
    if not os.path.exists(path):
        return {"available": False}

    with state.lock:
        convs = load_conversations(path)[:400]
        stream = encode_stream(convs, state.tok)
        rng = np.random.default_rng(0)
        losses = []
        for _ in range(6):
            x, y = get_batch(stream, 16, state.cfg.block_size, rng)
            logits, _ = forward(state.params, x, state.cfg, controls=state.controls)
            loss, _ = cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            losses.append(loss)
        mean = float(np.mean(losses))
    return {"available": True, "loss": mean, "perplexity": float(np.exp(mean))}


def _no_constants(name):
    # json.loads would otherwise accept NaN / Infinity, which are not JSON and
    # would walk straight into the weights.
    raise BadRequest(f"{name} is not valid JSON")


class Handler(BaseHTTPRequestHandler):
    server_version = "microlm"

    def log_message(self, fmt, *args):
        pass  # keep the console clean for training output

    def _send(self, code, body, content_type="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _check_origin(self):
        """Refuse POSTs from other sites.

        Browsers attach an Origin header to every POST, and a page on any
        website can fire one at a local port. Same origin only; requests
        without the header (curl, scripts) are fine.
        """
        origin = self.headers.get("Origin")
        if origin is None:
            return
        host = self.headers.get("Host", "")
        if urlparse(origin).netloc.lower() != host.lower():
            raise HttpError(403, "cross-origin request refused")

    def _read_json(self):
        ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise HttpError(415, "send application/json")
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise BadRequest("bad Content-Length") from None
        if length > MAX_BODY:
            self.close_connection = True
            raise HttpError(413, "body too large")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            body = json.loads(raw, parse_constant=_no_constants)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise BadRequest("bad json") from None
        if not isinstance(body, dict):
            raise BadRequest("expected a JSON object")
        return body

    def do_GET(self):
        url = urlparse(self.path)
        path = url.path
        state = STATE

        if path == "/api/state":
            with state.lock:
                return self._send(200, {
                    "config": {
                        "nLayer": state.cfg.n_layer, "nHead": state.cfg.n_head,
                        "dModel": state.cfg.d_model, "blockSize": state.cfg.block_size,
                        "vocabSize": state.cfg.vocab_size,
                        "headDim": state.cfg.head_dim,
                    },
                    "paramCount": param_count(state.params),
                    "tensors": state.tensor_summary(),
                    "controls": {
                        "headGain": state.controls.head_gain.tolist(),
                        "attnGain": state.controls.attn_gain.tolist(),
                        "mlpGain": state.controls.mlp_gain.tolist(),
                    },
                    "dirty": state.dirty(),
                    "edits": state.edits[-40:],
                })

        if path == "/api/tensor":
            name = (parse_qs(url.query).get("name") or [""])[0]
            with state.lock:
                if name not in state.params:
                    return self._send(404, {"error": "unknown tensor"})
                return self._send(200, state.heatmap(name))

        if path == "/api/perplexity":
            return self._send(200, handle_perplexity(state))

        return self._serve_static(path)

    def do_POST(self):
        path = urlparse(self.path).path
        state = STATE
        try:
            self._check_origin()
            payload = self._read_json()
            return self._dispatch_post(path, state, payload)
        except HttpError as exc:
            return self._send(exc.code, {"error": str(exc)})
        except (ValueError, TypeError, KeyError, OverflowError) as exc:
            # Wrong types, missing fields, ints that don't fit: the client's fault.
            return self._send(400, {"error": f"bad request: {exc}"})

    def _dispatch_post(self, path, state, payload):
        if path == "/api/chat":
            return self._send(200, handle_chat(state, payload))

        if path == "/api/probe":
            return self._send(200, handle_probe(state, payload))

        if path == "/api/edit":
            name = payload.get("name")
            with state.lock:
                if name not in state.params:
                    return self._send(404, {"error": "unknown tensor"})
                # `name` and `op` are positional here - keep them out of kwargs.
                kw = {k: v for k, v in payload.items() if k not in ("name", "op")}
                detail = state.edit(name, payload.get("op", "set"), **kw)
                return self._send(200, {
                    "ok": True, "detail": detail,
                    "summary": next(t for t in state.tensor_summary() if t["name"] == name),
                    "dirty": state.dirty(),
                })

        if path == "/api/controls":
            with state.lock:
                state.set_controls(payload)
            return self._send(200, {"ok": True})

        if path == "/api/reset":
            with state.lock:
                state.reset_all()
            return self._send(200, {"ok": True})

        return self._send(404, {"error": "not found"})

    def _serve_static(self, path):
        if path in ("/", ""):
            path = "/index.html"
        # Resolve symlinks on both sides and insist the file sits inside the
        # static directory. A bare prefix check would wave /static-evil/
        # through, and comparing a normpath against a realpath 404'd every
        # checkout that lives behind a symlink.
        root = os.path.realpath(STATIC)
        rel = posixpath.normpath(unquote(path)).lstrip("/")
        full = os.path.realpath(os.path.join(root, rel))
        if not full.startswith(root + os.sep) or not os.path.isfile(full):
            return self._send(404, "not found", "text/plain")

        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        with open(full, "rb") as f:
            return self._send(200, f.read(), ctype)


def main():
    global STATE
    ap = argparse.ArgumentParser(description="microlm control surface")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--checkpoint", default=CKPT)
    ap.add_argument("--tokenizer", default=TOKENIZER)
    args = ap.parse_args()

    if not os.path.exists(args.checkpoint):
        raise SystemExit(
            f"no checkpoint at {args.checkpoint}\n"
            "train one first:  python data/build_corpus.py && python -m microlm.train"
        )

    STATE = ModelState(args.checkpoint, args.tokenizer)
    print(f"microlm  {param_count(STATE.params):,} params  "
          f"{STATE.cfg.n_layer}L x {STATE.cfg.n_head}H x d{STATE.cfg.d_model}")
    print(f"listening on http://{args.host}:{args.port}")

    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
