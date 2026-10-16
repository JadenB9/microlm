"""The control-surface server: state mutation directly, then the HTTP layer
against a real listening socket (stdlib urllib, no extra dependencies)."""

import http.client
import json
import os
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from server import app
from server.app import BadRequest, ModelState

# ── ModelState ──────────────────────────────────────────────────────────


@pytest.fixture
def state(tiny_paths):
    return ModelState(*tiny_paths)


def test_fresh_state_is_clean(state):
    assert not state.dirty()
    assert state.edits == []
    names = state.tensor_names()
    assert names[:2] == ["tok_emb", "pos_emb"]
    assert names[-2:] == ["lnf_g", "lnf_b"]
    assert set(names) == set(state.params)
    for t in state.tensor_summary():
        assert t["drift"] == 0 and not t["modified"]


def test_heatmap_small_tensor_is_not_downsampled(state):
    h = state.heatmap("tok_emb")
    v, d = state.params["tok_emb"].shape
    assert h["shape"] == [v, d]
    assert not h["downsampled"] and h["rowStep"] == h["colStep"] == 1
    assert len(h["grid"]) == v and len(h["grid"][0]) == d
    assert h["limit"] == pytest.approx(float(np.abs(state.params["tok_emb"]).max()))


def test_heatmap_1d_tensor_becomes_one_row(state):
    h = state.heatmap("lnf_g")
    assert h["shape"] == [1, state.cfg.d_model]
    assert len(h["grid"]) == 1


def test_heatmap_downsamples_by_block_mean(state, monkeypatch):
    monkeypatch.setattr(app, "MAX_CELLS", 4)
    h = state.heatmap("tok_emb")
    rows, cols = state.params["tok_emb"].shape
    assert h["downsampled"]
    assert len(h["grid"]) <= 4 and len(h["grid"][0]) <= 4
    rs, cs = h["rowStep"], h["colStep"]
    block = state.params["tok_emb"][:rs, :cs]
    assert h["grid"][0][0] == pytest.approx(block.mean(), abs=1e-6)


def test_set_scale_zero_and_revert_a_cell(state):
    emb = state.params["tok_emb"]
    assert state.edit("tok_emb", "set", row=2, col=3, value=0.5) == "= 0.5"
    assert emb[2, 3] == 0.5
    assert state.edit("tok_emb", "scale", row=2, col=3, value=-2) == "x -2"
    assert emb[2, 3] == -1.0
    assert state.edit("tok_emb", "zero", row=2, col=3) == "-> 0"
    assert emb[2, 3] == 0.0
    assert state.dirty()
    assert [e["op"] for e in state.edits] == ["set", "scale", "zero"]
    assert state.edits[0]["detail"] == "[2,3] = 0.5"

    state.edit("tok_emb", "reset")
    np.testing.assert_array_equal(emb, state.base_params["tok_emb"])
    assert not state.dirty()


def test_block_edit_clamps_to_the_tensor(state):
    rows, cols = state.params["tok_emb"].shape
    state.edit("tok_emb", "set", row=rows - 1, col=cols - 2, rowSpan=5, colSpan=5, value=7)
    assert (state.params["tok_emb"][rows - 1, cols - 2:] == 7).all()
    assert state.edits[-1]["detail"].endswith("[1x2] = 7")


def test_edit_1d_tensor_through_the_row_view(state):
    state.edit("lnf_g", "set", row=0, col=1, value=3)
    assert state.params["lnf_g"][1] == 3


def test_noise_changes_values_and_stays_finite(state):
    before = state.params["b0.w_fc"].copy()
    state.edit("b0.w_fc", "noise", row=0, col=0, rowSpan=100, colSpan=100, value=0.5)
    after = state.params["b0.w_fc"]
    assert not np.array_equal(before, after)
    assert np.isfinite(after).all()


def test_prune_zeroes_the_smallest_fraction(state):
    w = state.params["b0.w_qkv"]
    assert (w == 0).sum() == 0
    state.edit("b0.w_qkv", "prune", value=0.5)
    assert (w == 0).mean() >= 0.5
    assert state.edits[-1]["detail"] == "prune 50% smallest"


def test_reset_all_restores_weights_controls_and_log(state):
    state.edit("tok_emb", "set", row=0, col=0, value=9)
    state.set_controls({"attnGain": [0.0] * state.cfg.n_layer})
    state.reset_all()
    assert not state.dirty()
    assert state.edits == []
    assert (state.controls.attn_gain == 1).all()


@pytest.mark.parametrize("kw", [
    {"row": -1, "col": 0},
    {"row": 0, "col": -3},
    {"row": 10_000, "col": 0},
    {"row": 0, "col": 0, "rowSpan": 0},
])
def test_edit_rejects_blocks_outside_the_tensor(state, kw):
    with pytest.raises(BadRequest):
        state.edit("tok_emb", "set", value=1.0, **kw)
    assert not state.dirty()


def test_edit_rejects_non_finite_values(state):
    for bad in (float("nan"), float("inf"), "1e400"):
        with pytest.raises(BadRequest):
            state.edit("tok_emb", "set", row=0, col=0, value=bad)
    assert not state.dirty()


def test_edit_that_overflows_is_rolled_back(state):
    state.edit("tok_emb", "scale", row=0, col=0, value=1e300)
    with pytest.raises(BadRequest, match="non-finite"):
        state.edit("tok_emb", "scale", row=0, col=0, value=1e300)
    assert np.isfinite(state.params["tok_emb"]).all()
    assert len(state.edits) == 1


def test_unknown_op_is_rejected(state):
    with pytest.raises(BadRequest):
        state.edit("tok_emb", "explode", row=0, col=0)


def test_set_controls_accepts_flat_or_nested_head_gain(state):
    n_l, n_h = state.cfg.n_layer, state.cfg.n_head
    state.set_controls({"headGain": [0.5] * (n_l * n_h)})
    assert state.controls.head_gain.shape == (n_l, n_h)
    state.set_controls({"headGain": [[2.0] * n_h] * n_l, "mlpGain": [0.0] * n_l})
    assert (state.controls.head_gain == 2).all()
    assert (state.controls.mlp_gain == 0).all()


@pytest.mark.parametrize("payload", [
    {"headGain": [1, 2, 3]},
    {"attnGain": "abc"},
    {"attnGain": [1, "x"]},
    {"mlpGain": [[1, 1], [1, 1]]},    # four values for a two-layer model
    {"attnGain": [1e400, 1]},         # inf after json.loads
    {"attnGain": [1, 1], "mlpGain": [1]},
])
def test_set_controls_rejects_bad_shapes_without_partial_update(state, payload):
    payload.setdefault("attnGain", [1.0] * state.cfg.n_layer)
    before = state.controls.attn_gain.copy()
    with pytest.raises(BadRequest):
        state.set_controls(payload)
    np.testing.assert_array_equal(state.controls.attn_gain, before)


# ── HTTP layer ──────────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def live(tiny_paths):
    """A real server on a random port, serving the tiny model."""
    app.STATE = ModelState(*tiny_paths)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def call(base, path, body=None, raw=None, headers=None, method=None):
    """Return (status, parsed body) for a GET or JSON POST."""
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(base + path, data=data,
                                 method=method or ("POST" if data is not None else "GET"))
    if data is not None:
        req.add_header("Content-Type", "application/json")
    for k, v in (headers or {}).items():
        req.add_header(k, v)
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.status, _decode(r)
    except urllib.error.HTTPError as e:
        return e.code, _decode(e)


def _decode(resp):
    body = resp.read()
    if resp.headers.get_content_type() == "application/json":
        return json.loads(body)
    return body


@pytest.fixture(autouse=True)
def clean_state():
    yield
    if app.STATE is not None:
        with app.STATE.lock:
            app.STATE.reset_all()


def test_state_endpoint(live):
    code, st = call(live, "/api/state")
    assert code == 200
    assert st["config"]["nLayer"] == 2 and st["config"]["nHead"] == 2
    assert st["paramCount"] == sum(v.size for v in app.STATE.params.values())
    assert [t["name"] for t in st["tensors"]] == app.STATE.tensor_names()
    assert st["controls"]["headGain"] == [[1.0, 1.0], [1.0, 1.0]]
    assert st["dirty"] is False


def test_tensor_endpoint(live):
    code, h = call(live, "/api/tensor?name=pos_emb")
    assert code == 200 and h["name"] == "pos_emb"
    assert call(live, "/api/tensor?name=nope")[0] == 404
    assert call(live, "/api/tensor")[0] == 404


def test_chat_round_trip(live):
    code, res = call(live, "/api/chat", {
        "history": [{"role": "user", "text": "hello there"}],
        "sampling": {"maxTokens": 6, "seed": 1, "temperature": 0.9},
    })
    assert code == 200
    assert isinstance(res["reply"], str)
    assert len(res["tokens"]) == len(res["tokenIds"]) <= 6
    assert res["promptLength"] == 5            # <user> hello there <end> <bot>
    assert len(res["attention"]) == 2          # one map per layer
    assert len(res["context"]) == 5
    assert res["topTokens"] and 0 < res["topTokens"][0]["prob"] <= 1

    again = call(live, "/api/chat", {
        "history": [{"role": "user", "text": "hello there"}],
        "sampling": {"maxTokens": 6, "seed": 1, "temperature": 0.9},
    })[1]
    assert again["tokenIds"] == res["tokenIds"]


def test_chat_caps_max_tokens(live):
    code, res = call(live, "/api/chat", {
        "history": [{"role": "user", "text": "hi"}],
        "sampling": {"maxTokens": 10_000_000, "temperature": 2.0, "topP": 1.0},
    })
    assert code == 200
    assert len(res["tokens"]) <= app.MAX_NEW_TOKENS


@pytest.mark.parametrize("payload", [
    {"history": "hello"},
    {"history": [{"role": "user", "text": 5}]},
    {"history": [], "sampling": "fast"},
    {"history": [], "sampling": {"temperature": "warm"}},
    {"history": [], "sampling": {"temperature": 1e400}},
    {"history": [], "sampling": {"seed": "abc"}},
    {"history": [], "sampling": {"topK": 1e400}},
])
def test_chat_rejects_malformed_input_with_400(live, payload):
    code, res = call(live, "/api/chat", payload)
    assert code == 400
    assert "error" in res


def test_probe_endpoint(live):
    code, res = call(live, "/api/probe", {"text": "how are"})
    assert code == 200
    assert res["entropy"] >= 0
    assert len(res["topTokens"]) <= 16
    assert len(res["attention"]) == 2
    assert res["context"] == ["how", "are"]
    assert call(live, "/api/probe", {"text": ["x"]})[0] == 400
    # empty text falls back to a single <user> token rather than an empty forward pass
    assert call(live, "/api/probe", {"text": ""})[1]["context"] == ["<user>"]


def test_edit_then_reset_over_http(live):
    code, res = call(live, "/api/edit",
                     {"name": "tok_emb", "op": "set", "row": 1, "col": 1, "value": 0.25})
    assert code == 200 and res["ok"] and res["dirty"]
    assert res["summary"]["name"] == "tok_emb" and res["summary"]["modified"]
    assert app.STATE.params["tok_emb"][1, 1] == 0.25

    st = call(live, "/api/state")[1]
    assert st["dirty"] and st["edits"][-1]["tensor"] == "tok_emb"
    heat = call(live, "/api/tensor?name=tok_emb")[1]
    assert heat["grid"][1][1] == 0.25

    assert call(live, "/api/reset", {})[0] == 200
    assert call(live, "/api/state")[1]["dirty"] is False


def test_edit_unknown_tensor_and_bad_values(live):
    assert call(live, "/api/edit", {"name": "nope", "op": "set", "value": 1})[0] == 404
    code, res = call(live, "/api/edit", {"name": "tok_emb", "op": "set", "row": -1, "value": 1})
    assert code == 400 and "outside" in res["error"]
    code, res = call(live, "/api/edit", {"name": "tok_emb", "op": "set"})
    assert code == 400 and "value" in res["error"]
    code, res = call(live, "/api/edit", {"name": "tok_emb", "op": "set", "value": "big"})
    assert code == 400
    assert call(live, "/api/state")[1]["dirty"] is False


def test_nan_in_body_is_refused_and_server_survives(live):
    raw = b'{"name": "tok_emb", "op": "set", "row": 0, "col": 0, "value": NaN}'
    code, res = call(live, "/api/edit", raw=raw)
    assert code == 400 and "NaN" in res["error"]
    raw = b'{"name": "tok_emb", "op": "scale", "row": 0, "col": 0, "value": -Infinity}'
    assert call(live, "/api/edit", raw=raw)[0] == 400
    raw = b'{"name": "tok_emb", "op": "set", "row": 0, "col": 0, "value": 1e400}'
    assert call(live, "/api/edit", raw=raw)[0] == 400
    assert np.isfinite(app.STATE.params["tok_emb"]).all()
    # and sampling still works afterwards
    assert call(live, "/api/chat", {"history": [{"role": "user", "text": "hi"}],
                                    "sampling": {"maxTokens": 2}})[0] == 200


def test_non_object_bodies_are_400(live):
    assert call(live, "/api/edit", raw=b"[1, 2, 3]")[0] == 400
    assert call(live, "/api/edit", raw=b'"tok_emb"')[0] == 400
    assert call(live, "/api/edit", raw=b"{not json")[0] == 400
    assert call(live, "/api/edit", raw=b"\xff\xfe")[0] == 400


def test_controls_endpoint_validates_shape(live):
    code, _ = call(live, "/api/controls", {"headGain": [[0, 1], [1, 0.5]], "attnGain": [1, 0.5]})
    assert code == 200
    st = call(live, "/api/state")[1]
    assert st["controls"]["headGain"] == [[0.0, 1.0], [1.0, 0.5]]
    assert st["controls"]["attnGain"] == [1.0, 0.5]

    code, res = call(live, "/api/controls", {"headGain": [1, 2, 3]})
    assert code == 400 and "headGain" in res["error"]
    assert call(live, "/api/controls", {"mlpGain": [1e400, 1]})[0] == 400
    assert call(live, "/api/state")[1]["controls"]["headGain"] == [[0.0, 1.0], [1.0, 0.5]]


def test_extreme_gain_fails_cleanly_instead_of_dropping_the_connection(live):
    assert call(live, "/api/controls", {"mlpGain": [1e300, 1e300]})[0] == 200
    code, res = call(live, "/api/chat", {"history": [{"role": "user", "text": "hi"}]})
    assert code in (200, 500)
    if code == 500:
        assert "model run failed" in res["error"]


def test_wrong_content_type_is_415(live):
    req = urllib.request.Request(live + "/api/reset", data=b"{}", method="POST")
    req.add_header("Content-Type", "text/plain")
    with pytest.raises(urllib.error.HTTPError) as exc:
        urllib.request.urlopen(req, timeout=10)
    assert exc.value.code == 415
    # charset parameter on the right type is fine
    req = urllib.request.Request(live + "/api/reset", data=b"{}", method="POST")
    req.add_header("Content-Type", "application/json; charset=utf-8")
    assert urllib.request.urlopen(req, timeout=10).status == 200


def test_cross_origin_post_is_refused(live):
    host = live.removeprefix("http://")
    code, res = call(live, "/api/reset", {}, headers={"Origin": "https://evil.example"})
    assert code == 403 and "cross-origin" in res["error"]
    assert call(live, "/api/reset", {}, headers={"Origin": "null"})[0] == 403
    assert call(live, "/api/reset", {}, headers={"Origin": "http://127.0.0.1:1"})[0] == 403
    assert call(live, "/api/reset", {}, headers={"Origin": f"http://{host}"})[0] == 200
    assert call(live, "/api/reset", {}, headers={"Origin": f"HTTP://{host.upper()}"})[0] == 200


def test_oversized_body_is_413_without_reading_it(live):
    host, port = live.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=10)
    conn.putrequest("POST", "/api/reset")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", str(app.MAX_BODY + 1))
    conn.endheaders()
    resp = conn.getresponse()
    assert resp.status == 413
    assert json.loads(resp.read())["error"] == "body too large"
    conn.close()


def test_bad_content_length_is_400(live):
    host, port = live.removeprefix("http://").split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=10)
    conn.putrequest("POST", "/api/reset")
    conn.putheader("Content-Type", "application/json")
    conn.putheader("Content-Length", "lots")
    conn.endheaders()
    assert conn.getresponse().status == 400
    conn.close()


def test_unknown_post_route_is_404(live):
    assert call(live, "/api/nope", {})[0] == 404


def test_static_files_are_served(live):
    code, body = call(live, "/")
    assert code == 200 and b"<title>microlm" in body
    code, body = call(live, "/app.css")
    assert code == 200 and b"--bg" in body
    assert call(live, "/app.js")[0] == 200
    assert call(live, "/missing.txt")[0] == 404
    assert call(live, "/")[0] == 200


def test_path_traversal_is_404(live):
    host, port = live.removeprefix("http://").split(":")
    for path in ("/../README.md", "/../../etc/passwd", "/%2e%2e/README.md", "/static/../app.py"):
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        conn.request("GET", path)
        assert conn.getresponse().status == 404, path
        conn.close()


def test_static_guard_follows_symlinks_correctly(live, tmp_path, monkeypatch):
    real = tmp_path / "static"
    real.mkdir()
    (real / "index.html").write_text("<title>ok</title>")
    (tmp_path / "secret.txt").write_text("nope")
    os.symlink(tmp_path / "secret.txt", real / "leak.txt")
    alias = tmp_path / "alias"
    os.symlink(real, alias, target_is_directory=True)

    # A checkout reached through a symlink used to 404 everything.
    monkeypatch.setattr(app, "STATIC", str(alias))
    code, body = call(live, "/index.html")
    assert code == 200 and body == b"<title>ok</title>"
    # ...but a symlink that points outside the static dir is still refused.
    assert call(live, "/leak.txt")[0] == 404
    # and the directory itself, or a sibling with the same prefix, is not a file
    (tmp_path / "static-evil").mkdir()
    (tmp_path / "static-evil" / "x.txt").write_text("x")
    assert call(live, "/../static-evil/x.txt")[0] == 404
