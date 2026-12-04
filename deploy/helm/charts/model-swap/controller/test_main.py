"""main.py's pure helpers: what the frontends list for a slot, the pinned completion check, and the extra prefill's
pods. No cluster: probes and HTTP are stubbed. Run: uv run --with pytest --with kubernetes pytest controller/"""
import os
import re

import pytest

pytest.importorskip("kubernetes")
os.environ.setdefault("WATCH_NAMESPACE", "ns")

import main  # noqa: E402

SLOT = "lab-sw-f2"
NSP = f"ns-{SLOT}-abcd1234"      # the slot's runtime namespace: <k8s ns>-<slot>-<worker hash>


def view(ip, prefills, decode="d1", routed=("d1",)):
    inst = {NSP: {"prefill": set(prefills), "backend": {decode}}} if prefills else {}
    return {"ip": ip, "instances": inst, "routed": set(routed)}


def stub_probes(monkeypatch, known):
    """A frontend answers a pinned probe only when it knows the pinned prefill (as the real one: unknown -> fails)."""
    calls = []

    def probe(ip, served, pin=None, request_id=""):
        calls.append((ip, pin))
        return "200" if pin[0] in known[ip] else "404 pinned worker unknown"
    monkeypatch.setattr(main, "probe", probe)
    return calls


def test_two_frontends_that_discovered_different_prefills_verify_ok(monkeypatch):
    """The review's case: frontend A lists the slot's prefill and its extra, B only the slot's own so far."""
    views = [view("ipA", {"p1", "p2"}), view("ipB", {"p1"})]
    listed, acked, decode, pins = main.slot_view(SLOT, views)
    assert (listed, acked, decode) == (True, True, "d1")
    assert pins == {"ipA": {"decode": "d1", "prefills": ["p1", "p2"]}, "ipB": {"decode": "d1", "prefills": ["p1"]}}
    calls = stub_probes(monkeypatch, {"ipA": {"p1", "p2"}, "ipB": {"p1"}})
    out = main.verify_slot(SLOT, pins, ["ipA", "ipB"], "served", {"try": 1})
    assert out["ok"], out
    assert sorted(calls) == [("ipA", ("p1", "d1")), ("ipA", ("p2", "d1")), ("ipB", ("p1", "d1"))]


def test_a_prefill_that_fails_through_the_frontend_that_lists_it_fails_the_check(monkeypatch):
    views = [view("ipA", {"p1", "p2"}), view("ipB", {"p1", "p2"})]
    pins = main.slot_view(SLOT, views)[3]
    monkeypatch.setattr(main, "probe", lambda ip, served, pin=None, request_id="":
                        "500 but no count: 'garbage'" if pin[0] == "p2" else "200")
    out = main.verify_slot(SLOT, pins, ["ipA", "ipB"], "served", {"try": 2})
    assert not out["ok"] and out["try"] == 2
    assert "ipA p2>d1: 500" in out["why"] and "ipB p2>d1: 500" in out["why"]


def test_a_frontend_that_does_not_list_the_slot_is_not_acked_and_cannot_be_verified(monkeypatch):
    views = [view("ipA", {"p1"}), view("ipB", set())]
    listed, acked, _, pins = main.slot_view(SLOT, views)
    assert not listed and not acked and list(pins) == ["ipA"]
    stub_probes(monkeypatch, {"ipA": {"p1"}, "ipB": set()})
    out = main.verify_slot(SLOT, pins, ["ipA", "ipB"], "served", {"try": 1})
    assert not out["ok"] and "ipB" in out["why"]


def test_not_acked_until_every_frontend_routed_to_the_decode():
    assert main.slot_view(SLOT, [view("ipA", {"p1"}), view("ipB", {"p1"}, routed=())])[:2] == (True, False)


def test_probes_send_the_pin_and_dp_rank_headers(monkeypatch):
    seen = {}

    class Resp:
        status = 200

        def read(self):
            return b'{"choices":[{"message":{"content":"1 2 3 4 5 6"}}]}'

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def urlopen(req, timeout):
        seen.update({k.lower(): v for k, v in req.header_items()})
        return Resp()
    monkeypatch.setattr(main.urllib.request, "urlopen", urlopen)
    assert main.probe("ip", "served", ("p1", "d1"), "rid-1") == "200"
    assert seen["x-dynamo-prefill-instance-id"] == "p1" and seen["x-dynamo-worker-instance-id"] == "d1"
    assert seen["x-dynamo-dp-rank"] == "0" and seen["x-dynamo-prefill-dp-rank"] == "0"
    assert seen["x-request-id"] == "rid-1"


def pod(graph, role="prefill"):
    return {"metadata": {"name": f"{graph}-{role}-x", "labels": {main.G_LABEL: graph,
                                                                 "nvidia.com/dynamo-component-type": role}}}


def test_extra_prefill_pods_are_grouped_apart_and_counted_while_they_drain():
    mine = re.compile(r"^lab-sw-[fb]\d+$")
    extra_re = re.compile(r"^sw-prefill2-[fb]\d+$")
    pods = [pod("lab-sw-f1"), pod("lab-sw-f1", "decode"), pod("sw-prefill2-f1"), pod("other-graph")]
    # The extra prefill's DGD is already deleted (not in dgds): its pod still counts while it exits.
    slots, extras = main.group_pods(pods, {"lab-sw-f1": {}}, mine, extra_re)
    assert sorted(slots) == ["lab-sw-f1"] and len(slots["lab-sw-f1"]) == 2
    assert list(extras) == ["sw-prefill2-f1"]
    assert main.extra_state(extras, "sw", "lab-sw-f1") == "present"
    assert main.extra_state(extras, "sw", "lab-sw-f2") == "missing"
    assert main.extra_state({}, "sw", "lab-sw-f1") == "missing"
