"""Tests for the online setup: any-provider AI with backup, database storage, server protection, gateway.

Run from the repository root:
    .venv/Scripts/python.exe -m unittest agent.test_deploy -v
Set TEST_DATABASE_URL (a Postgres database you can wipe) to also run the storage tests on Postgres.
"""
import json
import os
import sqlite3
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import httpx
from fastapi.testclient import TestClient

from agent import llm_gateway, prompts as P, server
from agent.chat import ChatEngine, Turn
from agent.llm import Endpoint, LLMRouter, strip_thoughts
from agent.retriever import Retriever
from agent.store import Store, database_url
from agent.cases import CaseLibrary
from agent.test_chat import BANK_CASE, FakeLibrary, NoExamples, tool


def sse(*pieces: str) -> bytes:
    lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}}]})}\n\n" for p in pieces]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


def fake_api(model="gemma3:4b", reply=("Hello ", "student"), reject_system=False, fail_chat=False, seen=None,
             reject_extra=False):
    """A mock OpenAI-compatible server for httpx.MockTransport."""
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": model}]})
        body = json.loads(request.content)
        if fail_chat:
            return httpx.Response(500, json={"error": "boom"})
        if reject_extra and "extra_body" in body:
            return httpx.Response(400, json={"error": "Unknown name extra_body"})
        if reject_system and body["messages"][0]["role"] == "system":
            return httpx.Response(400, json={"error": "Developer instruction is not enabled"})
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(*reply))
    return httpx.MockTransport(handler)


def down():
    def handler(request):
        raise httpx.ConnectError("unreachable", request=request)
    return httpx.MockTransport(handler)


MESSAGES = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]


class LLMTest(unittest.TestCase):
    def test_streams_openai_format_with_key(self):
        seen = []
        ep = Endpoint("primary", "https://pc.example/v1", "gemma3:4b", "secret", transport=fake_api(seen=seen))
        self.assertTrue(ep.available())
        self.assertEqual("".join(ep.stream_chat(MESSAGES)), "Hello student")
        self.assertEqual(seen[-1].headers["authorization"], "Bearer secret")
        self.assertEqual(seen[-1].headers["ngrok-skip-browser-warning"], "1")

    def test_missing_model_counts_as_unavailable(self):
        ep = Endpoint("primary", "https://pc.example/v1", "sarp-agent", transport=fake_api(model="gemma3:4b"))
        self.assertFalse(ep.available())

    def test_system_message_folded_when_rejected(self):
        seen = []
        ep = Endpoint("backup", "https://api.example/v1", "gemma-3-27b-it",
                      transport=fake_api(model="models/gemma-3-27b-it", reject_system=True, seen=seen))
        self.assertTrue(ep.available())
        self.assertEqual("".join(ep.stream_chat(MESSAGES)), "Hello student")
        retried = json.loads(seen[-1].content)["messages"]
        self.assertEqual(retried[0]["role"], "user")
        self.assertIn("Be brief.", retried[0]["content"])

    def test_thought_blocks_never_reach_the_student(self):
        split = ["<thou", "ght>\n- User Question: ...\n- Constraints: ...</tho", "ught>\n\nGermany and ", "Malaysia fit."]
        self.assertEqual("".join(strip_thoughts(iter(split))), "Germany and Malaysia fit.")
        self.assertEqual("".join(strip_thoughts(iter(["<think>x</think>A", " <thinking>y</thinking>B"]))), "A B")
        self.assertEqual("".join(strip_thoughts(iter(["Budget < 15 lakh", " is tight."]))), "Budget < 15 lakh is tight.")
        self.assertEqual("".join(strip_thoughts(iter(["<thought>never closed"]))), "")
        ep = Endpoint("backup", "https://api.example/v1", "m",
                      transport=fake_api(model="m", reply=("<thought>plan</thought>", "Hello ", "student")))
        self.assertTrue(ep.available())
        self.assertEqual("".join(ep.stream_chat(MESSAGES)), "Hello student")

    def test_google_gemma_asked_not_to_think(self):
        seen = []
        ep = Endpoint("backup", "https://generativelanguage.googleapis.com/v1beta/openai", "gemma-4-26b-a4b-it",
                      transport=fake_api(model="models/gemma-4-26b-a4b-it", seen=seen))
        self.assertTrue(ep.available())
        self.assertEqual("".join(ep.stream_chat(MESSAGES)), "Hello student")
        config = json.loads(seen[-1].content)["extra_body"]["google"]["thinking_config"]
        self.assertEqual((config["thinking_level"], config["include_thoughts"]), ("minimal", False))
        # Other providers never get Google's option.
        other = []
        Endpoint("primary", "https://pc.example/v1", "gemma3:4b", transport=fake_api(seen=other)).available()
        list(Endpoint("primary", "https://pc.example/v1", "gemma3:4b", transport=fake_api(seen=other)).stream_chat(MESSAGES))
        self.assertNotIn("extra_body", json.loads(other[-1].content))

    def test_rejected_option_is_retried_without_it(self):
        seen = []
        ep = Endpoint("backup", "https://generativelanguage.googleapis.com/v1beta/openai", "gemma-4-26b-a4b-it",
                      transport=fake_api(model="gemma-4-26b-a4b-it", reject_extra=True, seen=seen))
        self.assertTrue(ep.available())
        self.assertEqual("".join(ep.stream_chat(MESSAGES)), "Hello student")
        self.assertNotIn("extra_body", json.loads(seen[-1].content))

    def test_counsellors_see_why_the_pc_is_down(self):
        refused = httpx.MockTransport(lambda request: httpx.Response(401, json={"detail": "Invalid or missing key"}))
        ep = Endpoint("primary", "https://pc.example/v1", "gemma3:4b", "wrong", transport=refused)
        self.assertFalse(ep.available())
        self.assertEqual(ep.describe()["problem"], "HTTP 401: the key was refused")
        ep = Endpoint("primary", "https://pc.example/v1", "sarp-agent", transport=fake_api(model="gemma3:4b"))
        ep.available()
        self.assertEqual(ep.describe()["problem"], "model sarp-agent is not offered there")
        ep = Endpoint("primary", "https://pc.example/v1", "gemma3:4b", transport=down())
        ep.available()
        self.assertIn("not reachable", ep.describe()["problem"])
        with mock.patch.dict(os.environ, {"VERCEL": "1"}):  # online, but the PC address was never set
            local = Endpoint("primary", "http://127.0.0.1:11434/v1", "gemma3:4b", transport=down())
            local.available()
            self.assertEqual(local.describe()["problem"], "SARP_LLM_BASE_URL is not set in Vercel")

    def test_status_checks_backup_even_when_pc_is_up(self):
        router = LLMRouter([Endpoint("primary", "https://pc.example/v1", "gemma3:4b", transport=fake_api()),
                            Endpoint("backup", "https://api.example/v1", "llama", transport=fake_api(model="llama"))])
        self.assertTrue(router.available())
        self.assertEqual([p["available"] for p in router.describe()], [True, True])

    def test_backup_answers_when_pc_is_off(self):
        router = LLMRouter([Endpoint("primary", "https://pc.example/v1", "gemma3:4b", transport=down()),
                            Endpoint("backup", "https://api.example/v1", "llama", transport=fake_api(model="llama"))])
        self.assertEqual("".join(router.stream_chat(MESSAGES)), "Hello student")
        self.assertEqual(router.last_used, "backup")

    def test_backup_answers_when_pc_fails_before_first_word(self):
        primary = Endpoint("primary", "https://pc.example/v1", "gemma3:4b", transport=fake_api(fail_chat=True))
        router = LLMRouter([primary, Endpoint("backup", "https://api.example/v1", "llama", transport=fake_api(model="llama"))])
        self.assertEqual("".join(router.stream_chat(MESSAGES)), "Hello student")
        self.assertFalse(primary.available())  # marked down for a while

    def test_offline_answers_when_everything_is_down(self):
        router = LLMRouter([Endpoint("primary", "https://pc.example/v1", "gemma3:4b", transport=down())])
        engine = ChatEngine(store=Store(Path(tempfile.mkdtemp()) / "t.db"), tool=tool(), llm=router,
                            retriever=NoExamples(), library=FakeLibrary())
        engine.type_delay = 0
        events = list(engine.handle(Turn(client_id="offline-client", text=BANK_CASE)))
        reply = "".join(e["text"] for e in events if e["type"] == "token")
        self.assertIn("AI writing is offline", next(e["text"] for e in events if e["type"] == "notice"))
        self.assertIn("Not yet eligible", reply)
        self.assertIn(P.OFFLINE_NOTE, reply)

    def test_ai_dropping_between_check_and_reply_is_handled(self):
        """Ollama stops after the 30 s status check passed: the reply still arrives, from the rules."""
        calls = {"n": 0}

        def handler(request):
            if request.url.path.endswith("/models"):
                return httpx.Response(200, json={"data": [{"id": "gemma3:4b"}]})
            calls["n"] += 1
            raise httpx.ConnectError("Ollama stopped", request=request)
        router = LLMRouter([Endpoint("primary", "http://127.0.0.1:11434/v1", "gemma3:4b",
                                     transport=httpx.MockTransport(handler))])
        engine = ChatEngine(store=Store(Path(tempfile.mkdtemp()) / "t.db"), tool=tool(), llm=router,
                            retriever=NoExamples(), library=FakeLibrary())
        engine.type_delay = 0
        with self.assertLogs("sarp", level="WARNING") as logs:   # now reported by the agent (sarp.chat)
            events = list(engine.handle(Turn(client_id="drop-client", text=BANK_CASE)))
        self.assertEqual(calls["n"], 1)
        self.assertTrue(any("ConnectError" in line for line in logs.output))
        reply = "".join(e["text"] for e in events if e["type"] == "token")
        self.assertIn("Not yet eligible", reply)
        self.assertNotIn("error", [e["type"] for e in events])

    def test_settings_from_environment(self):
        env = {"SARP_LLM_BASE_URL": "https://pc.example/v1", "SARP_LLM_API_KEY": "k", "SARP_LLM_MODEL": "sarp-agent",
               "SARP_LLM_FALLBACK_BASE_URL": "https://api.groq.com/openai/v1", "SARP_LLM_FALLBACK_MODEL": "llama"}
        with mock.patch.dict(os.environ, env):
            router = LLMRouter.from_env()
        self.assertEqual([(e.name, e.model) for e in router.endpoints], [("primary", "sarp-agent"), ("backup", "llama")])
        self.assertFalse(router.endpoints[0].is_local_ollama)


class StoreTests:
    """Shared storage tests, run on SQLite always and on Postgres when TEST_DATABASE_URL is set."""

    def make_store(self) -> Store:
        raise NotImplementedError

    def test_conversation_round_trip_and_counts(self):
        store = self.make_store()
        conv = store.create_conversation("browser-1")
        store.add_message(conv["id"], "user", "আমি ইউকে যেতে চাই", client_id="browser-1", client_ip="1.2.3.4")
        mid = store.add_message(conv["id"], "assistant", "ঠিক আছে", {"chips": [{"label": "x"}]})
        store.update_conversation(conv["id"], title="Plan", state={"profile": {"country": "UK"}})
        store.set_feedback(mid, 1)
        listed = [c for c in store.list_conversations("browser-1") if c["id"] == conv["id"]][0]
        self.assertEqual((listed["title"], listed["message_count"], listed["state"]["profile"]["country"]), ("Plan", 2, "UK"))
        msgs = store.messages(conv["id"])
        self.assertEqual(msgs[0]["content"], "আমি ইউকে যেতে চাই")
        self.assertEqual((msgs[1]["feedback"], msgs[1]["meta"]["chips"][0]["label"]), (1, "x"))
        self.assertEqual(store.message_owner(mid), (conv["id"], "browser-1"))
        since = time.time() - 60
        self.assertEqual(store.count_user_messages(since, client_id="browser-1"), 1)
        self.assertEqual(store.count_user_messages(since, client_ip="1.2.3.4"), 1)
        self.assertEqual(store.count_user_messages(since, client_id="someone-else"), 0)
        store.delete_conversation(conv["id"])
        self.assertIsNone(store.get_conversation(conv["id"]))

    def test_examples_and_retriever_from_database(self):
        store = self.make_store()
        rows = [{"question": "Can I study in Malaysia without IELTS?", "answer": "Some universities accept other "
                 "English evidence; check each programme's requirement first.", "conversation": "c2-001",
                 "language": "english", "destination": "Malaysia"}]
        self.assertEqual(store.replace_examples(rows), 1)
        retriever = Retriever(data_dir=Path(tempfile.mkdtemp()), store=store)
        self.assertEqual((retriever.source, len(retriever)), ("database", 1))
        self.assertEqual(retriever.search("Malaysia without IELTS?")[0]["conversation"], "c2-001")

    def test_past_cases_from_database(self):
        store = self.make_store()
        rows = [{"id": "c2-010", "title": "Bank Statement Not 28 Days Old", "destination": "Malaysia",
                 "language": "english", "text": "bank statement has not completed 28 days before the intake",
                 "advice": json.dumps(["Move to the next intake or add a sponsor."])},
                {"id": "c2-011", "title": "Bring a Pet", "destination": "UK", "language": "english",
                 "text": "student asks about bringing a cat", "advice": json.dumps(["Check airline rules."])}]
        self.assertEqual(store.replace_cases(rows), 2)
        library = CaseLibrary(data_dir=Path(tempfile.mkdtemp()), store=store)
        self.assertEqual((library.source, len(library)), ("database", 2))
        found = library.similar("bank statement not ready", ["Bank Statement"])
        self.assertEqual(found[0]["id"], "c2-010")
        self.assertEqual(found[0]["advice"], ["Move to the next intake or add a sponsor."])


class SQLiteStoreTest(StoreTests, unittest.TestCase):
    def make_store(self):
        return Store(Path(tempfile.mkdtemp()) / "test.db")

    def test_upgrades_existing_local_database(self):
        path = Path(tempfile.mkdtemp()) / "old.db"
        with sqlite3.connect(path) as db:  # schema used before the online version
            db.executescript("""
                CREATE TABLE conversations (id TEXT PRIMARY KEY, client_id TEXT NOT NULL, title TEXT,
                    created REAL NOT NULL, updated REAL NOT NULL, state TEXT NOT NULL DEFAULT '{}');
                CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL, content TEXT NOT NULL, created REAL NOT NULL,
                    meta TEXT NOT NULL DEFAULT '{}', feedback INTEGER NOT NULL DEFAULT 0);
                INSERT INTO conversations VALUES ('abc', 'b1', 'Old chat', 1, 1, '{}');
                INSERT INTO messages (conversation_id, role, content, created) VALUES ('abc', 'user', 'hello', 1);
            """)
        store = Store(path)
        self.assertEqual(store.messages("abc")[0]["content"], "hello")
        store.add_message("abc", "user", "again", client_id="b1")
        self.assertEqual(store.count_user_messages(time.time() - 60, client_id="b1"), 1)

    def test_database_url_prefers_postgres_setting(self):
        with mock.patch.dict(os.environ, {"DATABASE_URL": "postgres://u:p@host/db?sslmode=require"}):
            self.assertEqual(database_url(), "postgresql+psycopg://u:p@host/db?sslmode=require")
            self.assertTrue(database_url("x.db").startswith("sqlite:///"))  # an explicit file path wins


@unittest.skipUnless(os.environ.get("TEST_DATABASE_URL"), "set TEST_DATABASE_URL to test on Postgres")
class PostgresStoreTest(StoreTests, unittest.TestCase):
    def make_store(self):
        with mock.patch.dict(os.environ, {"DATABASE_URL": os.environ["TEST_DATABASE_URL"]}):
            return Store(url=database_url())


class ServerProtectionTest(unittest.TestCase):
    def setUp(self):
        engine = ChatEngine(store=Store(Path(tempfile.mkdtemp()) / "t.db"), tool=tool(),
                            llm=LLMRouter([Endpoint("primary", "https://pc.example/v1", "m", transport=down())]),
                            retriever=NoExamples(), library=FakeLibrary())
        engine.type_delay = 0
        server._engine = engine
        self.client = TestClient(server.app)

    def test_whole_app_needs_pin_online(self):
        with mock.patch.dict(os.environ, {"VERCEL": "1", "SARP_COUNSELLOR_PIN": "4321"}):
            body = {"client_id": "pin-browser-1", "text": BANK_CASE}
            self.assertEqual(self.client.post("/api/chat", json=body).status_code, 401)
            self.assertEqual(self.client.get("/api/status").status_code, 401)
            self.assertEqual(self.client.get("/api/conversations", params={"client_id": "pin-browser-1"}).status_code, 401)
            self.assertEqual(self.client.post("/api/chat", json=body, headers={"X-Counsellor-Pin": "4321"}).status_code, 200)
            self.assertEqual(self.client.get("/").status_code, 200)  # the page itself loads and shows the PIN screen

    def test_counsellor_page_needs_pin_online(self):
        with mock.patch.dict(os.environ, {"VERCEL": "1"}, clear=False):
            os.environ.pop("SARP_COUNSELLOR_PIN", None)
            self.assertEqual(self.client.get("/api/counsellor/conversations").status_code, 503)
        with mock.patch.dict(os.environ, {"VERCEL": "1", "SARP_COUNSELLOR_PIN": "4321"}):
            self.assertEqual(self.client.get("/api/counsellor/conversations").status_code, 401)
            ok = self.client.get("/api/counsellor/conversations", headers={"X-Counsellor-Pin": "4321"})
            self.assertEqual(ok.status_code, 200)
            self.assertEqual(ok.json()["status"]["providers"][0]["name"], "primary")
            self.assertNotIn("pc.example/v1", json.dumps(ok.json()))  # the tunnel address is not exposed

    def test_rate_limit_per_browser(self):
        body = {"client_id": "rate-browser-1", "text": "I want to study in the UK"}
        with mock.patch.dict(os.environ, {"SARP_RATE_BROWSER_10MIN": "2"}):
            codes = [self.client.post("/api/chat", json=body).status_code for _ in range(3)]
            other = self.client.post("/api/chat", json={**body, "client_id": "rate-browser-2"}).status_code
        self.assertEqual(codes, [200, 200, 429])
        self.assertEqual(other, 200)

    def test_health(self):
        self.assertEqual(self.client.get("/api/health").json(), {"ok": True})


class GatewayTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(llm_gateway.app)

    def test_key_required(self):
        with mock.patch.dict(os.environ, {"SARP_GATEWAY_KEY": ""}):
            self.assertEqual(self.client.get("/v1/models").status_code, 503)
        with mock.patch.dict(os.environ, {"SARP_GATEWAY_KEY": "right-key"}):
            self.assertEqual(self.client.get("/v1/models").status_code, 401)
            bad = self.client.post("/v1/chat/completions", headers={"Authorization": "Bearer wrong"},
                                   json={"model": "gemma3:4b", "messages": []})
            self.assertEqual(bad.status_code, 401)
        self.assertEqual(self.client.get("/health").json(), {"ok": True})

    def test_model_allow_list(self):
        env = {"SARP_GATEWAY_KEY": "k", "SARP_GATEWAY_MODELS": "sarp-agent"}
        with mock.patch.dict(os.environ, env):
            response = self.client.post("/v1/chat/completions", headers={"Authorization": "Bearer k"},
                                        json={"model": "some-other-model", "messages": []})
        self.assertEqual(response.status_code, 403)


if __name__ == "__main__":
    unittest.main()
