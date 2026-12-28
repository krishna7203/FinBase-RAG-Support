import unittest
from unittest.mock import patch
from rag import get_retriever, answer_question, verify_quotes, rewrite_query, call_llm, NOT_FOUND
from fastapi.testclient import TestClient
from main import app

class RAGTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = get_retriever()

    def test_corpus(self):
        self.assertEqual(len(self.r.documents), 6)
        self.assertEqual(sum(d["pages"] for d in self.r.documents), 152)
        self.assertEqual(sum(c.kind=="faq" for c in self.r.chunks), 60)
        self.assertTrue(all(c.page_start<=c.page_end for c in self.r.chunks))

    def test_foreclosure(self):
        x=answer_question("What is the foreclosure charge if I close my personal loan in 18 months?",provider="extractive",retriever=self.r)
        self.assertEqual(x["status"],"answered")
        self.assertIn("3%",x["answer"])
        self.assertIn("18% GST",x["answer"])
        self.assertEqual(x["sources"][0]["file"],"sample_5.pdf")

    def test_follow_up(self):
        x=answer_question("What about after 26 months?","What is the foreclosure charge if I close my personal loan in 18 months?",provider="extractive",retriever=self.r)
        self.assertIn("1.5%",x["answer"])

    def test_unknowns(self):
        for q in ("Can I apply for a student loan?", "What is the limit for a UPI payment in Nepal?", "How do I bake a cake?"):
            x=answer_question(q,provider="extractive",retriever=self.r)
            self.assertEqual(x["status"],"not_found",q)
            self.assertFalse(x["sources"])

    def test_policy_retrieval(self):
        hits=self.r.search("What is the annual fee for the FinBase Metal credit card?")
        self.assertTrue(any("₹4,999" in h["text"] and h["file"]=="sample_3.pdf" for h in hits))

    def test_validator(self):
        hits=self.r.search("What is the foreclosure charge if I close my personal loan in 18 months?")
        h=hits[0]
        self.assertTrue(verify_quotes({"status":"answered","quotes":[{"id":h["id"],"quote":h["answer"]}]},hits))
        self.assertFalse(verify_quotes({"status":"answered","quotes":[{"id":h["id"],"quote":"The fee is 999.99%."}]},hits))
        self.assertFalse(verify_quotes({"status":"answered","quotes":[{"id":"fake","quote":h["answer"]}]},hits))
        self.assertFalse(verify_quotes({"status":"not_found","quotes":[]},hits))

    def test_llm_integration_mock_only(self):
        q="What is the annual fee for the FinBase Metal credit card?"
        hits=self.r.search(q)
        h=next(h for h in hits if "₹4,999" in h["text"])
        quote="Joining & Annual Fee: ₹4,999 + 18% GST."
        self.assertIn(quote,h["text"])
        with patch("rag.call_llm",return_value={"status":"answered","quotes":[{"id":h["id"],"quote":quote}]}):
            x=answer_question(q,provider="ollama",retriever=self.r)
            self.assertEqual(x["mode"],"ollama")
            self.assertIn("₹4,999",x["answer"])

    def test_fallback_is_labelled(self):
        with patch("rag.call_llm",side_effect=RuntimeError("unavailable")):
            x=answer_question("What is the minimum salary for a personal loan?",provider="ollama",retriever=self.r)
            self.assertEqual(x["mode"],"extractive_fallback")
            self.assertIn("no LLM answer",x["notice"])

    def test_api(self):
        with TestClient(app) as client:
            self.assertEqual(client.get("/").status_code,200)
            self.assertEqual(client.get("/api/health").json()["documents"],6)
            self.assertEqual(client.get("/api/source/sample_5.pdf").status_code,200)
            self.assertEqual(client.get("/api/source/nonexistent.pdf").status_code,404)
            self.assertEqual(client.post("/api/ask",json={"question":" "}).status_code,422)
            self.assertEqual(client.post("/api/ask",json={"question":"Does FinBase offer cryptocurrency trading?"}).status_code,200)

if __name__=="__main__": unittest.main()
