"""
General health questions via the OpenAI API (opt-in).

Used ONLY for questions that are not about the patient's own record, e.g.
"What is malaria?" or "How can I prevent diabetes?". Questions about the patient's
medicines, diagnosis or follow-up are always answered from the doctor's record by
patient_assistant.py and never reach this module.

Privacy rules enforced here
  * Only the question text is sent. No record, no patient id, no name, no
    prescriptions, no model output.
  * Before sending, the question is scrubbed of phone numbers, e-mails, long ID
    numbers, dates and the patient's own name (when the caller passes it).
  * The OpenAI request sets `store: false`.

Enable by setting:
  AHEALTH_OPENAI_API_KEY   (or OPENAI_API_KEY)
  AHEALTH_OPENAI_MODEL     the model to use, e.g. one your OpenAI account has access to
Optional:
  AHEALTH_OPENAI_BASE_URL  default https://api.openai.com/v1
  AHEALTH_OPENAI_TIMEOUT   seconds, default 20
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import defaultdict, deque

import httpx

SYSTEM_PROMPT = """You are a health-education assistant inside a hospital app in East Africa.
You answer GENERAL health questions only, in simple language, in the language the user wrote in
(English or Swahili), in at most 120 words.

Rules:
- You do not know this person's diagnosis, test results or prescriptions. Never guess them.
- Never tell the person to start, stop or change any medicine or dose. For anything about their own
  treatment say: "Please ask your doctor or pharmacist; your app shows the instructions your doctor gave."
- Never diagnose. You may explain what a condition is, its common signs, prevention and when to seek care.
- If the message describes danger signs (difficulty breathing, chest pain, vomiting blood, heavy bleeding,
  convulsions, unconsciousness, severe dehydration, a pregnant woman with bleeding or severe headache),
  start with: "This may be an emergency - go to the nearest hospital now."
- If the question is not about health, say you can only help with health questions.
"""

DISCLAIMER = "General health information (AI-generated), not advice about your own treatment. Ask your doctor about your care."

_SCRUB = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[email]"),
    (re.compile(r"(?:\+?\d[\s-]?){7,}"), "[number]"),
    (re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}\b"), "[date]"),
    (re.compile(r"\b[A-Z]{2,5}-?\d{4,}\b"), "[id]"),
]


def scrub(text: str, names: list[str] | None = None) -> str:
    out = text
    for pat, repl in _SCRUB:
        out = pat.sub(repl, out)
    for name in names or []:
        for part in {p for p in re.split(r"\s+", name or "") if len(p) >= 3}:
            out = re.sub(rf"\b{re.escape(part)}\b", "[name]", out, flags=re.IGNORECASE)
    return out


class GeneralQA:
    def __init__(self, api_key: str | None = None, model: str | None = None, base_url: str | None = None,
                 timeout: float | None = None, per_user_per_minute: int = 10,
                 transport: httpx.BaseTransport | None = None):
        self.api_key = api_key or os.getenv("AHEALTH_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("AHEALTH_OPENAI_MODEL")
        self.base_url = (base_url or os.getenv("AHEALTH_OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.timeout = timeout or float(os.getenv("AHEALTH_OPENAI_TIMEOUT", "20"))
        self.limit = per_user_per_minute
        self._calls: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()
        self._client = httpx.Client(timeout=self.timeout, transport=transport) if self.enabled else None

    @property
    def enabled(self) -> bool:
        return bool(self.api_key and self.model)

    def _allow(self, user: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._calls[user]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True

    def ask(self, question: str, user: str = "anon", names: list[str] | None = None) -> dict:
        """Returns {"answer", "source", "sent_text"} or raises RuntimeError with a user-safe message."""
        if not self.enabled:
            raise RuntimeError("general questions are not enabled on this server")
        if not self._allow(user):
            raise RuntimeError("too many questions in a minute; please wait a moment")
        clean = scrub(question.strip()[:500], names)
        try:
            r = self._client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "store": False, "max_completion_tokens": 400,
                      "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                   {"role": "user", "content": clean}]},
            )
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"].strip()
        except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
            raise RuntimeError("the general-information service is unavailable right now") from e
        return {"answer": text, "source": "general_ai", "disclaimer": DISCLAIMER, "sent_text": clean}
