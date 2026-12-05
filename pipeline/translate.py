"""Repair + translation stage for NaijaTranslator.

Design A: transcript -> English translation (one LLM call)
Design B: transcript -> repair (fix misheard words, restore Yoruba tone marks)
          -> English translation (two LLM calls)

Uses the OpenAI Python SDK. Any OpenAI-compatible provider works by setting
LLM_BASE_URL in .env. The model name comes from LLM_MODEL in .env.
"""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "gpt-4o")
client = OpenAI(
    api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL") or None,
)

CONTEXT = (
    "The speaker is Nigerian and mixes Yoruba, English and Nigerian Pidgin, "
    "often within one sentence. The transcript comes from a speech "
    "recognition model and may contain misheard words or missing Yoruba "
    "tone marks. If earlier sentences of the conversation are provided, use "
    "them only to understand the current transcript; never output them."
)

TRANSLATE_PROMPT = (
    CONTEXT + "\n\n"
    "Translate the transcript into natural, fluent English. "
    "Preserve names, numbers, negation and the speaker's intent. "
    "If part of the transcript does not make sense, translate what you can "
    "and mark the unclear part as [unclear: original words] instead of guessing. "
    "Output only the English translation, nothing else."
)

# NOTE: the examples below are deliberately NOT taken from the evaluation
# clips, so that Design B is not given the answers to its own test.
REPAIR_PROMPT = (
    CONTEXT + "\n\n"
    "Repair the transcript WITHOUT translating it. Common recognition errors:\n"
    "- English words spoken with Yoruba pronunciation and written as Yoruba "
    "(e.g. 'tísà' is likely 'teacher', 'sítọ̀ọ̀' is likely 'store').\n"
    "- Wrong word boundaries: Yoruba words split or run together.\n"
    "- A dropped or changed final sound that changes the meaning; use the "
    "rest of the sentence to decide which word fits.\n"
    "Rules:\n"
    "- Fix a word only if the sentence then makes clearly more sense.\n"
    "- Add correct tone marks and subdots to Yoruba words only.\n"
    "- Never change English or Nigerian Pidgin words or their spelling "
    "(keep e.g. 'wetin', 'dey', 'go').\n"
    "- Keep names and numbers. Do not add or remove meaning.\n"
    "Output only the repaired transcript, nothing else."
)


def _user_message(transcript, context):
    if not context:
        return transcript
    earlier = "\n".join(f"- {c}" for c in context)
    return (
        "Earlier in the conversation (context only, do not output):\n"
        f"{earlier}\n\n"
        f"Transcript:\n{transcript}"
    )


def _chat(system_prompt, text):
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
    )
    return resp.choices[0].message.content.strip(), time.perf_counter() - t0


def design_a(transcript, context=None):
    """Translate the raw transcript directly."""
    english, t = _chat(TRANSLATE_PROMPT, _user_message(transcript, context))
    return {"repaired": None, "translation": english, "seconds": t}


def design_b(transcript, context=None):
    """Repair the transcript first, then translate the repaired text."""
    repaired, t1 = _chat(REPAIR_PROMPT, _user_message(transcript, context))
    english, t2 = _chat(TRANSLATE_PROMPT, _user_message(repaired, context))
    return {"repaired": repaired, "translation": english, "seconds": t1 + t2}
