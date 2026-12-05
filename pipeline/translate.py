"""Translation stage for NaijaTranslator.

Design A: transcript -> English translation (one LLM call)
Design B: transcript -> repair (fix misheard Yoruba, restore tone marks)
          -> English translation (two LLM calls)

Uses the OpenAI Python SDK. Any OpenAI-compatible provider works by setting
LLM_BASE_URL in .env. The model name comes from LLM_MODEL in .env.
"""
import os
import time

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
client = OpenAI(
    api_key=os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL") or None,
)

CONTEXT = (
    "The speaker is Nigerian and mixes Yoruba, English and Nigerian Pidgin, "
    "often within one sentence. The transcript comes from a speech "
    "recognition model and may contain misheard words or missing Yoruba "
    "tone marks."
)

TRANSLATE_PROMPT = (
    CONTEXT + "\n\n"
    "Translate the transcript into natural, fluent English. "
    "Preserve names, numbers, negation and the speaker's intent. "
    "If a phrase is genuinely ambiguous, keep the ambiguity rather than "
    "guessing. Output only the English translation, nothing else."
)

REPAIR_PROMPT = (
    CONTEXT + "\n\n"
    "Repair the transcript WITHOUT translating it:\n"
    "- Fix words that were clearly misheard, using the sentence context.\n"
    "- Add correct Yoruba tone marks and subdots (e.g. ọkọ, ṣé, gbádùn).\n"
    "- Keep English and Pidgin words exactly as spoken (do not convert "
    "Pidgin into standard English).\n"
    "- Do not add, remove or reorder meaning. Keep names and numbers.\n"
    "- If you are unsure about a word, leave it as it is.\n"
    "Output only the repaired transcript, nothing else."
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


def design_a(transcript):
    """Translate the raw transcript directly."""
    english, t = _chat(TRANSLATE_PROMPT, transcript)
    return {"translation": english, "seconds": t}


def design_b(transcript):
    """Repair the transcript first, then translate the repaired text."""
    repaired, t1 = _chat(REPAIR_PROMPT, transcript)
    english, t2 = _chat(TRANSLATE_PROMPT, repaired)
    return {"repaired": repaired, "translation": english, "seconds": t1 + t2}
