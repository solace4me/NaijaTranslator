r"""Compare Design A and Design B on transcripts.

Usage (with .venv activated):
    python test_translate.py                      # runs the built-in samples
    python test_translate.py "your transcript"    # runs one transcript
"""
import sys

from pipeline.translate import MODEL, design_a, design_b

SAMPLES = [
    # From test.m4a (NaijaVox, language hint yo)
    "Gate man yẹ ọ gbádùn, but i'm not going to sack him, because mọbùdọ̀ san sálà ríẹ̀.",
    # From test2.m4a (NaijaVox, language hint yo)
    "se you go folo me go market to get all di necessary materials tama fi ra awon aṣọ ọdún yẹn",
]

transcripts = sys.argv[1:] or SAMPLES
print(f"Model: {MODEL}\n")

for i, text in enumerate(transcripts, 1):
    a = design_a(text)
    b = design_b(text)
    print(f"=== Sample {i} ===")
    print(f"Transcript : {text}")
    print(f"Design A   : {a['translation']}   ({a['seconds']:.1f}s)")
    print(f"Repaired   : {b['repaired']}")
    print(f"Design B   : {b['translation']}   ({b['seconds']:.1f}s)")
    print()
