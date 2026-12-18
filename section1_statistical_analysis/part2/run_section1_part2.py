#omar fakka
#222200019


import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["t01_corated_counts.py", "t02_raw_cosine.py", "t03_low_overlap_high_cosine.py",
         "t04_high_overlap_pairs.py", "t05_jaccard.py", "t06_scatter_plot.py",
         "t07_cosine_vs_jaccard.py", "t08_agreement_low_overlap.py",
         "t09_analytical_questions.py", "t10_counterexamples_and_conclusion.py"]
for s in STEPS:
    print(f"=== {s}", flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, s)], check=True, stdout=subprocess.DEVNULL)
print("Done. Outputs in results/section1/")
