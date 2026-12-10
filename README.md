# GenMed AI v2 — Research Studio

Run in the extracted GenMed_AI_v2 folder:

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

CLI benchmark (all five methods):

    python project.py

Without PyGAD: `python project.py --skip-library`.

Seven workspace pages: Overview, Dataset Explorer, Baseline Model, Genetic Optimization, Performance Comparison, Prediction Lab, About Project. Saved partial results from the original project appear until replaced by a complete benchmark. Individual runs are kept in session; the complete benchmark saves to results/. Use Advanced settings for the GA seed. The original algorithm defaults and dataset are preserved. Prediction Lab is educational, not clinical.
