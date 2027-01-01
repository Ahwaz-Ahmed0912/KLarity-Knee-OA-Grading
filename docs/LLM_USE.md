# LLM use log (for the report appendix: the brief requires disclosure)

Tools: **Claude (Anthropic)**, used as a coding assistant throughout the project; **ChatGPT (OpenAI)** may also have been
used for background reading during early research (exact tool not recorded). This log lists what they produced so
that every part of the submission can be traced. Numbers in the report come only from runs the group executed
(`artifacts/runs.csv`, `artifacts/predictions/P2/*.npz`, `logs/`), never from the assistant.

**Code:** written with Claude under **Ahwaz Ahmad's** direction. Ahwaz set the requirements and design decisions
(for example the stage order, running the full nested search, fold-level resume after power cuts, and the dashboard's
features and design), reviewed and tested the code, ran and debugged every stage on his own hardware, and found and
reported problems (for example the dashboard rejecting K4 images).

| Date | What Claude produced or did | What the group did with it |
|---|---|---|
| Before 2026-12-02 | Answered background questions about candidate models and datasets (ChatGPT may also have been used for some early reading) | **Planning by all three members (Ahwaz Ahmad, Yasir Naeem, Javeria Ajmal):** discussed the CCP problems and approach before any code was written, chose P2, and agreed the working split: Ahwaz would build the pipeline with Claude's help and run the training, then walk the others through it. During this discussion Yasir Naeem and Javeria Ajmal helped identify and locate the two datasets used (K3 and K4); Ahwaz researched the candidate models. |
| 2026-12-02 | Implementation plan and the initial codebase: data pipeline, feature extraction, classical / neural / semi-supervised model code, evaluation and statistics, Streamlit demo, tests, README, LaTeX report skeleton | Chose problem P2, downloaded and placed the K3/K4 data, set up the environment, ran the tests and the data audit |
| 2026-12-13 to 12-20 | Guidance on running the stages in order; debugging help; fold-level resume for the classical stage after power cuts; a `p1` analysis stage; a fix to the P1 McNemar output | Ran every training and evaluation stage on the group's own laptop (about 3 days of compute), handled interruptions, checked logs and outputs, decided to keep the full nested search |
| 2026-12-21 | The KLarity web dashboard (`dashboard/`: server, HTML/CSS/JS pages) | Specified the required features and design (colour palette, pages), tested it with the trained models |
| 2026-12-22 | Relaxed the dashboard's aspect-ratio check so K4 single-knee images are accepted | Found the issue while testing |
| 2026-12-23 | The 6-minute demo-video script (three parts, one per member) | Shared the parts with the group; each member records their own part |
| 2026-12-23 | Ran the unfinished Task A analyses (feature-selection comparison, PCA, clustering) with the project's own code (`selection/task_a.py`, same seed and folds) and saved the outputs to `artifacts/taskA/`. The run on the laptop had stopped after the scaling study | Can be re-run with `knee-ccp --stage taskA` |
| 2026-12-23 | Drafted the full report text (`reports/report/main.tex`, `refs.bib`, two redrawn figures) from the saved outputs and the course brief, and the final README | Reviews and revises the text before submission |
| 2026-12-25 | Edited the demo video (`KLarity_demo.mp4`, about 7 minutes) under Ahwaz Ahmad's direction: cleaned and levelled the three recordings, made the animated slides and screen recordings of the dashboard, and added captions from a Whisper transcript matched to the script. All narration is the members' own recorded voices; no voice was generated or cloned | Ahwaz Ahmad directed the video (style, scenes, length and what it should show); Yasir Naeem, Ahwaz Ahmad and Javeria Ajmal each recorded their own part; the group reviews the video before submission |

Report text: the report was drafted with Claude (row above); every number in it was taken from `artifacts/`.
Interpretation of the results, the final wording of the report and the viva answers are the group's responsibility.
