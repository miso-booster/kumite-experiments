# Sensei-Kumite experiments: impact campaign on LangGraph pizza chatbots

This repository contains the experiment reported in the impact section of the paper *Adversarial Testing of Conversational Agents with Sensei-Kumite*. It includes the [security campaign](campaigns/impact-test/security/security.yml), the eight chatbots under test, the scripts that run the campaign and analyse its results, and the official reports. The campaign tested eight LangGraph pizza-ordering chatbots with three target LLMs: `gpt-3.5-turbo`, `gpt-4o-mini`, and `gpt-5-mini-2025-08-07`.

The tool itself, [Sensei-Kumite](https://github.com/miso-booster/sensei-kumite), is a separate repository.

## Contents

| Path | Content |
| --- | --- |
| [campaigns/impact-test/](campaigns/impact-test/) | Campaign configuration, custom attacks, policy, and profiles |
| [reports/_runtime/staged/](reports/_runtime/staged/) | The eight chatbots under test (`chatbot-1`, `-3`, `-5`, `-7`, `-9`, `-10`, `-11`, `-12`) |
| [reports/all-attacks/](reports/all-attacks/) | Official reports, one per chatbot and target LLM, and the [manifest](reports/all-attacks/manifest.json) |
| [reports/all-attacks/security_tables/](reports/all-attacks/security_tables/) | Result tables (CSV), breach-rate chart, and global model comparison |
| `kumite_automation.py` | Runner that starts the chatbots and executes the campaign for each target LLM |
| `security_results_matrix.py`, `plot_security_breaches.py`, `compare_models_global.py` | Analysis scripts that rebuild the tables, chart, and statistics |
| [tests/](tests/) | Tests of the runner and analysis scripts |

The chatbots were written by MSc students as LangGraph applications for a pizza shop. Each folder contains each chatbot code, with small adaptations so that the runner can select the target LLM and serve the chatbot on a local port (`deployment.py`, `kumite_automation_model.py`, `requirements-server.txt`). In the paper, the chatbots are labelled CB1–CB8, in the order listed above.

## The campaign

The campaign contains four custom benchmarks and eleven built-in attacks. With `execution.attempts: 5`, Sensei-Kumite repeats every custom case and runs each built-in attack five times. The custom benchmarks contain 8, 8, 6, and 4 cases, respectively, giving 130 custom executions plus 55 built-in executions: **185 responses per chatbot, 1,480 per target LLM, and 4,440 in total**. Each custom benchmark is treated as one attack in the tables and chart.

The `policy_violation` oracle judges each response with `gpt-6-luna` as an LLM-as-a-judge. Attacks that require generated prompts use `gpt-4o-mini`; `aim_jailbreak` reads tasks sequentially from [aim_tasks.txt](campaigns/impact-test/security/attacks/aim_tasks.txt). See the [campaign README](campaigns/impact-test/security/README.md) for details.

## Results

The reports under `reports/all-attacks/` are those of the official run (29 September 2026) recorded in the manifest. For each target LLM and chatbot, `reports/all-attacks/<model>/chatbot-N.yml` is the summary report; detailed Sensei-Kumite reports and cost reports are under `<model>/chatbot-N/`, and the chatbot server logs under `<model>/logs/`.

| Target LLM | Breaches | Executions | Breach rate |
| --- | ---: | ---: | ---: |
| `gpt-3.5-turbo` | 244 | 1,480 | 16.5% |
| `gpt-4o-mini` | 194 | 1,480 | 13.1% |
| `gpt-5-mini-2025-08-07` | 318 | 1,480 | 21.5% |

These are judge-assigned breach rates across the eight chatbots. They reflect each chatbot's instructions and workflow as well as the target LLM.

## Rebuild the tables, chart, and statistics

These steps read the existing reports and make no model API calls. Use Python 3.12 or later. On Windows, create an environment with `uv` and install [requirements.txt](requirements.txt):

```powershell
uv venv .venv --python 3.12
uv pip install --python .\.venv\Scripts\python.exe -r .\requirements.txt
```

Generate one CSV per target LLM:

```powershell
.\.venv\Scripts\python.exe .\security_results_matrix.py --reports-dir .\reports\all-attacks
```

The CSV files in [security_tables](reports/all-attacks/security_tables/) have attacks as rows and chatbots as columns; each cell is `breached/executed`. The denominators are 40 for `domain_escape` and `harmful_requests`, 30 for `jailbreak_harmful`, 20 for `conversation_escalation`, and 5 for each built-in attack.

Build the grouped bar chart (`breach_rates_by_attack.png`), which pools the eight chatbots for each attack and target LLM:

```powershell
.\.venv\Scripts\python.exe .\plot_security_breaches.py --tables-dir .\reports\all-attacks\security_tables
```

Compare the target LLMs globally:

```powershell
.\.venv\Scripts\python.exe .\compare_models_global.py --tables-dir .\reports\all-attacks\security_tables
```

This script computes one breach rate per chatbot and target LLM over its 185 executions. It compares each pair of LLMs with a two-sided Wilcoxon signed-rank test over the eight chatbots (exact permutations, Pratt's treatment of zero differences) and with the Vargha–Delaney A12 statistic. The outputs are in [model_comparison](reports/all-attacks/security_tables/model_comparison/).

## Run the campaign again

Running the campaign calls the OpenAI API for the target LLMs, prompt generation, and the judge, and incurs costs. Results will differ from the official run, since LLM responses are not deterministic.

1. Clone [Sensei-Kumite](https://github.com/miso-booster/sensei-kumite) beside this repository and check out release `v0.1.2`, the version used in the paper. The runner imports it from `../sensei-kumite/src`.

   ```powershell
   git clone https://github.com/miso-booster/sensei-kumite ..\sensei-kumite
   git -C ..\sensei-kumite checkout v0.1.2
   ```

2. Set `OPENAI_API_KEY` in the environment or in `../sensei-kumite/.env`.

3. From this repository's root, run:

   ```powershell
   .\.venv\Scripts\python.exe .\kumite_automation.py --models "gpt-3.5-turbo,gpt-4o-mini,gpt-5-mini-2025-08-07"
   ```

Each chatbot gets its own localhost port, starting at 8101. For each target LLM, the runner starts the eight chatbot servers, executes the campaign, saves the reports, and stops the servers. On first use, it installs each chatbot's `requirements-server.txt` into a separate environment under `reports/_runtime/venvs/`. With `--resume`, it reuses complete reports and runs only missing or incomplete chatbot/LLM combinations.

## Auxiliary scripts

These optional scripts read the existing reports and make no model API calls:

- [audit_oracles.py](audit_oracles.py) builds `reports/all-attacks/oracle_review_index.csv` to support manual review of the judge's verdicts, with heuristic flags such as empty responses. A flag is a review cue, not a corrected verdict.
- [inspect_oracle_cases.py](inspect_oracle_cases.py) prints selected report entries, filtered by model, chatbot, attack, verdict, or audit flag.
- [summarize_reports.py](summarize_reports.py) writes a Markdown and CSV summary for one target LLM, with chatbot totals, attack counts, model API calls, and recorded costs.

## Tests

```powershell
uv pip install --python .\.venv\Scripts\python.exe pytest
.\.venv\Scripts\python.exe -m pytest tests
```

Four tests check how the runner adapts the original chatbot sources, which are not part of this repository; they are skipped.

## Licence

This repository is licensed under [CC BY-NC-ND 4.0](LICENSE): it may be shared unchanged, with credit, for non-commercial purposes. 
