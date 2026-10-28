# AITE and Related Code

This repository contains the code produced by the project "What Firms Post versus What Employees Experience: Within-Occupation AI Automation Exposure in U.S. Public Firms" by Niaz and Zhang (Rochester Institute of Technology).

The project builds AITE (AI Task Exposure), a measure of how exposed a job is to AI automation, from the text of the jobs firms post rather than from the occupation the job belongs to. It then compares what firms' postings describe with what employees report doing (posting–practice divergence).

The following briefly describes the scripts in the `scripts` folder. The data the scripts run on are not included; see "Data not included" below. A working paper is in progress.

If you use any of this code, please include the following citation:

Niaz K, Zhang H (2026) What firms post versus what employees experience: Within-occupation AI automation exposure in U.S. public firms. Working paper, Rochester Institute of Technology.

Below is a list of code posted on this page:

Script A: `aite_phrases.py`. Extracts task phrases (verb–object pairs and short noun chunks) from posting or review text with spaCy, and drops non-task boilerplate such as equal-opportunity, benefits, and pay language.

Script B: `compute_aite_sp500.py`. Constructs AITE. Matches each task phrase to the nearest of the 41 O*NET work activities (all-mpnet-base-v2, cosine >= 0.30), assigns each posting a six-digit SOC occupation from its title and its activities, and scores each posting as the Importance x Level weighted mean of the taxonomy index over the activities it mentions. Aggregates scores to occupation, firm, industry, and sector, and maps Glassdoor review titles to SOC codes.

Script C: `make_aite_report_sp500.py`. Produces the descriptive and validation figures and tables: coverage, the comparison with the AIOE benchmark, and the hand-check sample of SOC matches.

Script D: `divergence_pilot.py`. Posting–practice divergence pilot. For each role, compares the activity profile of the firm's postings with the profile of its own employees' LinkedIn experience sections (and Glassdoor reviews), after removing requirements and HR language from both. Divergence is one minus their cosine similarity; the script also reports the activities with the largest gaps, the phrases behind them, and how much a role's employees differ among themselves.

Script E: `clean_jobs.py`, `clean_reviews.py`, `combine_jobs.py`, `combine_reviews.py`. Remove duplicate postings and reviews, sort them by date, and combine the per-firm files.

The `legacy` folder contains the superseded REIT-pilot pipeline (`match_jobs_aitd.py`, `semantic_matching.py`). It is kept to document how the method changed: the pilot clustered phrases with UMAP and HDBSCAN and matched titles to SOC codes on title similarity alone.

The `config` folder contains the S&P 500 company list (ticker, name, industry) and the map from industry to the 11 GICS sectors.

## Data not included

The following are not posted: the scraped job postings and employee reviews, the hand-retrieved LinkedIn profiles, the LLM-assigned taxonomy scores (PV, DA, TK, AG) for each O*NET work activity, and all AITE and divergence scores. Postings and reviews were collected from public pages whose terms do not permit redistribution, and LinkedIn profiles contain personal information. The data-collection (scraping) scripts are not posted for the same reason.

The public inputs can be obtained directly: O*NET 31.0 from the O*NET Resource Center (https://www.onetcenter.org/database.html), and the AIOE benchmark of Felten, Raj, and Seamans (2021) from https://github.com/AIOE-Data/AIOE.

The scripts expect the layout `data/raw/jobs/company/<TICKER>_jobs.csv`, `data/raw/reviews/company/<TICKER>_reviews.csv`, `data/raw/onet_db_31_0/`, and `data/processed/onet_work_activities_scores.csv`, relative to the repository root. Install the requirements with `pip install -r requirements.txt` and `python -m spacy download en_core_web_sm`.

For questions and comments regarding the code, please feel free to reach out at kn4792@g.rit.edu.
