# AITE and Related Code

This repository contains the code and the occupation- and firm-level scores produced by the project "What Firms Post versus What Employees Experience: Within-Occupation AI Automation Exposure in U.S. Public Firms" by Niaz and Zhang (Rochester Institute of Technology).

The project builds AITE (AI Task Exposure), a measure of how exposed a job is to AI automation, from the text of the jobs firms post rather than from the occupation the job belongs to. It then compares what firms' postings describe with what employees report doing (posting–practice divergence).

The following briefly describes the datasets in the `data_appendix` folder and the scripts in the `scripts` folder. The raw data the scripts run on are not included; see "Data not included" below. A working paper is in progress.

If you use any of the AITE data or code, please include the following citation:

Niaz K, Zhang H (2026) What firms post versus what employees experience: Within-occupation AI automation exposure in U.S. public firms. Working paper, Rochester Institute of Technology.

Below is a list of data posted on this page. Scores come from 173,154 Glassdoor postings of 486 S&P 500 firms scraped June 10 to September 19, 2026; a posting is scored only if its title matches a SOC code at a similarity of 0.80 or more (94,717 postings). AITE runs from 0 (least exposed) to 1. Each score comes in two versions of the task index: PCA (first principal component of the four taxonomy scores) and equal-weight (`_eq`, the mean of the four scores).

Data Appendix A: AITE Scores by Occupation (`AITE_by_occupation.csv`). Contains AITE for 774 occupations indexed by six-digit SOC code. `AITE_occ` and `AITE_occ_eq` are computed from each occupation's full O*NET activity profile (Importance x Level weights). `AITE_posting_mean` and `AITE_eq_posting_mean` average the scores of the S&P 500 postings matched to the occupation (`n_postings` postings from `n_firms` firms). `AIOE` and `LM_AIOE` are the Felten, Raj, and Seamans (2021) scores for comparison.

Data Appendix B: AITE Scores by Firm (`AITE_by_firm.csv`). Contains AITE for 486 S&P 500 firms indexed by ticker, with name, industry, and GICS sector. `AITE_mean`, `AITE_median`, and `AITE_sd` summarize the firm's scored postings (PCA index); `AITE_eq_mean` uses the equal-weight index; `AITE_mention_mean` weights each activity by how often the posting mentions it rather than by presence. `AITE_occ_mean` and `AITE_occ_eq_mean` use only the occupations the firm posts for (occupation mix, no posting text). `AIOE_mean` and `LM_AIOE_mean` are the firm's mean Felten et al. scores over the same postings. `n_postings`, `n_scored`, `share_scored`, and `n_occupations` give coverage.

Below is a list of code posted on this page:

Script A: `aite_phrases.py`. Extracts task phrases (verb–object pairs and short noun chunks) from posting or review text with spaCy, and drops non-task boilerplate such as equal-opportunity, benefits, and pay language.

Script B: `compute_aite_sp500.py`. Constructs AITE. Matches each task phrase to the nearest of the 41 O*NET work activities (all-mpnet-base-v2, cosine >= 0.30), assigns each posting a six-digit SOC occupation from its title and its activities, and scores each posting as the Importance x Level weighted mean of the taxonomy index over the activities it mentions. Aggregates scores to occupation, firm, industry, and sector, and maps Glassdoor review titles to SOC codes.

Script C: `make_aite_report_sp500.py`. Produces the descriptive and validation figures and tables: coverage, the comparison with the AIOE benchmark, and the hand-check sample of SOC matches.

Script D: `divergence_pilot.py`. Posting–practice divergence pilot. For each role, compares the activity profile of the firm's postings with the profile of its own employees' LinkedIn experience sections (and Glassdoor reviews), after removing requirements and HR language from both. Divergence is one minus their cosine similarity; the script also reports the activities with the largest gaps, the phrases behind them, and how much a role's employees differ among themselves.

Script E: `clean_jobs.py`, `clean_reviews.py`, `combine_jobs.py`, `combine_reviews.py`. Remove duplicate postings and reviews, sort them by date, and combine the per-firm files.

The `legacy` folder contains the superseded REIT-pilot pipeline (`match_jobs_aitd.py`, `semantic_matching.py`). It is kept to document how the method changed: the pilot clustered phrases with UMAP and HDBSCAN and matched titles to SOC codes on title similarity alone.

The `config` folder contains the S&P 500 company list (ticker, name, industry) and the map from industry to the 11 GICS sectors.

## Data not included

The following are not posted: the scraped job postings and employee reviews, the hand-retrieved LinkedIn profiles, the LLM-assigned taxonomy scores (PV, DA, TK, AG) for each O*NET work activity, posting-level AITE scores, and divergence scores. Postings and reviews were collected from public pages whose terms do not permit redistribution, and LinkedIn profiles contain personal information. The data-collection (scraping) scripts are not posted for the same reason.

The public inputs can be obtained directly: O*NET 31.0 from the O*NET Resource Center (https://www.onetcenter.org/database.html), and the AIOE benchmark of Felten, Raj, and Seamans (2021) from https://github.com/AIOE-Data/AIOE.

The scripts expect the layout `data/raw/jobs/company/<TICKER>_jobs.csv`, `data/raw/reviews/company/<TICKER>_reviews.csv`, `data/raw/onet_db_31_0/`, and `data/processed/onet_work_activities_scores.csv`, relative to the repository root. Install the requirements with `pip install -r requirements.txt` and `python -m spacy download en_core_web_sm`.

For questions and comments regarding the code, please feel free to reach out at kn4792@g.rit.edu.
