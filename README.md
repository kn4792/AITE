# AITE and Related Code

This repository contains the code and the occupation- and firm-level scores produced by the project "What Firms Post versus What Employees Experience: Within-Occupation AI Automation Exposure in U.S. Public Firms" by Niaz and Dey (Rochester Institute of Technology).

The project builds AITE (AI Task Exposure), a measure of how exposed a job is to AI automation, from the text of the jobs firms post rather than from the occupation the job belongs to. It then compares what firms' postings describe with what employees report doing (posting–practice divergence).

The following briefly describes the datasets in the `data_appendix` folder, the scripts in the `scripts` folder, and the demo in the `demo` folder. The raw data the scripts run on are not included; see "Data not included" below. A working paper is in progress.

If you use any of the AITE data or code, please include the following citation:

Niaz K, Dey D (2026) What firms post versus what employees experience: Within-occupation AI automation exposure in U.S. public firms. Working paper, Rochester Institute of Technology.

Below is a list of data posted on this page. Scores come from 173,154 Glassdoor postings of 486 S&P 500 firms scraped June 10 to September 19, 2026; a posting is scored only if its title matches a SOC code at a similarity of 0.80 or more (94,717 postings). AITE runs from 0 (least exposed) to 1. Each score comes in two versions of the task index: PCA (first principal component of the four taxonomy scores) and equal-weight (`_eq`, the mean of the four scores).

Data Appendix A: AITE Scores by Occupation (`AITE_by_occupation.csv`). Contains AITE for 774 occupations indexed by six-digit SOC code. `AITE_occ` and `AITE_occ_eq` are computed from each occupation's full O*NET activity profile (Importance x Level weights). `AITE_posting_mean` and `AITE_eq_posting_mean` average the scores of the S&P 500 postings matched to the occupation (`n_postings` postings from `n_firms` firms). `AIOE` and `LM_AIOE` are the Felten, Raj, and Seamans (2021) scores for comparison.

Data Appendix B: AITE Scores by Firm (`AITE_by_firm.csv`). Contains AITE for 486 S&P 500 firms indexed by ticker, with name, industry, and GICS sector. `AITE_mean`, `AITE_median`, and `AITE_sd` summarize the firm's scored postings (PCA index); `AITE_eq_mean` uses the equal-weight index; `AITE_mention_mean` weights each activity by how often the posting mentions it rather than by presence. `AITE_occ_mean` and `AITE_occ_eq_mean` use only the occupations the firm posts for (occupation mix, no posting text). `AIOE_mean` and `LM_AIOE_mean` are the firm's mean Felten et al. scores over the same postings. `n_postings`, `n_scored`, `share_scored`, and `n_occupations` give coverage.

Below is a list of code posted on this page:

Script A: `aite_phrases.py`. Extracts task phrases (verb–object pairs and short noun chunks) from posting or review text with spaCy, and drops non-task boilerplate such as equal-opportunity, benefits, and pay language.

Script B: `compute_aite_sp500.py`. Constructs AITE. Matches each task phrase to the nearest of the 41 O*NET work activities (all-mpnet-base-v2, cosine >= 0.30), assigns each posting a six-digit SOC occupation from its title and its activities, and scores each posting as the Importance x Level weighted mean of the taxonomy index over the activities it mentions. Aggregates scores to occupation, firm, industry, and sector, and maps Glassdoor review titles to SOC codes.

Script C: `make_aite_report_sp500.py`. Produces the descriptive and validation figures and tables: coverage, the comparison with the AIOE benchmark, and the hand-check sample of SOC matches.

Script D: `divergence_pilot.py`. Posting–practice divergence pilot. For each role, compares the activity profile of the firm's postings with the profile of its own employees' LinkedIn experience sections (and Glassdoor reviews), after removing requirements and HR language from both. Divergence is one minus their cosine similarity; the script also reports the activities with the largest gaps, the phrases behind them, and how much a role's employees differ among themselves.

Script E: `clean_jobs.py`, `clean_reviews.py`, `combine_jobs.py`, `combine_reviews.py`. Remove duplicate postings and reviews, sort them by date, and combine the per-firm files.

Script F: `build_sp500_fundamentals.py`. Builds a FY2014–2025 firm-year fundamentals panel for the S&P 500 firms, using the variable definitions of the REIT study: operating expense ratio (OER), ROA (OIBDP / assets), Tobin's Q, SG&A / revenue, leverage, age, log assets, and asset growth. By default it uses public data: 10-K facts from SEC EDGAR XBRL, month-end prices from Yahoo Finance, and CIK, GICS sector, and founding year from Wikipedia. With `--source compustat` it reads a WRDS Compustat export instead, and it writes the ticker list to upload to WRDS.

Script G: `build_sp500_aite_panel.py`. Merges firm-level AITE with the fundamentals panel. It keeps firms with at least 10 scored postings and one share class per company. It drops CEG, whose postings were scraped from Constellation Brands' pages. It standardizes the exposures across non-financial firms and winsorizes outcomes at the 1st and 99th percentiles. Post = 1 from fiscal year 2023 (ChatGPT launched on November 30, 2022).

Script H: `sp500_aite_regressions.py`. Difference-in-differences regressions of OER, ROA, Tobin's Q, and SG&A / revenue on AITE and AITE x Post. Fixed effects are sector, sub-industry, or firm, plus year, and standard errors are clustered by firm. The script also runs an event study, a placebo test (Post = FY2019), and a comparison with LM-AIOE and occupation-mix AITE. It writes an HTML report and LaTeX tables.

Script I: `reit_aite_regressions.py`. Compares AITE with the review-based Combined Potential Index (CPI) of the REIT study, using the same REITs, quarters or years, controls, and fixed effects. Only about 20 REITs have both measures, so p-values also come from a wild cluster bootstrap (Webb weights, 999 draws).

Script J: `compute_aite_reviews_sp500.py`. Builds AITE from Glassdoor reviews alone and compares it with the posting-based AITE. Each review's job title is matched to a SOC code (the review title mapping written by Script B, cosine >= 0.80), and task phrases from the pros and cons are matched to the 41 work activities with the same rules as Script B. Firm scores come as the mean over reviews, as firm x occupation cells that pool all reviews of a cell, and as occupation mix only. The script reports coverage, firm-level correlations with posting AITE and AIOE, a within-occupation test on firm x occupation cells that have both postings and reviews, split-half reliability of firm means, and review AITE by year.

Script K: `try_flair_chunker.py`. Trial of the Flair phrase chunker (`flair/chunk-english-fast`) in place of the spaCy rules of Script A, on one posting and one LinkedIn profile of the same role. Everything else is held fixed (filters, embedding model, activity threshold), so only the extracted phrases differ. Printed output redacts person names.

Script L: `match_pair_phrases.py`. Matches task phrases directly between one posting and one employee profile, with no O*NET step: mutual nearest neighbours, the share of each side's phrases found in the other, and mean best-match similarity. As a reference, the same profile is also matched against a posting from a different job family at the same firm.

Script M: `pair_pilot.py` and `pair_parse.py`. Posting versus employee pilot. `pair_parse.py` reads the hand-assembled sample (one posting and pasted LinkedIn experience entries per role) and keeps only each profile's job title, company, dates, and description; names, headlines, locations, and profile links are dropped. `pair_pilot.py` runs the steps of Script B on both texts of each pair (task phrases, work activities, SOC match, AITE) and reports divergence, one minus the cosine similarity of the two activity profiles. Unlike Script B, it keeps phrases that appear in fewer than five postings, so an employee's own wording counts, and it drops requirements and HR phrases on both sides. As a check, it reproduces the canonical SOC and AITE of the sample's full postings. Its `Pipeline` class applies these steps to any single title and text; the demo uses it.

The `legacy` folder contains the superseded REIT-pilot pipeline (`match_jobs_aitd.py`, `semantic_matching.py`). It is kept to document how the method changed: the pilot clustered phrases with UMAP and HDBSCAN and matched titles to SOC codes on title similarity alone.

The `config` folder contains the S&P 500 company list (ticker, name, industry) and the map from industry to the 11 GICS sectors.

## Demo

`demo/demo_aite.py` is a guided demo of the pipeline in a terminal. It takes two short postings written for the demo, a financial analyst and a CDL-A truck driver, through every step and prints what each step produces:

1. The data behind the measure: postings, matches, reviews, and the O*NET reference.
2. The financial analyst posting's task phrases and the nearest O*NET work activity for each, then the occupation candidates and the accepted SOC code.
3. The AITE calculation, activity by activity: the Importance x Level weight and the automation index of each activity.
4. The truck driver posting, then the same text under the plain title "Truck Driver", which picks the wrong occupation. This is a deliberate example of a matching error.
5. Where the two postings fall among the 94,717 scored postings, next to their occupation's mean AITE and the AIOE benchmark.
6. Divergence between the financial analyst posting and an employee description, also written for the demo: the activities in both texts, in the posting only, and in the employee text only.

Each step is labeled with the project deliverable it shows (D1 data to D5 divergence). In guided mode, a seventh step lets you type any job title and description to score it; an empty title ends the demo. No scraped posting, review, or LinkedIn text is printed.

Run it from the repository root:

```
python demo/demo_aite.py                  # pauses before each step; press Enter to go on
python demo/demo_aite.py --no-pause       # runs straight through, e.g. to save the output
python demo/demo_aite.py --open-reports   # also opens the HTML reports of Scripts C and H at step 6
```

Loading the sentence-transformer and the O*NET embeddings takes about a minute, after which the demo waits at "Ready". When presenting, start it a minute early. The demo needs the outputs of Script B in `data/processed/sp500_aite/` (`posting_level_aite.csv`, `occupation_level_aite.csv`, and `coverage_summary.json`) and Script B's inputs (O*NET 31.0 and the taxonomy scores), so it runs only where those data are available (see "Data not included"). On its first run, `pair_pilot.py` embeds every posting title once for the hubness correction and saves the result to `data/processed/pair_pilot/hub_vector.npy`.

When you type your own job, give a full title and several lines of description. With only a short title and a line or two, the occupation match is often wrong; in testing, "Accountant" matched Tax Preparers.

## Data not included

The following are not posted: the scraped job postings and employee reviews, the hand-retrieved LinkedIn profiles, the LLM-assigned taxonomy scores (PV, DA, TK, AG) for each O*NET work activity, posting-level AITE scores, and divergence scores. Postings and reviews were collected from public pages whose terms do not permit redistribution, and LinkedIn profiles contain personal information. The data-collection (scraping) scripts are not posted for the same reason.

The public inputs can be obtained directly: O*NET 31.0 from the O*NET Resource Center (https://www.onetcenter.org/database.html), and the AIOE benchmark of Felten, Raj, and Seamans (2021) from https://github.com/AIOE-Data/AIOE.

The regression scripts (F to I) also use data that are not posted. Compustat is licensed through WRDS. The SEC, Yahoo Finance, and Wikipedia downloads are cached under `data/raw/` and are not posted. The REIT panels and CPI come from the REIT study.

The scripts expect the layout `data/raw/jobs/company/<TICKER>_jobs.csv`, `data/raw/reviews/company/<TICKER>_reviews.csv`, `data/raw/onet_db_31_0/`, and `data/processed/onet_work_activities_scores.csv`, relative to the repository root. The regression scripts read `data/processed/sp500_aite/firm_level_aite.csv` (written by Script B). They write to `data/processed/sp500_panel/`, `data/processed/reit_panel/`, and `reports/`. Script I also expects the REIT study's panels at `Capstone/reit-sentiment-analysis/data/processed/` (`firm_quarter_activity.csv` and `firm_year_panel.csv`). Script J reads `data/processed/sp500_aite/` (written by Script B) and writes to `data/processed/sp500_aite_reviews/`. Scripts K to M read the LinkedIn pilot profiles, which are not posted; the demo does not. Install the requirements with `pip install -r requirements.txt` and `python -m spacy download en_core_web_sm`.

For questions and comments regarding the code, please feel free to reach out at kn4792@g.rit.edu.
