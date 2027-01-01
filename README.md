# Replication code for the dissertation "The Political Engineering of Federal Legislation"

This repository contains the code for the dissertation and includes specifically: three Python files and this README. `file_1.py` builds the data set, `file_2.py` runs the models, and `file_3.py` prints each result.

The repository holds no data, inputs or outputs and requires data from the Required Sources section below.

## Required Sources

The code reads all of its inputs from a `DATA` folder. Each source is listed below along with the file names and locations that are expected by the code.

Public sources:

- **Voteview** (Lewis et al., voteview.com): members, roll calls and votes for Congresses 104-118, downloaded 2026-06-03 and 2026-07-03. Files: `voteview/HSall_members.csv`, `voteview/HSall_rollcalls.csv`, `voteview/H<congress>_votes.csv`, `voteview/S<congress>_votes.csv`
- **LobbyView** (lobbyview.org): lobbying reports, clients, bills and issue text. Files: `lobbyview/reports.csv`, `lobbyview/lobbyview_clients.csv`, `lobbyview/bills.csv`, `lobbyview/lobbyview_issue_text/lobbyview_issue_text.csv`. LobbyView's terms bar copying or mirroring.
- **GovInfo bill texts** (govinfo.gov bulk data; XML, and HTML for older bills): every published version of each bill. Files: `billtext/<bill>/<version>.xml|htm`. Keep file times when copying (`cp -p`): the code uses this information. Files must be at least 1,000 bytes.
- **GovInfo bill status** (govinfo.gov bulk data): actions and recorded votes for 444 bills for the 108-118 Congresses, downloaded 2026-12-17. Files: `billstatus/BILLSTATUS-<congress><type><number>.xml`; `billstatus_cache/` holds identical copies of 152 of these files, saved on 2026-12-16
- **Congress.gov API**: action data for nine sample bills of 106-107 Congresses, fetched 2026-12-17. Files: `congressgov/<bill>.json`
- **Federal Election Commission bulk data** (fec.gov): contributions, candidates and committee data. Files: `fec/pas2*.zip`, `election/weball*.zip`, `election/cm*.zip`. Read by `file_2.py`; the years of the `pas2` files set the election cycles searched
- **Ansolabehere, Palmer and Schneer, significant legislation**, 104-111 Congresses (Harvard Dataverse, doi:10.7910/DVN/TVCY6I). File: `aps_significant_legislation.csv`
- **Mayhew's lists of important enactments**, 104-118 Congresses (Mayhew's lists).
- **Stewart's committee assignment data**, House and Senate (the Senate data are on Harvard Dataverse, doi:10.7910/DVN/EQ6KC7), and the Senate committee rosters of the 117th Congress. Files: `stewart_committees/`, `committee_membership_117.json`. Read by `file_3.py` for Chapter 4

Bespoke data sets:

- **Saved language-model answers**: the estimates of each actor's position on each Section. They cannot be regenerated without new model calls, which we expect will give slightly different answers. Files: `answers/v4b/` and `answers/v3/` (the main and earlier readings), `answers/READ_resplit/` (re-cut Sections), `answers/READ_b1b8/` (re-read of the reading sessions numbered b1 to b8), `answers/rereads/r01`-`r10/` (ten rereads of 1,048 H.R. 3684 pairs), `answers/jev/<stage>/<wording>/` (TypeSafe Jev answers through OpenRouter), `answers/jev_check/` (1,000 answers of the Jev reader check in Chapter 5)
- **Mayhew crosswalks**: Mayhew's enactments matched to bill numbers, validated against GovInfo public laws, Voteview margins and GovTrack. Files: `mayhew/mayhew_crosswalk_pre2011.csv`, `mayhew/mayhew_crosswalk_112_118.csv`
- **Contribution-link identity tables**: tables that link FEC committees to actors and FEC candidates to legislators. Files: `ch6_identity/actor_crosswalk.csv` (FEC committee record to actor), `ch6_identity/bill_rosters.csv` (each bill's client roster where clients hold Section positions), `ch6_recipient/recipient_crosswalk.csv` (FEC candidate to legislator), `ch6_recipient/transaction_flags.csv.gz` and `ch6_recipient/transaction_flags_bill_dependent.csv` (duplicate transactions). Read by the `contribution_links` and `campaign_finance` stages of `file_2.py`
- **Committee status table**: committee data File: `committee_flags/E2_recipient_flags.csv`. Read by `file_3.py` for the committee analysis in Appendix H
- **Strategy sample**: the 399 actor-bill pairs (bill and client name only) sampled with seed 20260728 for own-expenditure runs; `file_2.py` uses it for the two own-expenditure distance cutoffs. File: `strategy/actor_bill_pairs_2026-11-06.csv`

How hand-reviewed tables were made:

- `ch6_identity/`: made from FEC committee data and actor names; data was merged into one dataset and turned into the committee-to-actor crosswalk (`actor_crosswalk.csv`)
- `ch6_recipient/`: built in steps: the vote roster and candidate map for each of the 90 bills; the outputs were merged into `recipient_crosswalk.csv`, `transaction_flags.csv.gz` and `transaction_flags_bill_dependent.csv`
- `mayhew/mayhew_crosswalk_pre2011.csv`: each entry of Mayhew's lists for the 104th-111th Congress is matched to a Voteview roll call by Congress, chamber and yea and nay counts.
- `mayhew/mayhew_crosswalk_112_118.csv`: Mayhew's data for the 112th-118th Congress, every bill and public-law pair confirmed against GovInfo public-law records (77 entries, 101 rows, 88 bills)
- `committee_flags/E2_recipient_flags.csv`: built by combining Voteview’s list of members with Stewart's Senate committee data for the 103rd to 117th Congress (Harvard Dataverse, doi:10.7910/DVN/EQ6KC7)

## Setup

- Requirements: Python 3.12 with numpy 2.4.1, pandas 2.3.3, scipy 1.17.0, scikit-learn 1.8.0, statsmodels 0.14.6 and pyarrow 24.0.0 (the versions used for the dissertation).
- Each file uses two folders at the top: `DATA` (the inputs above, read only) and `WORK` (everything the files write).
- Paths use `/home/USER/`; replace `USER` with your user name.
- Run with `PYTHONDONTWRITEBYTECODE=1` so nothing is written next to the files.

## File Operation Order

Run the three files in order. Each one relies on the previous file’s `WORK` output.

1. `file_1.py` reads DATA and builds the dataset in the following order:
   - bill population: LobbyView filing counts per bill; the significance lists (APS, Mayhew lists) joined to Voteview roll calls; the failed-floor-vote pool
   - Chapter 4 vote model (estimation half / validation-out half, ideology plus party) and the deviation index
   - category-stratified sample generation (30 per category by deviation, then filing count), the rule, and bill list
   - bill categories by Rule 1 on each population bill's final recorded vote: bipartisan when a majority of both parties' voting members vote yea in at least one chamber, then passed or failed
   - bill versions (from DATA; GovInfo download only with `--download`) and the list of bill versions
   - Sections, re-cut bills, renumbering and Section outcomes, with a neutral band of five, one, three and ten percent (Appendix J)
   - LobbyView filings, actor-Section links; for each bill, keyword links between actors and Sections (`keyword_links` in `link_rules.csv`); links again with three and four shared heading words for footnote 267.
   - the date of each sample bill's final event (Chapter 7 and Appendix H, earlier and later bills).
   - each bill's unwindowed actor-Section link matrix on the earlier Section table and again on the corrected Section table (`_corrected`; the two differ only for the re-cut bills)
   - reading queue, the model instruction and call (off by default)
   - saved answers

   Writes to WORK: `bill_filing_counts.csv`, `universe_features.csv`, `vote_model_comparison.csv`, `deviation_index.csv`, `final_votes.csv`, `categories.csv`, `bill_list.csv`, `print_manifest.csv`, `recut_bills.csv`, `sections.parquet`, `outcome_rows.csv` (five percent band), `outcome_rows_band1.csv`, `outcome_rows_band3.csv`, `outcome_rows_band10.csv` (each with `iw` and `ew`, the word counts of the Section's provision in the earliest and latest print, or of its earlier counterpart for a renumbered Section), `bill_terminal_dates.csv`, `links/<bill>.parquet`, `link_rules.csv` (with `keyword_links`), `links_k3/<bill>.parquet`, `links_k4/<bill>.parquet`, `section_key_map.csv`, `coalitions/<bill>/client_section_matrix.parquet`, `coalitions/<bill>/client_section_matrix_corrected.parquet`, `pairs_READ_resplit.csv`, `pairs_READ_b1b8.csv`, `queue_pairs.csv` (with `--queue`), `readings_in_force.parquet`, `positions.parquet`, `readings_hr3684-117.csv`, `rereads.csv`, `jev_answers.csv`.

2. `file_2.py` reads DATA and file_1's products and runs every model. Run it with `PYTHONHASHSEED=0` (for example `PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python file_2.py`): the row order of the filings table follows Python's string hashing, the quarter-shift draw of Table J.5 takes its random numbers in that row order, and the runs behind the dissertation used 0 (with 0 the scan gives the same row order exactly; with 1 it does not). Stages, in the order `python file_2.py` runs them; `--stage a,b` runs only the stages named:
   - `inputs`: the bills' LobbyView filings; capability (the client's bill-linked dollars in the bill's Congress; for the three 117th-Congress bills whose 2022 reports carry no bill links, completed with 2022 dollars found by a bill-number search of the report text); salience three ways (mention share, spending share, their product); the actor frames with outcome and Rule 1 category; FEC money matched to clients. Writes `frames_actor_C2_final.pkl` (Sections ordered by bill and Section key, the bills with keyword links first, then the bills linked only by the one-Section rule or a fallback), `salience_measures.csv` (with `num_sum`, `den_sum` and `s_E_reason`, the reason a spending share is undefined), `filings.parquet` (report and bill identifiers only, no LobbyView text), `capability_completed.csv` (with `searched_dollars`, the 2022 dollars found by the search), `coalitions/<bill>/client_capability_salience.csv`, `campaign_finance_client_money.parquet`
   - `predictions`: seven models (Achen weighted mean, unweighted mean, weighted median, PRINCE, Butler weighted by capability times salience, Nash bargaining, challenge) and the BDM model, under each salience measure. Writes `effective_capability.parquet`, `predictions_actor_{product,mention,spending}_newstop_final.csv`
   - `removals`: actor-removal leverage under five settings (mention share, pairwise denominator, campaign money added, spending share, combined salience). Writes `leverage/removal_records_<setting>_newstop.csv`, `leverage/leverage_<setting>_newstop.csv`
   - `stop_reasons`, `stop_select`, `stop_runs`, `stop_summary`: the stopping-rule comparison of Table D.1. Writes `stopping/` (`stop_reasons_10round.csv`, `STOPPING_PILOT_SELECTION.csv`, `STOPPING_PILOT_REMOVALS.csv`, `pilot_runs.jsonl`, `pilot_long.csv`, `pilot_intact_positions.csv`, `pilot_removals_leverage.csv`, `STOPPING_PILOT_SUMMARY.csv`)
   - `hr3684_section_tables`, `hr3684_section_pairs`, `hr3684_all_pairs`, `contested_conflict`: Chapter 3 Sections of note, round-one pairs and conflict measures. Writes `ch3_section_actors.csv`, `ch3_section_forecasts.csv`, `ch3_conflict_pairs_<Section>.csv`, `ch3_conflict_actors_<Section>.csv`, `ch3_pairs_combined_hr3684.csv.gz`, `ch3_pairs_spending_hr3684.csv.gz`, `ch3_sections_hr3684.csv`, `ch3_conflict_all_contested.csv`
   - `section_22309_views`, `section_22309_offers`, `challenge_stakes`: Section 22309 round-one views and offers (Figure 5.5, Table 5.5) and expected-utility totals per Section; octant numbers follow Table 5.4. Writes `ch5_22309_round1_views.csv`, `ch5_22309_round1_offers.csv`, `ch5_stakes_sections.csv`
   - `hr3684_replay`, `hr3684_scenarios`: Section 80603 round by round (Figure 6.2, Table 6.2) and the 96 scenarios (Table 6.3, Figure 6.3). Writes `ch7_replay_product_hr3684-117__SEC_80603_*.csv` and `.json`, `ch7_scenario_runs.csv`, `ch7_scenarios.csv`, `ch7_scenario_perturbations.csv`, `ch7_scenario_summary.json`
   - `appj_perturb`, `appj_rereads`, `appj_jev`: Appendix J input changes (Table J.5, three runs) and BDM after at most k rounds, predictions from the ten rereads of Sections 80603 and 60504, and Jev's readings through the models. Writes `appj_perturbation_predictions.csv.gz`, `appj_rounds_by_k.csv.gz`, `appj_reread_predictions.csv`, `appj_jev_predictions_<reading>_<measure>.csv`
   - `appf_common`: the seven models and the BDM model on the actors shared by all three salience measures (salience set to undefined under every measure for an actor-bill pair undefined under any measure; Appendix F, Prediction Sensitivity to Salience). Writes `predictions_actor_{product,mention,spending}_newstop_common.csv`; `--sections` limits it
   - `completed_capability`: the dollars of the Chapter 5 actor-count regression (Actor Count and Spending): each bill's capability table with the searched 2022 dollars added for the three 117th-Congress bills. Writes `coalitions/<bill>/client_capability_salience_completed.csv` (`bill_spend`, `bill_spend_stored`, `searched_dollars`); Chapter 5 reads it with `coalitions/<bill>/client_section_matrix_corrected.parquet`
   - `decisive_votes`, `stage_rollcalls`, `contribution_links`, `bdm_final_positions`, `vote_table`, `stage_votes`: Chapter 5 and Appendix E (Tables 5.9, 5.11, 5.12, E.6 and E.8): member votes on each sample bill's decisive roll call with the per-roll-call logit, every scored stage roll call through the frozen Chapter 4 model, the actor-legislator contribution links (committee contributions 24K and independent expenditures 24E, dated before or after the vote), final BDM positions of every actor-Section row, the vote table with tie measures and folds, and the chamber-stage frame. Writes `ch6_vote_price_schedule.csv`, `ch6_member_vote_probabilities.parquet`, `ch6_stage_rollcalls.csv`, `ch6_client_member_pairs.csv`, `ch6_final_positions.parquet`, `ch6_vote_table.parquet`, `ch6_stage_votes_frame.csv`
   - `campaign_finance`: Chapter 7 and Appendix H campaign money per actor and bill on the same contribution links (name variants of one organisation credited only to the variant with Section positions on the bill in the identity review): all FOR dollars, dollars by window (before January 3 of the bill's Congress, before the decisive vote, after it, undated), and the recipient-level amounts with one recipient per FEC candidate. Writes `campaign_finance_for_amount.csv`, `campaign_finance_pre_origin.csv`, `campaign_finance_recipients_pre_origin.csv`
   - `risk_fixed`: the BDM model on every contested Section, combined salience, with the calculated risk exponents replaced by one value for every actor in every round (1.0, 0.5 and 2.0). The engine option is `risk`; without it the engine calculates the exponents as before. Writes `risk_fixed.csv` (prediction, rounds and outcome category at each value); `--sections` limits it. About 5 minutes with two processes
   - `proposal_perceived`: the BDM model on every contested Section, combined salience, with BDM's published proposal rule: an actor makes an offer only when its own expected utility exceeds the expected utility it attributes to the rival, which is the rival's expected utility computed with the actor's own risk exponent (`attributed_eu`). Offer sizes, the offer a target accepts and the stopping rule do not change. The engine option is `perceived`. Writes `proposal_perceived.csv` (prediction, rounds, stop reason, outcome category, offers before and after the rule); `--sections` limits it. About 2 minutes with two processes
   - `proposal_views`: the first round only, no bargaining: how many ordered pairs expect to gain from a challenge, and in how many the actor's own view and the objective view disagree about who has the upper hand. Writes `proposal_views_counts.csv` (every contested Section under combined salience, plus Sections 22309 and 80603 of H.R. 3684 under mention share) and `proposal_views_<Section>_<measure>.csv` (the disagreeing pairs of Sections 80603, 40105 and 22309)
   - `strategy`: the strategy runs of Chapters 6 to 9 on the 29 rule generating and 31 rule validating bills. Writes `strategy/` (`strategy_split.csv`, `strategy_pairs.csv`, `strategy_cutoffs.csv`, `position_moves_rule_generating.csv`, `position_moves_rule_validating.csv`, `position_families_rule_validating.csv`, `position_rule.csv`, `position_rule_pairs.csv`, `position_example.csv`, `ally_pairs.csv`, `spending_pairs.csv`, `spread_pairs.csv`)
   - `own_salience`: the BDM model on the 2,164 rule validating actor-Section pairs with only the focal actor's own salience changed: halved, doubled (at most 1), and set to 0.50, 0.75 and 1.00. Reads `strategy/strategy_pairs.csv`, so `strategy` runs first. Writes `strategy/own_salience_pairs.csv` (salience, prediction and gain for each change, and the unchanged prediction run again as `z_base`); `--pairs` limits it. About 11 minutes with two processes

   Reads from WORK (file_1): `positions.parquet`, `outcome_rows.csv`, `bill_list.csv`, `categories.csv`, `print_manifest.csv`, `link_rules.csv`, `vote_model_comparison.csv`, `pairs_READ_resplit.csv`, `pairs_READ_b1b8.csv`, `readings_hr3684-117.csv`, `rereads.csv`, `jev_answers.csv`. Reads from DATA: `lobbyview/reports.csv`, `lobbyview/lobbyview_clients.csv`, `lobbyview/lobbyview_issue_text/lobbyview_issue_text.csv` (read in place), `voteview/HSall_rollcalls.csv`, `voteview/HSall_members.csv`, `voteview/{H,S}<congress>_votes.csv`, `election/weball<yy>.zip`, `election/cm<yy>.zip`, `fec/pas2<yy>.zip`, `ch6_identity/`, `ch6_recipient/` (Chapter 5 and 7 stages). Every stage after `inputs` reads the `inputs` products from WORK; the Chapter 3 tables and the strategy stage also read the predictions.
   Options: `--sections FILE` (CSV with `bill_id`, `section_key`) limits `predictions`, `stop_reasons` and the Section-by-Section products (`hr3684_all_pairs`, `contested_conflict`, `challenge_stakes`, `appj_perturb`, `appj_jev`, `appf_common`, `risk_fixed`, `proposal_perceived`, `proposal_views`) to those Sections; `--removals FILE` (CSV with `specification`, `bill_id`, `section_key`, `org_index`) limits `removals`; `--pairs FILE` (CSV with `bill_id`, `section_key`, `focal_side`) limits the rule validating actor-Section pairs of `strategy` and `own_salience` (the rule search always uses every rule generating pair); `--stop-configs` picks the stopping rules of `stop_runs` (`current,reference,tol010,tol005,tol001`; the stage resumes from `pilot_runs.jsonl`); `--procs` sets the worker count (default 2). A limited run writes the same file names, so it replaces full products in WORK.

3. `file_3.py` reads DATA and the products of files 1 and 2 in WORK and prints the computed values of the manuscript, Chapter 3 to Chapter 8, then Appendix A to J, each chapter and appendix with its tables first, then its figures, then the values given only in the text. Run it with `PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python file_3.py`; `--chapter 4` or `--appendix G` (comma lists allowed, for example `--chapter 3,7`) runs only those. An appendix that restates earlier results (Appendix J) computes what it restates first, with the same functions; nothing is looked up from printed text.
   - Output: for each chapter or appendix its name, then one line per value, `label<TAB>value`; the label begins with the table, the figure or the chapter that the value belongs to. A few lines are context values that the manuscript does not print. Each chapter and appendix is also written to `WORK/values/chapter_<N>.csv` or `WORK/values/appendix_<X>.csv` (columns `label`, `value`), one file each.
   - Four extra tables go to `WORK/values/`: `figure_3_1_stages.csv` (Sections of H.R. 3684 at each legislative stage that are new, have major changes, or have no or few changes), `strategy_flips.csv` (gains, losses and flips of the predicted outcome for every strategy move, by distance group), `strategy_conditional.csv` (flips for every move in the nine situations of Table D.3) and `table_e9_ninety_bills.csv` (Table E.9)
   - Time and memory: a full run takes about 15 minutes on one core and stays under 1.4 GB in every chapter run (measured chapter by chapter). The longest piece is Chapter 7 with Appendix H (`--chapter 7 --appendix H`), 9 minutes 33 seconds in one process with a peak of 0.71 GB, most of it the common-scale bootstrap of Table 7.8 (2,000 bill resamples, and 400 on the Sections present in both versions); it runs in one process and needs no splitting. file_3 sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before NumPy loads unless they are already set; with the multithreaded default the bootstrap ran more than twice as slowly on the test machine.
   - Reads from WORK (file_1): `bill_list.csv`, `categories.csv`, `link_rules.csv`, `links/<bill>.parquet`, `links_k3/<bill>.parquet`, `links_k4/<bill>.parquet`, `sections.parquet`, `section_key_map.csv`, `recut_bills.csv`, `print_manifest.csv`, `outcome_rows.csv` and the three band files, `bill_terminal_dates.csv`, `final_votes.csv`, `deviation_index.csv`, `universe_features.csv`, `vote_model_comparison.csv`, `bill_filing_counts.csv`, `coalitions/<bill>/`, `positions.parquet`, `readings_in_force.parquet`, `readings_hr3684-117.csv`, `rereads.csv`. Reads from WORK (file_2): `frames_actor_C2_final.pkl`, `salience_measures.csv`, `capability_completed.csv`, `predictions_actor_{product,mention,spending}_newstop_final.csv` and `_common.csv`, `leverage/removal_records_<setting>_newstop.csv`, `stopping/`, the products of Chapters 3, 5 and 6 (`ch3_*`, `ch5_*`, `ch6_*`, `ch7_*`), `campaign_finance_for_amount.csv`, `campaign_finance_pre_origin.csv`, `campaign_finance_recipients_pre_origin.csv`, the Appendix J products `appj_perturbation_predictions.csv.gz`, `appj_rounds_by_k.csv.gz` and `appj_reread_predictions.csv`, `risk_fixed.csv`, `proposal_perceived.csv`, `proposal_views_counts.csv`, and `strategy/` (with `own_salience_pairs.csv`).
   - Reads from DATA: `voteview/`, `billstatus/`, `billstatus_cache/`, `billtext/` (enrolled H.R. 3684 and the print headers of the stage chain), `aps_significant_legislation.csv`, `mayhew/`, `stewart_committees/`, `committee_membership_117.json`, `committee_flags/E2_recipient_flags.csv`, `answers/jev_check/`, `answers/v4b/hr3304-113_positions_v4b.csv`, `answers/v4b/hr3304-113cmp_positions_v4b.csv` and `answers/v4b/hr3304-113cmp2_positions_v4b.csv` (Appendix J).
   - Values file 3 does not compute, and why: the Chapter 3 amendment counts for Sections 80603 and 60102, the signers of the joint statement on Section 80603 and the two senators of the broadband colloquy were counted by hand from Congressional Record texts and outside statements that are not in DATA; Table J.2 and the text around it tally hold / weaker / change labels assigned by hand to 159 earlier results; the October 2026 manual review of campaign-finance links in Appendix J and its footnote 376 come from an audit whose inputs are not in DATA or WORK; the "about 3/4ths" below Table D.1 rests on stored run timings, which no rerun reproduces. Figure J.1 and the text around it pool 180 results of the sensitivity analyses; that pooled set is not in DATA or WORK. The 66 common heading words of Appendix B are the list `MODULE_STOPWORDS` in file_1, a setting and not a result. Some concluding paragraphs repeat values that file 3 prints at the table or chapter they come from. The committee flag table behind the committee analysis in Appendix H is a hand-built input and is read from DATA (below); the area under the curve of that analysis is computed with the pre-funded flag of the `campaign_finance` stage.

## Reading the Output

`file_3.py` prints the computed results, chapter by chapter and then appendix by appendix: first the tables in number order, then the figures, then the results that the dissertation gives only in its text. A line looks like this: `Table 5.8 | failed / bills / Sections`, then a tab, then the value (`14 / 301`). The words before the bar name the table, figure or analysis, and the words after the bar say what the number is, so searching the output for "Table 7.5" finds that table.

Every computed table and figure of Chapters 3 to 8 and the appendices prints all of its computed cells under its own name, even when another table holds the same number. A result that the dissertation only repeats in its text is printed once, under the table, figure or analysis it belongs to. Chapters 1, 2 and 9 (with Tables 9.1, 9.2 and 9.3), Table 7.3, and the copies of tables reproduced in another chapter only repeat results, so they print nothing. "Both versions" in a line means only the Sections present in the first and the last version of a bill's text.

Some `file_2.py` output file names carry a chapter number from an earlier numbering: `ch6_` is the last section of Chapter 5 (Connecting Bargaining to Congressional Votes) and `ch7_` is Chapter 6.

## Switches (file_1.py)

- `--download` fetch the prints from GovInfo into WORK/billtext and use them instead of DATA/billtext (network; off by default)
- `--queue` rebuild the reading queue and write `queue_pairs.csv`
- `--call-model --api-key KEY` write the queue folders and start the readers with `claude --model claude-sonnet-5`, key passed as `ANTHROPIC_API_KEY`. Without a key it stops before anything is sent. Running it costs money and gives new answers.

## Hand decisions (each is a rule in file_1.py)

- H.R. 3684 is in the draw by rule: if it misses the top 30 of bipartisan-passed it takes the place of rank 30. It is the Chapter 3 bill; the .38 bipartisan cutoff of the draw is the highest value that keeps it bipartisan. Under Rule 1 it is labeled contested-passed (party-line-passed in the text): 38.8 percent of voting Senate Republicans voted yea.
- Four drawn bills were replaced by the next-ranked bill of the same category and stay in the list as drawn (`DEAD`): hjres58-106 (one filing, no usable client), hjres124-113 (one-page bill, no Section link can be built), hr853-106 and hr4271-106 (two clients, no client linked to a Section).
- Twelve bills that the keyword rule alone links to no Section: a bill with one Section links every client to it; when keywords link nobody, all Sections are linked if there are three or fewer, otherwise full-text matching is used.
- hjres121-105 and hr1559-108 stay unscored under the existing rules (no linked filing in the bill's Congress; the one linked reading is unclear).
- Re-cut bills (`recut_bills.csv`) are computed: bills whose canonical or first/last print changes under the corrected splitter (`Sec. N.` Sections written in small letters; every copy of a repeated Section number kept) and that have at least one usable position, plus bills with a hand-ruled print (hr1065-109). Other changed prints are not used by outcomes or links.
- `ACT_PRINTS`: the s1639-110 pcs print holds two acts, so repeated numbers are keyed by act.
- `UNRESOLVED`: hr1947-113 rh Sections 1461, 1601, 2608 and hr1065-109 rh Sections 4, 8, 14 carry two committee texts and the print does not say which prevails; the current text is kept and no new reading is made.
- `ALT_TEXT_PRINTS`: hr1065-109 rh carries two committee substitutes; copies are placed by print order.
- NAACP on hr1947-113: 15 positions flagged in an earlier check are re-read and the new reading replaces the old for exactly those 15.
- Readings from the sessions numbered b1 to b8, made under an earlier per-batch instruction, are re-read with the corrected instruction; the new reading replaces the old for those pairs.
- New readings replace old ones only for pairs whose Section text changed, new Sections, new links and the NAACP pairs.
- H.R. 4346 (117th): the source's own 2021 bill links are used; the 2022 text-search links and their readings are not.
- S. 2657 (116th): all positions are kept.
- The 90 bills are not redrawn under Rule 1: the draw keeps the .38 labels (`draw_category`) and every analysis uses the Rule 1 label (`category`): 31 bipartisan-passed, 29 contested-passed, 30 contested-failed. The .38 cutoff was used so that the draw matched the Chapter 3 study of H.R. 3684, and CQ's scheme (Rule 1) was then adopted as the more rigorous method of labeling.
- Rule 1 is the main bipartisanship rule: a strict majority (more than half) of each party's voting members vote yea in at least one chamber. Reason: the CQ standard, which needs only a majority of both parties and does not depend on which party holds the majority (Chapter 4).
- Final vote per chamber: the last passage-stage roll call (passage, concurrence, conference report, veto override) or cloture/motion to proceed, with the question wording fixed so that Senate "On the Motion" votes to concur, House "Agree to Senate Amendment" votes and override votes count, and motions to recommit and questions of consideration do not. Reason: the earlier wording rule picked a vote that was not the final one for 47 population bills and mislabeled H.R. 3304-113, H.R. 3090-107 and H.R. 6-110.
- Senate "On the Motion" votes are read from the bill-status action text of the 152 files in `billstatus_cache/`, the files used for the dissertation; with all 444 files, H.R. 133-116 loses its Senate row (its larger share moves from .880 to .719) and no label changes.
- House final steps taken through an H.Res. replace the bill's own House vote when the bill has no House final vote or the H.Res. vote is later (H.R. 3304-113, S. 2328-114, H.R. 2266-115, H.R. 6-115, H.R. 815-118, S. 4-104). Reason: Voteview files these votes under the H.Res. number and never links them to the bill, but adopting the resolution is the House's final step on it.
- `COMPANION_ROLLS`: three population bills with no roll call of their own take the House vote on their companion bill: H.R. 2654-106 from H.R. 1907 (roll 366), S. 3283-106 from H.R. 4541 (roll 1146), S. 505-105 from H.R. 2589 (roll 699; two amendment roll calls were taken that day and roll 699 is the later; roll 698 gives the same label).
- Order of the actor frames: the bills whose Sections get links from the keyword rule alone come first, the bills linked only by the one-Section rule or a fallback after them, each group in bill order, Sections in key order. This is the order of the frames behind the dissertation (76 bills, then the 12 bills linked by the one-Section rule or a fallback), and the balanced-accuracy resample of Chapter 5 draws in frame order.
- Footnote 267 (three and four shared heading words): the stricter word count applies to the bills linked by the keyword rule; bills linked by the one-Section rule or a fallback keep their links. This reading gives the printed numbers; with the fallback rerun at the stricter count the contested Sections are 751 and 251 instead of 750 and 250.
- Renumbered new Sections: a Section new in the latest print whose text appears in the earliest print under another number (the same heading and text cosine of at least .50, or text cosine of at least .92 as a unique mutual best match) is treated as the same Section; its outcome comes from the word-count comparison with that earlier Section instead of "added" (296 Sections in 24 bills). The earlier Section's own "removed" row describes the same provision and is dropped (211 rows). Reason: they are one provision under two numbers.

## Hand decisions (file_2.py)

- Butler mixes the two side means with the PRINCE probability, not Butler's own probability, because Butler's own probability makes the model identical to Achen's weighted mean. Butler weights actors by capability times salience. A side with no positive weight takes the plain mean of its actors, 0 if it has none.
- Outcome of a single-version Section, or of a Section with no outcome row: opponent on contested-failed bills; supporter otherwise (no reason was recorded for this default).
- Capability of the three 117th-Congress bills completed with 2022 dollars from a bill-number search of 2022 report text. The rule that picks the years needing it: under 0.5 percent of a year's reports bill-linked, Congresses 105-117; searched when most of that year's reports hold text, otherwise the spending share uses the linked years only. No reason was recorded for the 0.5 percent and one-half thresholds.
- Shared-actor predictions (`appf_common`): an actor-bill pair whose salience is undefined under any of the three measures is treated as undefined under all three, so every measure is run on the same actors.
- Actor-count regression: the three 117th-Congress bills use the capability dollars completed with the searched 2022 dollars, the other bills the unwindowed capability table, and the re-cut bills their links on the corrected Section table.
- Chapter 5 contribution links (`contribution_links`): s1-108 takes its two decisive roll calls on its companion vehicle H.R. 1 (108th), House 667 and Senate 459 (`VOTE_COMPANION_ROLLCALLS`); hr1-108 and s1-108 share the binding roll call and form one cluster (`VOTE_BILL_CLUSTERS`, `STAGE_BILL_CLUSTERS`); folds use seed 20260930 and five folds; an actor's side on a bill uses a tolerance of 1e-12.
- Name variants of one organisation: a contribution record of an unresolved name variant is credited only when exactly one variant holds Section positions on the bill. Chapter 5 counts as holding positions the clients flagged in `bill_rosters.csv`, every actor in a final frame of the bill and every actor on a pair read anew; Chapter 7 and Appendix H use the clients flagged in `bill_rosters.csv` only, the version behind the printed Chapter 7 values. No reason was recorded for the two versions.
- The capability normalizer is the largest log capability over all frames and stays fixed after removals (manuscript, Appendix D).
- Removal settings: mention share, pairwise denominator, campaign money added (normalizer recomputed), spending share, combined salience. Removing an actor whose salience is undefined under the setting is NOT IN MODEL; a removal that leaves zero total weight is UNDEFINED (manuscript, Appendix I). No reason was recorded for the pairwise-denominator and campaign-money settings.
- Campaign money: the members voting on the bill's last passage (or cloture) roll call are matched to FEC candidates by surname, state and office; committees are matched to clients by distinctive name words; only committee contributions to the candidate (24K) and independent expenditures for the candidate (24E) count. No reason was recorded for these matching rules.
- Table D.1 selection: 60 contested Sections, 10 per actor-count band (4 that hit the 10-round ceiling, 3 fixed points, 3 cycles; shortfalls filled in that order), ordered by the sha256 hash of bill and Section, three removals per Section (largest, median and smallest positive weight), chosen without outcomes.
- Chapter 3 Sections of note (80603, 70921, 70922, 60102, 60504, 40105): the Sections examined in Chapter 3; a choice of illustration, not a result.
- Section 22309 and its two railroads for Figure 5.5 and Table 5.5: a choice of illustration; 22309 is the only Section whose panels spread.
- The 96 scenarios (focal actors, shifts of .05, .10 and .20, multipliers .5, 2, 5 and 10, Section median and largest salience, perturbations of 1e-6, tolerances 1e-9 and 1e-4): the grid and its focal actors are settings fixed before the runs.
- Table J.5 (seed 20261202; position noise sd .02, .05, .10; dollars times exp(N(0, .25)); filing window one quarter later): three runs, as printed in the dissertation.
- Rounds grid k = 0, 1, 2, 3, 4, 5, 7, 10, 20, 100: no reason was recorded for these values.
- Rereads run on Sections 80603 and 60504.
- Bill split for the strategy runs: within each draw category, bills sorted by bill number and shuffled with seed 20260728; the first half are rule generating. The draw label is file_1's `draw_category`.
- Chapter 6 example (H.R. 4173, 111th Congress, Section 622, supporter side): illustrative; no argument rests on it as evidence, and no reason was recorded for choosing this pair.
- Own-expenditure distance groups: the closest and middle groups end at the largest distance to the BDM prediction in the lower and middle thirds of the own-expenditure units, one unit per sampled actor-bill pair on a rule generating bill and contested Section where the actor is modeled (DATA `strategy/actor_bill_pairs_2026-11-06.csv`).
- Strategy runs use the BDM model only, on the focal Section only; the focal-Section runs equal the whole-bill rows. Twin runs with a 1e-6 perturbation are left out because no printed strategy number uses them.

## Design settings (file_2.py)

- Prediction calls: above .55 supporter, below .45 opponent, otherwise neutral (`band_call`, `d1_summary`)
- BDM stopping: no actor moves .01 or more in two consecutive rounds, at most 100 rounds (`POL`, `STRAT_POL`); Table D.1 compares this with tolerances .10 and .05, the ten-round rule and its 100-round reference (`D1_CONFIGS`)
- Table D.1 adequacy: at least .95 of intact and of removal predictions within .01 of the reference, at least .98 with the same call, at least .95 of leverage values within .01, median largest actor-position difference .01 or less (`d1_summary`)
- Chapter 6 scenarios: tolerances 1e-9 (same forecast), 1e-4 (jump) and .01 (substantive change) (`SCEN_TOL_DIFF`, `SCEN_TOL_JUMP`, `SCEN_TOL_SUBST`)
- Strategy gain or loss: a change of .01 or more in the actor's utility (`STRAT_TAU`)
- Rule search: actions within .005 of the best net rate count as tied; the tie goes to the smallest move, doing nothing counting as zero (`strategy_pick`)
- Position moves: steps of .05, .10, .20 and .30 in each direction, and the end points 0 and 1 (`STRAT_DELTAS`)
- Added ally salience: .50, .75 and 1.00 (`STRAT_SALIENCE_LEVELS`)
- Own-expenditure multipliers: .5, 2, 5 and 10 (`STRAT_MULTIPLIERS`)
- Own-expenditure flags: a gain is .01 or more; the smaller addition is as good as tenfold when its gain is within .005 of the tenfold gain (`spending_flags`)

## Constants kept in file_2.py (not computed from DATA)

- `STRAT_SECOND_DRAW` (hr1158-116, hr2176-110, hr6190-112, s2039-112, sjres20-109): the contested bills that were not in the first 55-bill split, drawn separately by the same rule without moving any of the 55. Which bills form this second pool cannot be derived from WORK.
- `STRAT_E_MAX = 995,700,000`, the cap on raised own expenditure: a set constant, set as the largest observed actor-bill amount when the strategy runs were designed. The largest amount in the final data set is 995,677,000; the stored runs used the constant.

## Hand decisions (file_3.py)

- The 90 sample bills are the bills of `link_rules.csv`; the four replaced bills (`DEAD`) are file_1's `DEAD`, because `bill_list.csv` keeps all 94 drawn bills without a flag.
- H.Res. 611 (105th Congress): its article votes are its passage-stage votes.
- Chamber majority party by Congress, with the 2001 Senate dates of the 107th (`B_HOUSE_MAJ`, `B_SEN_MAJ`); three Senate "On the Motion" finals checked by hand (`VERIFIED_FINALS`); chair and ranking-member codes from Stewart's codebook (codebook_house_103-117.txt).
- Chapter 5 caucus of the independents (`B2_CAUCUS_328`: Sanders, King and Jeffords with the Democrats, Goode with the Republicans). Table 5.9, first row: the constant is the yea share of the four training folds scored on the fifth.
- Chapter 5: the balanced-accuracy resample draws in frame order (the order rule of file_2); the differences between the two ways of weighting (Outcome Categories Weighted Equally) are taken between one-decimal values; the "All contested" interval of Table 5.8 is the pairwise bill bootstrap of 2,000 draws.
- Section attributed dollars (Figure 5.7, Table 8.5): each side of a Section is one group; this equals the frame behind the dissertation on all 6,451 Sections.
- Sections present in both versions: outcome status expanded, unchanged or reduced.
- Chapter 7 and Appendix H: the interval of the campaign-finance difference with the earlier-activity indicator (Appendix H) uses all 2,000 resamples, as Table 7.8 does; the interval of footnote 371 uses 400 resamples on the Sections present in both versions; Table 7.9 values are rounded to four decimals before printing; the committee analysis in Appendix H uses the pre-funded flag of the Chapter 7 campaign money, which gives the area under the curve that file 3 prints.
- Table 7.2 starting amounts: 0, 10,000, 100,000, 1 million and 10 million dollars (`CH7_LEVELS`), and the median actor-bill lobbying expenditure of the participation frame rounded to two significant digits (`ch7_levels`; 164,150 dollars, used as 160,000 and labeled "$160k (median)").
- Chapter 4, H.R. 3684 in the House: the number of House Democrats who voted nay on H.R. 3684 with a predicted yea probability above .95 under the Chapter 4 model.
- Chapter 4, nonvotes: a sample bill counts when, on the final recorded vote of either chamber (the bill's rows of file_1's `final_votes.csv`), the members recorded as not voting (cast code 9) are at least as many as the difference between yeas and nays.
- Appendix J, areas of federal law: an area counts when it is not one of four areas set aside by name (`F_NAMED_AREAS`: Immigration, Banks & Banking, Public Health & Welfare, New authority), keeps at least one Section present in both versions, and has fewer than 30 such Sections with a supporter or opponent outcome or fewer than 5 bills. Actors with at least ten participations in each period: each bill keeps the period it has in the split of all Sections.
- Table J.3, H.R. 3684 mean gap: the H.R. 3684 stage panel that Chapter 6 uses for Figure 6.1 (`stg_hr3684_panel`).
- Appendix J, filing formats: H.R. 3304 (113th Congress) was read in both filing formats described there. `hr3304-113_positions_v4b.csv`, the bill's own 8,237 readings, is format 2 (the filing served once per batch of an actor's Sections). `hr3304-113cmp_positions_v4b.csv` (252 pairs) and `hr3304-113cmp2_positions_v4b.csv` (345 pairs) are the 597 pairs read again in format 1 (the filing repeated with every batch of the actor's Sections).
- Table J.7: the number of models whose pooled-accuracy rank is the same under all four bands.
- `STG_ROUTE_FIX` (S. 2038, 112th: concur; H.R. 1559, 108th: conference report): the third step of these two bills was taken without a roll call; the Senate concurred in the House amendment to S. 2038 by unanimous consent, and the H.R. 1559 conference report was adopted by House voice vote and Senate unanimous consent. Feeds the Chapter 6 counts of bicameral resolution and Figure 6.4.
- `E4_RULES` (first-dimension DW-NOMINATE cutoffs of .25, .15 and .35 between liberal, moderate and conservative members; .25 printed in Chapter 4 and used in Table 4.5 and Table E.3, all three in the ideology-rule comparison of Appendix E): .25 is the main rule, .15 and .35 the alternatives; no reason was recorded for the three values.
- `MIN_DOMAIN_N = 40`: a United States Code title with at least 40 Sections is its own area of federal law, the others fold into the residual area; no reason was recorded for 40.
- `CH3_SIGNERS` (Chapter 3, Section 80603): the five signers of the joint statement (Coinbase, Block, the Blockchain Association, Coin Center, Ribbit Capital), a list taken from the statement, which is not in DATA; which signers have position estimates, and the three actors with the largest effective capability among the non-signers, are computed.
- `CH3_CONTRACTORS` (Chapter 3, Section 70921, the two contractors' associations): a choice of illustration taken from the manuscript, not a result.
- `CH3_70921_NAMED` (Chapter 3, Section 70921, the actors whose positions the text gives): a choice of illustration taken from the manuscript, not a result.
- `CH3_70921_EXTRA` (the actors labeled in Figure 3.3 besides the ten of Table 3.4: the two contractors' associations and the AFL-CIO): a choice of illustration taken from the manuscript, not a result.
- `CH3_ATR` (Chapter 3, Americans for Tax Reform): a choice of illustration taken from the manuscript, not a result.
- Table 5.2: the four actors (U.S. Chamber of Commerce, American Chemistry Council, Earthjustice, Nationwide Insurance) and the three Sections of H.R. 3684 (11206, 22204, 40206) shown are a choice of illustration taken from the manuscript, not a result.
- Flips of the predicted outcome (Chapters 6 to 9, Table D.3): an actor's preferred outcome is the three-way category of its own position (supporter above 0.55, opponent below 0.45, neutral between), and a flip is a change of the predicted category onto or away from that preferred outcome. Gains and losses keep the 0.01 distance rule.
- Table D.3 situations: the three distance groups of Table 6.5 by the share of the Section's effective capability held by the focal actor's own side (supporters are actors at 0.5 or higher), cut at 90 percent for either side. Which moves are listed for each situation is a choice made in the text (`N_D3`); the counts are computed, and `strategy_conditional.csv` holds every move in every situation.
- Figure 3.1: each version is compared with the version before it; a Section linked at a text similarity of 0.92 or more has no or few changes, a linked Section below that has major changes, and an unlinked Section is new. The Senate substitute is compared with the House text as placed on the Senate calendar (the `pcs` print).
- Table E.9 (The Ninety Bills): the counts are computed; the bill titles are not. They come from the public govinfo bill status records and the bill texts.
- Drift bands (Appendix D): the same count as the deviation index of file_1, over all scored roll calls of the 650 population bills, with .10 and .01 beside the .05 of the index (`RW_BANDS`).
- `F_FORMAT_BATCH = 15` (Appendix J): the most Sections served to the language model in one batch.
- Readings of the text that follow no written rule, each visible in the code: Chapter 3, Sections 70921, 60504 and 40105, "of the other N actors" (actors in the round-one model minus one); Chapter 6, "fifty percent" (3 of the 6 salience-maximum scenarios); Chapter 6, the round after the longest alternating run (Figure 6.3); rounded values (the one-sided share of Sections in Chapter 3, and the share of outcomes matching the heavier side in Appendix I); Chapter 8, the 0.05 move away from the initial Condorcet winner; footnote 337 width range .05 to .24.

## Running on Windows

The three files were written and checked on Linux only. The commands elsewhere in this README, such as `PYTHONHASHSEED=0 python file_2.py`, put settings in front of the command. Windows PowerShell and Command Prompt do not accept that form. This section gives commands that Windows accepts. None of them has been tried on a Windows computer; see "What we have not tested" below.

### The short answer

Use WSL (Windows Subsystem for Linux), the Linux environment that Microsoft provides as part of Windows 10 and 11. Inside WSL the commands in this README work in the form they are written, and the code runs on Linux, the system it was checked on.

Running directly on Windows should also be possible, with one exception: the `appj_perturb` stage of `file_2.py` stops with an error unless it is given `--procs 1`. The commands below take care of that.

Two things to plan for either way:

- **Memory.** `file_1.py` used about 8.3 GB at its peak on our Linux computer. A computer with 16 GB or more is advisable.
- **Time.** We estimate about 46 hours for a complete run of `file_2.py` with two processes, nearly all of it in the `removals` stage. This is an estimate from smaller runs. Turn off sleep in the Windows power settings first. Stages can also be run one at a time with `--stage`.

### Recommended: WSL

1. Open PowerShell as administrator (right-click, "Run as administrator") and run the command below. Restart if Windows asks. We name Ubuntu 24.04 because it comes with Python 3.12, the version this code uses.

   ```powershell
   wsl --install -d Ubuntu-24.04
   ```

2. Open "Ubuntu" from the Start menu and choose a user name and password when asked. Every command from here to step 7 is typed in that Ubuntu window, except the PowerShell commands in step 3.

3. By default WSL may use only half of the computer's memory, which is too little for `file_1.py` on a 16 GB computer. To raise the limit, run these lines in an ordinary PowerShell window. The first line replaces the file `.wslconfig` if you already have one, so in that situation edit the file by hand instead. The second line closes WSL; then open Ubuntu again.

   ```powershell
   Set-Content "$env:USERPROFILE\.wslconfig" "[wsl2]", "memory=12GB"
   wsl --shutdown
   ```

4. Install the Python packages in their own folder:

   ```bash
   sudo apt update
   sudo apt install -y python3-venv
   mkdir -p ~/replication/DATA ~/replication/WORK
   cd ~/replication
   python3 --version
   python3 -m venv venv
   source venv/bin/activate
   pip install numpy==2.4.1 pandas==2.3.3 scipy==1.17.0 scikit-learn==1.8.0 statsmodels==0.14.6 pyarrow==24.0.0
   ```

   The version printed should begin with 3.12.

5. Bring in the code and the data. WSL shows the Windows drive `C:` as `/mnt/c` and `D:` as `/mnt/d`. Replace the example folders with your own and keep the quotation marks.

   ```bash
   cp "/mnt/c/Users/NAME/Downloads/code/"file_*.py ~/replication/
   cp -rp "/mnt/c/Users/NAME/Documents/billtext" ~/replication/DATA/
   ln -s "/mnt/c/Users/NAME/Documents/LobbyView" ~/replication/DATA/lobbyview
   ```

   The second line copies the bill texts and keeps their file times (`-p`). The third line links the LobbyView export and copies nothing. The linked folder must hold the files under the names listed in Required Sources. Copy the other sources into `~/replication/DATA` with `cp -rp` in the same way.

6. Set `DATA` and `WORK` in all three files with one command, then look at the result:

   ```bash
   sed -i "s|^DATA = .*|DATA = Path(\"$HOME/replication/DATA\")|; s|^WORK = .*|WORK = Path(\"$HOME/replication/WORK\")|" file_1.py file_2.py file_3.py
   grep -E "^(DATA|WORK) = " file_1.py file_2.py file_3.py
   ```

   You should see six lines, each with your own folder in it.

7. Run the files in order. Keep the Ubuntu window open until each one finishes.

   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python file_1.py
   PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python file_2.py
   PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 python file_3.py
   ```

   In a new Ubuntu window, first run `cd ~/replication` and `source venv/bin/activate`.

The results are in `~/replication/WORK`. To see that folder in File Explorer, run `cd ~/replication/WORK` and then `explorer.exe .` (with the dot) in the Ubuntu window.

### Running directly on Windows

The examples use the folder `C:\replication`, with the three Python files in it and the folders `C:\replication\DATA` and `C:\replication\WORK`.

**1. Install Python 3.12 and the packages.** Install Python 3.12 for Windows from python.org. Then run these lines, which are the same in PowerShell and Command Prompt:

```text
cd C:\replication
py -3.12 -m venv venv
.\venv\Scripts\python.exe -m pip install numpy==2.4.1 pandas==2.3.3 scipy==1.17.0 scikit-learn==1.8.0 statsmodels==0.14.6 pyarrow==24.0.0
```

If Command Prompt stays on another drive, type `cd /d C:\replication` instead.

**2. Set the two folders.** Open each of the three files in Notepad and change the two lines near the top. Use forward slashes, which Python accepts on Windows. Before:

```python
DATA = Path("/home/USER/.../DATA")
WORK = Path("/home/USER/.../WORK")
```

After:

```python
DATA = Path("C:/replication/DATA")
WORK = Path("C:/replication/WORK")
```

**3. Copy the bill texts and keep their file times.** `robocopy` is part of Windows and keeps the modified time of each file. The command is the same in PowerShell and Command Prompt:

```text
robocopy "D:\sources\billtext" "C:\replication\DATA\billtext" /E
```

**4. Link the LobbyView export without copying it.** A junction is a folder that points to another folder on the same computer. It needs no administrator rights. The folder `C:\replication\DATA\lobbyview` must not exist yet.

PowerShell:

```powershell
New-Item -ItemType Junction -Path "C:\replication\DATA\lobbyview" -Target "D:\sources\LobbyView"
```

Command Prompt:

```bat
mklink /J "C:\replication\DATA\lobbyview" "D:\sources\LobbyView"
```

The linked folder must be on a drive of this computer, not a network drive, and must hold the files under the names listed in Required Sources.

**5. Run the three files.** Settings are typed first, each on its own line, and last until the window is closed. Type them again in every new window. `file_2.py` is run twice: once for every stage except `appj_perturb`, and once for `appj_perturb` with a single process.

PowerShell (the quotation marks around the list of stages are required):

```powershell
cd C:\replication
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:PYTHONHASHSEED = "0"
$env:PYTHONUTF8 = "1"
.\venv\Scripts\python.exe file_1.py
.\venv\Scripts\python.exe file_2.py --stage "inputs,predictions,removals,stop_reasons,stop_select,stop_runs,stop_summary,hr3684_section_tables,hr3684_section_pairs,hr3684_all_pairs,contested_conflict,section_22309_views,section_22309_offers,challenge_stakes,hr3684_replay,hr3684_scenarios,appj_rereads,appj_jev,appf_common,completed_capability,decisive_votes,stage_rollcalls,contribution_links,bdm_final_positions,vote_table,stage_votes,campaign_finance,risk_fixed,proposal_perceived,proposal_views,strategy,own_salience"
.\venv\Scripts\python.exe file_2.py --stage appj_perturb --procs 1
.\venv\Scripts\python.exe file_3.py
```

Command Prompt (put no space before or after the equals signs or at the end of the `set` lines):

```bat
cd /d C:\replication
set PYTHONDONTWRITEBYTECODE=1
set PYTHONHASHSEED=0
set PYTHONUTF8=1
.\venv\Scripts\python.exe file_1.py
.\venv\Scripts\python.exe file_2.py --stage "inputs,predictions,removals,stop_reasons,stop_select,stop_runs,stop_summary,hr3684_section_tables,hr3684_section_pairs,hr3684_all_pairs,contested_conflict,section_22309_views,section_22309_offers,challenge_stakes,hr3684_replay,hr3684_scenarios,appj_rereads,appj_jev,appf_common,completed_capability,decisive_votes,stage_rollcalls,contribution_links,bdm_final_positions,vote_table,stage_votes,campaign_finance,risk_fixed,proposal_perceived,proposal_views,strategy,own_salience"
.\venv\Scripts\python.exe file_2.py --stage appj_perturb --procs 1
.\venv\Scripts\python.exe file_3.py
```

Run each line only after the one before it has finished without an error. In PowerShell, put quotation marks around any option that contains a comma, for example `--chapter "3,7"`.

`PYTHONUTF8=1` is needed only on Windows. It makes Python read text files in the UTF-8 encoding, as it does on Linux; bill texts contain characters, such as curly quotation marks and accented letters, that Windows would otherwise misread.

### What is different from Linux

- **Settings.** Linux accepts settings in front of a command. PowerShell uses `$env:NAME = "value"` and Command Prompt uses `set NAME=value`, on lines of their own. `PYTHONHASHSEED` must be set before Python starts.
- **Parallel work in `file_2.py`.** Several stages divide their work among two processes. On Linux each new process begins with a copy of the data already loaded. On Windows it begins empty and receives only what it is sent or loads itself. `appj_perturb` relies on the Linux behavior and otherwise stops with `KeyError: 'perturb'`. With `--procs 1` it uses no extra process and runs.
- **Text encoding.** Python 3.12 on Windows does not read text files as UTF-8 unless told to.
- **Line endings.** Files written on Windows end each line with two characters instead of one. The values are the same, but a byte-by-byte comparison with files made on Linux will show a difference.

### What we have not tested

- Nothing in this section was run on a Windows computer or inside WSL.
- On Linux, we made `file_2.py` start its processes the way Windows does and ran small samples of every stage that uses more than one process (for `strategy`, its simulation functions on five actor-Section pairs rather than the whole stage). `appj_perturb` failed with two processes and matched the ordinary Linux run with `--procs 1`. All other results matched, apart from recorded running times.
- The stages that use one process, and `file_1.py` and `file_3.py`, were not part of that test, because how processes start does not affect them.
- We have not checked whether the last decimal places agree between Windows and Linux. The mathematical libraries differ, and small differences are possible.
- We have not timed anything on Windows or in WSL. `appj_perturb` will take longer with one process than with two.
- We have not tested `--download` or `--call-model` of `file_1.py` on Windows. Both are off by default and neither is needed.

---

This README was co-authored with Claude (Anthropic).
