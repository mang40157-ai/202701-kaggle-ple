# A harness tuned on one task and one small model transferred to neither

Commit: `{{SHA}}`
Repository: https://github.com/mang40157-ai/202701-kaggle-ple
Stage 2 model: `google-cloud/gemini-4-hydrogen` · Dev runs: local `gemma4:26b` (4-bit, Ollama) and `{{SECOND_MODEL}}` · Paid API calls: none

**Headline.** I spent a week raising one dev task from 0.00 to 0.77. Then I switched off the code that did it, and the score went back to 0.00. That code, about 2,900 lines, had learned the task, not engineering: on the next two tasks the same harness scored 0.04 and 0.00. The limits I had set for the small model had the same flaw. Pointed at a gateway that behaves as the organizers document for a reasoning model, the harness produced no file at all. I removed the task-specific code, rebuilt the harness around what every task shares, and report below what that is worth.

## 1. What an engineering agent has to do here

A PLE task is a project folder of about 60 files: drawings, specifications, spreadsheets, letters, some of them superseded. The agent must find the governing requirements, design something that meets them, and file it in an exact format. Scripts or an LLM judge then score the files. For the scripted design tasks, each item scores `0.4p + 0.6·G·O'`: `p` is the share of requirements met, `G` is 1 only if every mandatory requirement is met, and `O'` is how close the cost comes to the best possible. One broken safety rule caps the item at 0.4. A file that cannot be parsed scores 0.

## 2. The harness

![Figure 1](figures/fig1_architecture.png)
*Figure 1. One task. Blue: the harness's own steps. Only the work loop and the final summary call the model.*

- **Prepare, without a model call.** The harness lists the files, extracts units and output paths, and reads the *output contract*: the JSON keys, sheets, columns and drawing layers that the task's own templates and instruction demand.
- **Work loop.** The model plans and calls tools: shell, files, an exact unit converter, a calculator that evaluates every expression twice, a picture viewer for drawings and scanned pages, and the task's MCP servers.
- **Submission check.** After every write, the archive is compared with the contract. Empty sheets, empty drawings, placeholders and product codes that appear in no project document are sent back to the model.
- **Budgets follow the model family, never the task.** A small open-weight model gets 40 calls, 2,800 output tokens and an early push to write. A reasoning model gets 300 calls, 32,000 tokens and no push.

A test fails the build if a dev task's name, document codes or values appear in the shipped code.

## 3. Failures that taught something

### 3.1 The 0.77 that was not real

`cooling-water-flush-plan` asks for a plan to flush and treat eight pipe circuits. The local model wrote short, mostly empty tables. I added checks one by one, then "repair" templates that recomputed the tables from the project documents.

| Single runs, 40 calls each | Score | Valid package |
|:--|--:|:--|
| Cooling task, repair on | 0.770 | yes |
| Cooling task, same commit, repair off | 0.000 | no |
| `roof-deck-design`, same commit | 0.014 | yes |
| `seismic-diaphragm-shear`, three commits later | 0.000 | no |

In the run that first reached 0.35, the repair had written 51 of the 53 plan rows. Of the 41 graded runs in my logs up to then (`reports/run-history.csv`), 30 were on this one task, and 23 of the 29 dev tasks had never been graded. Each step looked like progress because I measured it on the task I was fixing. An earlier warning went unread: six small tasks I wrote myself had averaged 0.83, and the first official one scored 0. The lesson is procedural: **a change counted only when it was measured on tasks it was not written for.** From then on I ran batches, not single tasks.

### 3.2 A strong model fails on a weak model's limits

Before changing the Stage 2 model, I built a stand-in gateway from the kit's documentation and ran the unchanged harness against it. Three separate faults each led to zero files:

| Fault | What the harness did | Effect |
|:--|:--|:--|
| Hidden reasoning is paid from the output limit | capped output at 2,800 tokens | every reply empty |
| A tool call must return with its thought signature | rebuilt the message without it | HTTP 400 |
| Every tool call needs an answer | answered the first eight only | HTTP 400 |

Nothing in the local runs hinted at this, because the local server forgives all three. "Model-agnostic" was a claim I had never tested. These cases now run in the test suite. They are simulated: I have not called the real endpoint with dev data.

### 3.3 Zero for a missing key

On `seismic-diaphragm-shear` the model designed something and filed it, yet the record lacked five required keys, so nothing was graded. The exact keys were in the task's `templates/` folder. At least six of the twelve dev tasks that ask for an archive ship templates or schemas like this. A small model may never open them, so the harness now reads them first. This is the opposite of the repair code: it supplies no values, only the names the task itself demands.

{{WRITE: one or two sentences on what the batch showed for these six tasks, before and after}}

### 3.4 Where the dev tasks fail

![Figure 3](figures/fig3_dev_failures.png)
*Figure 3. Dev score by task and configuration, with the cause read from each log.*

I ran {{N_RUN}} of the 29 dev tasks. The other {{N_MISSING}} are mainly tasks with MCP servers, whose images need about 17 GB of disk and up to 12 GB of memory; my machine gives Docker 16 GB in all. They are omitted, not estimated.

{{OUTCOME_TABLE}}

{{WRITE: the two or three most common causes, each with one concrete example}}

## 4. One task beside an engineer's workflow

`roof-deck-design` asks for a steel roof deck: which profile, thickness and fastening pattern, where each changes, at the lowest installed cost.

| A licensed engineer | What the agent did |
|:--|:--|
| Establishes the design basis from the governing criteria and the site record | Used a ground snow load of 30 psf; the project record gives 63 psf. Took default importance and exposure factors |
| Selects a deck and fastening listed in the manufacturer's catalogue | First chose a combination the catalogue does not contain. Twelve of 28 checks could not even be evaluated |
| Lays out zones around openings and snow drifts | Drew one zone across a framed roof opening |
| Draws the plan | Filed an empty 35-byte drawing |
| Records each requirement with its source | Listed three |

The harness caught two of these without knowing anything about roofs: the drawing had no entities, and the fastener code appeared in no project document. Sent back once, the model reread the catalogue and chose a listed pattern. Eleven of 28 checks then passed, at a cost within 4% of the best possible. The score still rose only from 0.014 to 0.043, because a requirement counts only if the register cites it, and the register had three rows.

I then required more register rows. The model wrote ten, and in the same run changed the fastening pattern and lost three checks it had passed. The score did not move. **Where its reasoning held up, it was looking something up; where it failed, it had to notice that a number was needed at all.** Format checks fix the first kind of error. They do not create the second kind of judgement, which is the main reason I changed the model.

## 5. Two models

{{CONFIG_TABLE}}

*Means over the {{N_SHARED}} tasks that every configuration ran. Local runs cost nothing; the cost column prices their tokens at the competition's fixed rates.*

{{WRITE: which change helped both models, which helped one, and how tokens differ}}

**Why Hydrogen for Stage 2.** The organizers' leaderboard gives `gemma-4-26b` at most 0.053 on the dev set across seven harnesses, well below the 0.138 a finalist needs. It gives Gemini 4 Hydrogen up to 0.502, at $3.82 per task in the cheapest harness to reach that. I chose it on that evidence and on the protocol tests in 3.2, not on dev runs of my own.

## 6. Score against compute

![Figure 2](figures/fig2_score_vs_cost.png)
*Figure 2. Mean dev score against mean compute per task, on the tasks every configuration ran.*

For the small model, more budget was not the limit. At one commit, 40 calls of at most 1,600 tokens scored 0.000 on the cooling task, because 18 replies were cut off; half as many calls of 2,800 tokens scored 0.153. Room to finish a thought mattered more than the number of attempts. Beyond that, two runs of `roof-deck-design` with 30 and 34 calls and 0.45 and 0.52 million tokens scored the same 0.043. {{WRITE: where the batch shows the plateau, and the headroom that remains}}

## 7. What to trust, and what not to

- Dev scores come from single runs. Differences on one task are not evidence; I compare means over the same tasks.
- Tasks scored by an LLM judge were judged by {{JUDGE}}, the same small model that did the work, so those scores are provisional. The kit's result files still print its default judge's name.
- Files in `artifacts/` were produced by the local model at the commits listed in the ledger, not by the Stage 2 model.
- The scripted dev graders are public. While developing, I read the code and reports of those for the cooling and roof tasks. The harness never reads a grader, and the code that profited from that reading is the code I removed.

**Reproduce:** `python3 local/run_dev_batch.py` runs the tasks and writes one ledger. `local/make_figures.py` and `local/writeup.py` draw the figures and fill every table here from it. The harness was written with AI coding assistants and reviewed by me.
