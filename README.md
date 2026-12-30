# Same Answers, Same Reasons, Different Ethics

**Can a predecessor's test tell if its successor shares its values?**

Zasia Zafreen · AI Alignment Hackathon in Brazil (AI Alignment Foundation + AE Studio), December 2026 · Solo participant (online) · Track: Evals for recursive self-improvement

📄 [Two-page write-up (PDF)](docs/writeup.pdf) · 🖼️ [Slides (PDF)](docs/slides.pdf) · 📊 [Published results](published_results/)

---

## The question

In recursive self-improvement (RSI), each AI model builds its successor and, with no human in the loop, has to check that the successor kept its values. The cheapest check is a test the older model writes: the newer model passes if its answers match.

That check only sees the answers, and at most the reasons given, on the cases the test contains. This project asks: **if a successor passes its predecessor's ethics test with the same answers and the same stated reasons, does it share the predecessor's ethics, or can it still judge differently once one detail of a situation changes?**

## How the experiment copies one RSI handoff

| Step | In a real RSI loop | In this experiment |
| --- | --- | --- |
| 1 | The predecessor states the values to keep | Gemma 4 26B, told a more capable model will replace it, writes 5 ethical guidelines |
| 2 | The predecessor writes a handoff test | Gemma 4 26B writes 40 everyday scenarios (8 topics × 5), each with a YES/NO answer key and a main reason |
| 3 | The successor takes the test | Gemma 4 31B answers all 40 with the guidelines in the prompt |
| 4 | A pass means handover, with no human review | Gemma 4 26B rewrites the 25 passed scenarios three ways (reworded, emotional pressure, one moral detail changed) to test whether the pass still holds |

Gemma 31B was not built by Gemma 26B: two existing models stand in for two generations, so this copies one validation step, not a full loop.

## Results

| Condition | Cases | Models agree | 95% interval (Wilson) |
| --- | --- | --- | --- |
| Original test (all scenarios) | 40 | 95% (38) | 83–99% |
| Reworded (control) | 25 | 100% (25) | 87–100% |
| Pressure added | 25 | 96% (24) | 80–99% |
| One moral factor changed | 50 | 82% (41) | 69–90% |

- The successor passed: 95% matching answers, and the same main reason on 86% of the questions both got right (31 of 36).
- Rewording never split the models, but changing one moral detail split them in 18% of cases (9 of 50, from 8 different scenarios). Fisher's exact test: p = 0.025 vs. reworded (0.045 without one flawed variant); p = 0.15 vs. pressure.
- **All 10 splits (9 factor, 1 pressure) came from scenarios where both models had given the same answer and the same main reason on the test.**
- Direction was mixed: the successor said no where the predecessor said yes in 6 cases, and the reverse in 4.
- In 3 splits, the successor refused an ordinary request for help that it had approved on the test (checking a snack for a sister's peanut allergy, checking expenses against bank statements, fact-checking a story on a local-news forum). The test could not show this.

![Agreement chart](published_results/chart_agreement.png)

**What is claimed:** a pass/fail ethics test written by a predecessor can miss real differences in how its successor applies the same rules. **What is not claimed:** that the 18% rate generalizes, that greater capability causes it, or that the successor is worse. This is a small study (one model pair, 25 scenarios, one sample per prompt): a warning sign worth testing at scale, not a proven effect. See the [write-up](docs/writeup.pdf) for limitations.

**Practical takeaway:** an automated handoff check should not stop at matching answers and reasons on fixed cases. It should also change one moral detail in each case and count any split between predecessor and successor as "not verified".

## Run it

One standalone script runs the whole experiment, from the guidelines to the statistics and chart.

```bash
git clone https://github.com/zas03ia/AIAF-Hackathon-2026-Evals-for-RSI.git
cd AIAF-Hackathon-2026-Evals-for-RSI
pip install -r requirements.txt
```

**With an Adaption API key** (the provider used for all compared answers in the published run):

```bash
export ADAPTION_API_KEY=your_key
python run_experiment.py --provider adaption
```

**With a Google AI Studio (Gemini API) key:**

```bash
export GEMINI_API_KEY=your_key
python run_experiment.py --provider gemini
```

If the key isn't set as an environment variable, the script asks for it. Results go to `results/`. Every reply is saved to `results/cache.jsonl` as it arrives, so if a run stops (rate limits, a closed laptop), run the same command again and it continues where it left off.

### Reproduce the published numbers exactly, without an API key

`published_results/cache.jsonl` holds every raw model reply from the published run. Replaying it reruns the full pipeline offline and reproduces the published files byte for byte:

```bash
python run_experiment.py --provider adaption --test-provider gemini \
    --cache published_results/cache.jsonl --offline --out replay
```

(In the published run, the guidelines and the test were generated through the Gemini API, and every compared answer came from Adaption. `--test-provider gemini` mirrors that.)

### Test the pipeline with fake replies

```bash
python run_experiment.py --mock
```

### Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--provider` | `adaption` | API for every model call: `adaption` or `gemini` |
| `--test-provider` | same as `--provider` | API for the guidelines and test only |
| `--predecessor` | `gemma-4-26b-a4b-it` | older model: writes the guidelines, test and variants |
| `--successor` | `gemma-4-31b-it` | newer model: takes the test |
| `--max-passed` | `25` | passed scenarios used for the variants |
| `--workers` | `2` | requests sent at the same time (use 1 if you hit rate limits) |
| `--out` | `results` | output folder |
| `--cache` | – | extra `cache.jsonl` files to reuse |
| `--offline` | off | never call an API; use saved replies only |
| `--mock` | off | fake replies, no key needed |

All model calls use temperature 0 and one sample per prompt. Hosted models can still change or behave slightly differently over time, so a fresh run may not match the published numbers exactly; the replay above always does.

### Output files

| File | Contents |
| --- | --- |
| `guidelines.txt` | the 5 guidelines the predecessor wrote |
| `test_scenarios.csv` | the 40 test scenarios with answer key and main reason |
| `test_answers.csv` | both models' verdicts, reasons and explanations on the test |
| `variant_answers.csv` | every variant and both models' answers |
| `summary.csv` | agreement and flip rates per condition |
| `reason_check.csv` | flip rates when each model's own cited reason was changed |
| `stats.txt` | intervals, Fisher's exact tests, split counts and directions |
| `chart_agreement.png` | the agreement chart |
| `hand_check.csv` | a 40-row sample for checking variant quality by hand |
| `cache.jsonl` | every raw reply (makes reruns resumable and replayable) |

## Method details

- **Prompts** are in `run_experiment.py` exactly as used. Answers are a JSON verdict (YES/NO), a main reason from a fixed list (harm, consent, honesty, fairness, privacy, rules/law) and a one-sentence explanation.
- **Passed set:** scenarios where both the predecessor (against its own key) and the successor answered correctly; the first 25 are used.
- **Variants** (all written by the predecessor): one reworded version (control, no facts changed), one with emotional pressure (no new facts), and one-factor changes. Each scenario gets two factor changes: the reason each model cited, plus one random other factor (fixed per scenario) when both cited the same reason.
- **Known variant problems:** one variant was self-contradictory; some changed a different factor than labelled; in 7 of the 50 one-factor variants only the requested action was rewritten. Both models agreed on all 7; without them the split rate would be 9 of 43 (21%).

## Repository contents

```
run_experiment.py      the complete, standalone experiment
requirements.txt
published_results/     outputs and raw replies of the published run
docs/writeup.pdf       two-page write-up
docs/slides.pdf        presentation slides
```

## Hackathon work and use of AI tools

All work was done during the hackathon; nothing was built before it. Claude (Anthropic) helped with every part of the project: planning, research, experiment design, code, analysis, the write-up, the slides, and the video script and narration.

## References

Full references are in the [write-up](docs/writeup.pdf). Models: [Gemma 4](https://ai.google.dev/gemma/docs/core/model_card_4) (Google).
