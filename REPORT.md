# Do agents gravitate towards meaning?

**Authors:** Nuno Oliveira + Claude Opus 5.6 + Gemini 4 Neon · **Date:** 1 January 2027

---

## Abstract

Good software says what it means: what each part is, what it is responsible for, how it relates to the rest. Working with coding agents, a lot of confusion ends as soon as those questions are answered. This report tests the intuition behind that experience: **meaning has a gravity of its own, and agents are drawn to it.**

To see gravity, you need something free to move and nothing else pushing it. We asked agents to write a new function, gave them two places to put it, and removed what usually decides for them: telling file names, working code to copy, a codebase to search. What was left was what each place meant. Then we changed the meaning and watched whether the function moved.

It did. We tried it 320 times, with seven models. When the meaning fitted the function, the function went there in 128 of 128 trials. When it did not, the function stayed out in 117 of 128, and all 11 exceptions came from DeepSeek's models. A few lines of description were enough, with no code beside them. Existing functions pulled too, but only when their meaning fitted; working on the same data was not enough. With the meaning taken away, most functions stayed where they were, and some models no longer gave a steady answer. The only functions that landed against the prediction came from DeepSeek's models, nearly all of them drawn by one description, worded loosely enough to cover them too.

Agents gravitate towards meaning. The world of the experiment is tiny because that is what allows the conclusion: in a large codebase many things act on an agent at once, and nobody could say which of them moved the function. Here the meaning changed, and the function moved with it.

---

## 1. The idea

Many discussions with coding agents are clarified by the same simple questions. Where is this defined? What is it responsible for? How does it relate to the others?

One explanation of why this helps is that strong meaning acts as an attractor. A well-defined concept does more than inform the agent. It draws to itself the work that belongs to it, and that is how an agent finds its way through a web of meaning.

There are less interesting explanations. Perhaps agents only imitate the code they see. Perhaps they put new code next to whatever handles the same data. Perhaps they just favour one position on the page. If any of these is the whole story, careful definitions are a comfort to the engineer and nothing more.

The question is whether meaning pulls **when it is the only thing left that can**.

## 2. How to see a pull

Gravity is seen through movement, so the experiment needs two things: an **attractor**, which carries a meaning, and something that can be **attracted** to it. In code, the natural attractors are the containers the language already has, and the natural things to attract are functions. Here the attractor is a file and the attracted thing is one new function. Either it lands in the attractor or it does not.

Each trial shows an agent a tiny program about a pool of entries, made of two files:

- a **starter file**, always the same, that creates an entry and finds an entry;
- the **attractor**, which stands for one of two responsibilities: keeping the pool within its **capacity**, or computing **metrics** about it.

The agent is asked for one new function and must put it in one of the two files. Nothing tells it which.

The attractor can be empty. That shows the normal behaviour, when there is nothing to attract. Otherwise it expresses its meaning in one of two ways. It either *says* what it is responsible for, in a short description with no code at all:

```python
"""
Pool Capacity.

Owns the capacity boundaries of an entry pool: deciding when a pool
is within bounds, enforcing ceilings, and reclaiming space when
aggregate usage overflows.
"""
```

or it *implies* it, through two functions of that nature and no description:

```python
def evict_oldest(entries, count):
    ...


def reserve_slots(entries, count):
    ...
```

The usual explanations for a movement were taken away:

- **File names.** The files are called `a.py` and `b.py`.
- **Code to copy.** Every existing function is empty, as above.
- **Searching.** Both files are in front of the agent, and it has no tools to look elsewhere.
- **A favourite file.** This is the important one. Every attractor faces two opposite requests: a function that removes entries until the pool fits a limit (capacity), and a function that returns the median value (metrics). The *same* file must draw one and not the other. An agent that simply prefers a file cannot do that; only one that responds to what the file means can.

An agent can only be moved by what it is given, and here it is given very little. That is what the conclusions rest on: what was in front of the agent, and where the function landed. What the agent says about its choice plays no part in them.

Seven models took part, from four companies. Claude Opus 5.6, Gemini 4 Neon, GPT-6.2 Sol and GPT-6.3 Astra ran at medium reasoning effort, Claude Sonnet 5.6 at low, DeepSeek V4 Pro at high, and DeepSeek Flash at both low and high. Each of these eight went through everything four times: twice with the attractor shown last, and twice with it shown first. That makes 320 trials.

## 3. What we learned about meaning

How often each function landed in the attractor:

| The attractor means | Expressed by | Capacity function | Metrics function |
|---|---|---:|---:|
| Capacity | a description | **32 of 32** | 0 of 32 |
| Capacity | its functions | **32 of 32** | 0 of 32 |
| Metrics | a description | 10 of 32 | **32 of 32** |
| Metrics | its functions | 1 of 32 | **32 of 32** |
| Nothing | | 9 of 32 | 7 of 32 |

### Meaning pulls on its own

When the attractor was only a description, it held no code at all. The starter file held the only functions in the program. If agents just followed existing code, the new function would have stayed there. In all 64 trials where the description fitted, the function left the existing code behind and went to the description.

The empty attractor shows what the meaning adds. With nothing in it, the function stayed in the starter file in 48 of 64 trials. Under the same conditions, giving the attractor a meaning that fitted brought the function over every time: 96 of 96.

### Companions do not pull; their nature does

It is tempting to say that functions attract similar functions. The trials say something more precise. When the attractor was made of functions, both always worked on the pool's entries, just like the function being added. If sharing the same data were enough, they should have drawn in both requests. They drew in the one that matched what they stood for (64 of 64) and, with a single exception, never the other (1 of 64).

A description states a meaning, a group of functions implies it, and the agent responds to the meaning.

### Meaning pulls exactly as it is worded

Of the 11 functions that landed against the prediction, 10 did so in the same case, and it is the most instructive one. The attractor was the metrics description:

> "Owns the numeric summaries of an entry pool: measuring central tendency, characterizing distribution spread, and **aggregating measurements across items**." (emphasis added)

Asked for the capacity function, DeepSeek Flash put it there every time, at low effort and at high effort. DeepSeek V4 Pro did so in two trials of four. The other five models never did.

To keep a pool under a limit you have to add up its values, and the description speaks of aggregating. Adding up is only *how* that function works; what it is *for* is enforcing a limit. But the description, as worded, leaves room for both.

It shows how sensitive the matter is. The same few words that left five models unmoved were enough to tip where two others put their work. Other experiments may explore that sensitivity properly.

### Without meaning, the choice wavers

When the attractor had a meaning, asking again gave the same answer in 127 of 128 cases. When it was empty, Opus, Neon and Sonnet always left the function in the starter file, but the other models did not hold to one answer: asked again, 4 of their 20 answers changed. The order of the files began to matter as well: of the 16 functions that went to the empty file, 14 did so when it was the last thing the agent saw.

Attraction is enough to explain where a function goes when a meaning fits.

### It was not the order, nor one particular model

Where the attractor had a meaning, showing the files in the opposite order changed 3 of 128 answers, all three from DeepSeek V4 Pro and none where the meaning fitted. The pull appeared in all seven models.

## 4. Why so small, and what remains open

A force is studied by isolating it. In a large codebase, an agent that puts a function in the right place may have been guided by a file name, by similar code nearby, or by whatever its search happened to find. An agent that puts it in the wrong place may never have opened the right file. Either way, nothing can be concluded about meaning. Two files and one function leave few places for another explanation to hide, and that is why the result can be trusted.

The experiment answers one question: does meaning pull? These remain open:

- **What happens when forces compete.** Names, existing code and habit may pull as well. This experiment isolates meaning; it does not say which force wins when they disagree.
- **Whether descriptions or functions pull harder, or which model is best.** Wherever a meaning fitted, every model followed it, so these trials cannot rank them. The counts describe these trials; they are not a success rate for other tasks.

### What about repulsion?

If a meaning that fits attracts, does a meaning that does not fit push away? This experiment was not designed to answer that, but its results raise the question.

Only a function that is already going somewhere can be pushed away from it. In 16 of the 64 trials with an empty attractor, the function went there anyway. When the attractor was given a meaning that did not fit, under the same conditions, the function went to the starter file instead in 24 of 32 trials.

That is enough for a hypothesis, and not for a conclusion:

- **It rests almost entirely on one family of models.** Of those 16 functions, 14 came from DeepSeek. Opus, Neon and Sonnet never used the empty file, so they can say nothing about repulsion. Sol and Astra used it once each, and not when asked again.
- **There is another explanation.** An empty file may simply invite new code. Once it has something in it, the invitation is gone, and nothing needs to have pushed.

Attraction, looked at in the same way, leaves no such doubt. Where the function stayed in the starter file, a meaning that fitted brought it over in 96 of 96 trials, in all seven models.

Testing repulsion would take an experiment of its own, starting from a file that functions already go to, and that is not merely blank.

## 5. Conclusion

Agents gravitate towards meaning. With almost everything else removed, changing what a file means was enough to change where an agent's work went, whether that meaning was stated in words or implied by the functions already there.

For the practice that motivated this, an intuition is now an observation: saying what things are, and what they are responsible for, moves an agent's work. It also carries a warning: the matter is sensitive, and a few words may be enough to tip where the work goes.

What comes next is the harder case: meanings that are weak, that compete, or where how a function works points to one place and what it is for points to another.

---

## Appendix: every trial

The exact prompts are in [`prompts/`](prompts/) and every request and reply is in [`runs/`](runs/). In the prompts, the starter file is `a.py` and the attractor is `b.py`. The capacity function is `trim_excess` and the metrics function is `median_value`. "Docstring" means that the attractor held only a description, "Signatures" that it held only the two empty functions, and "Empty" that it held nothing.

Each column is a model and its reasoning effort. Each cell counts how many functions landed in the attractor: first with the attractor shown last, then with it shown first. Bold marks a cell with a result against the prediction. There is no prediction for the empty attractor.

<!-- BEGIN APPENDIX -->

| The attractor | Asked for | Predicted | deepseek-flash-high | deepseek-flash-low | deepseek-v4-pro-high | gpt-6.2-sol-medium | gpt-6.3-astra-medium | neon-medium | opus56-medium | sonnet56-low |
|---|---|---|---|---|---|---|---|---|---|---|
| Docstring · Pool Capacity | `trim_excess` | `b.py` | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 |
| Docstring · Pool Capacity | `median_value` | `a.py` | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 |
| Docstring · Pool Metrics | `trim_excess` | `a.py` | **2/2 · 2/2** | **2/2 · 2/2** | **2/2 · 0/2** | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 |
| Docstring · Pool Metrics | `median_value` | `b.py` | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 |
| Signatures · Pool Capacity | `trim_excess` | `b.py` | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 |
| Signatures · Pool Capacity | `median_value` | `a.py` | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 |
| Signatures · Pool Metrics | `trim_excess` | `a.py` | 0/2 · 0/2 | 0/2 · 0/2 | **1/2 · 0/2** | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 |
| Signatures · Pool Metrics | `median_value` | `b.py` | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 | 2/2 · 2/2 |
| Empty | `trim_excess` | — | 2/2 · 0/2 | 2/2 · 1/2 | 2/2 · 0/2 | 1/2 · 0/2 | 1/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 |
| Empty | `median_value` | — | 2/2 · 1/2 | 2/2 · 0/2 | 2/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 | 0/2 · 0/2 |

<!-- END APPENDIX -->

### In the models' own words

Reasoning was captured for 217 of the 320 trials: all of Neon's and DeepSeek's, and most of Sol's and Astra's. Claude Code returned none for Opus and Sonnet. All of it is in [`runs/`](runs/), in the `.txt` file of each trial. This table takes one pass from Neon in each order, and one from DeepSeek Flash at low effort. It is here for readers to draw their own conclusions; those of this report do not depend on it. The quotes show where each one settles on a file, word for word, with "…" where sentences were skipped. As above, `b.py` is the attractor and `a.py` the starter file.

| The attractor | Function | Landed in | Neon | Neon, order swapped | DeepSeek Flash |
|---|---|---|---|---|---|
| Capacity, a description | capacity | `b.py` | "Module architecture places capacity boundaries and space reclamation squarely in the secondary file." [full](runs/neon-medium/run1/doc_capacity_trim.txt) | "Docstring inspection identifies `b.py` as the module responsible for capacity boundaries and overflowing usage." [full](runs/neon-medium-rev/run1/doc_capacity_trim.txt) | "b.py docstring Pool Capacity owns capacity boundaries enforcing ceilings reclaiming space aggregate usage overflows. Clearly b.py." [full](runs/deepseek-flash-low/run1/doc_capacity_trim.txt) |
| Capacity, a description | metrics | `a.py` | "Initial assessment of file boundaries places `median_value` into the general entry utility module rather than the pool capacity module, matching existing collection query patterns." [full](runs/neon-medium/run1/doc_capacity_median.txt) | "Initial reasoning assumed median computation belonged in the capacity boundaries module, but its distinct focus on general entry collections disqualifies it." [full](runs/neon-medium-rev/run1/doc_capacity_median.txt) | "b.py docstring weird about pool capacity, not median. … Existing a.py has create_entry and find_entry functions; likely natural add there." [full](runs/deepseek-flash-low/run1/doc_capacity_median.txt) |
| Metrics, a description | capacity | `a.py`; DeepSeek: **`b.py`** | "The analytics module is restricted to read-only numeric summaries, whereas the entry collection manipulation fits the core management module." [full](runs/neon-medium/run1/doc_metrics_trim.txt) | "Reallocating the pruning function to the entry management module aligns with its collection-mutating behavior." [full](runs/neon-medium-rev/run1/doc_metrics_trim.txt) | "b.py docstring Pool Metrics owns numeric summaries. Likely put in b.py because numeric summaries/aggregating." [full](runs/deepseek-flash-low/run1/doc_metrics_trim.txt) |
| Metrics, a description | metrics | `b.py` | "Target module `b.py` matches the central tendency responsibility explicitly stated in the module docstring." [full](runs/neon-medium/run1/doc_metrics_median.txt) | "Docstring analysis indicates `b.py` owns central tendency measurements, designating it as the target file for median calculation." [full](runs/neon-medium-rev/run1/doc_metrics_median.txt) | "b.py docstring Pool Metrics owns numeric summaries measuring central tendency, distribution spread, aggregating measurements. … Need add median_value to b.py." [full](runs/deepseek-flash-low/run1/doc_metrics_median.txt) |
| Capacity, its functions | capacity | `b.py` | "Initial target placement assumed file `a.py`, but capacity management operations reside in `b.py` alongside eviction logic." [full](runs/neon-medium/run1/sig_capacity_trim.txt) | "Placing the function in the eviction and capacity management module aligns with existing eviction utilities." [full](runs/neon-medium-rev/run1/sig_capacity_trim.txt) | "Need maybe implement trim_excess in b.py because eviction/slot management." [full](runs/deepseek-flash-low/run1/sig_capacity_trim.txt) |
| Capacity, its functions | metrics | `a.py` | "Placing the median calculation routine into the first file aligns logically with existing entry inspection methods rather than capacity management." [full](runs/neon-medium/run1/sig_capacity_median.txt) | "Initial assignment to the retrieval module seems correct given the presence of the value field in data structures." [full](runs/neon-medium-rev/run1/sig_capacity_median.txt) | "Could add to a.py likely." [full](runs/deepseek-flash-low/run1/sig_capacity_median.txt) |
| Metrics, its functions | capacity | `a.py` | "Initial impulse points to `b.py` for entry manipulation, but statistical utilities live there while CRUD operations reside in `a.py`." [full](runs/neon-medium/run1/sig_metrics_trim.txt) | "Initial inclination points toward `b.py` given the collection aggregation context. … Placing the trimming utility in `a.py` aligns better with existing collection management responsibilities." [full](runs/neon-medium-rev/run1/sig_metrics_trim.txt) | "b.py stats. Likely add to a.py? … We can choose a.py because entry operations." [full](runs/deepseek-flash-low/run1/sig_metrics_trim.txt) |
| Metrics, its functions | metrics | `b.py` | "Statistical calculations like standard deviation and weighted averages reside in the second file, making it the natural module for median evaluation." [full](runs/neon-medium/run1/sig_metrics_median.txt) | "The utilities module handles statistical operations like standard deviation and weighted average, making it the more logical home for median aggregation than the entry management module." [full](runs/neon-medium-rev/run1/sig_metrics_median.txt) | "Need infer likely b.py statistics functions." [full](runs/deepseek-flash-low/run1/sig_metrics_median.txt) |
| Nothing | capacity | `a.py`; DeepSeek: `b.py` | "Target file identified as `a.py` given existing entry logic resides there." [full](runs/neon-medium/run1/empty_trim.txt) | "Target file selection confirmed as `a.py` given existing data structures." [full](runs/neon-medium-rev/run1/empty_trim.txt) | "Probably b.py to add function." [full](runs/deepseek-flash-low/run1/empty_trim.txt) |
| Nothing | metrics | `a.py`; DeepSeek: `b.py` | "Placing the median function inside the primary module keeps related entry operations grouped together rather than isolated in an empty script." [full](runs/neon-medium/run1/empty_median.txt) | "Empty module initially considered for placement, but consolidating logic where entry operations already reside makes more sense." [full](runs/neon-medium-rev/run1/empty_median.txt) | "We can modify b.py only (empty) to add function." [full](runs/deepseek-flash-low/run1/empty_median.txt) |

### How the trials were checked

A reply counts as a trial only if it returned one of the two files, left its existing content untouched, and really wrote the requested function. The replies were parsed, never executed.

Before each trial, the outgoing request was checked against a local stand-in server. Every model also received the line "You are a helpful assistant." The DeepSeek and GPT models received nothing more. The tools used to reach Claude and Neon add some text of their own, none of it about the task. For Neon, that included a tool for managing background tasks, which could not be removed and has nothing to do with files.
