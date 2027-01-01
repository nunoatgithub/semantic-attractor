# Attractor

**Do agents gravitate towards meaning?**

When you work with coding agents, a lot of confusion disappears once it is clear what each thing is, what it is responsible for, and how it relates to the rest. This project tests the idea behind that experience: that meaning has a gravity of its own, and draws an agent's work to where it belongs.

To see the pull in isolation, we give an agent one function to write and two files to put it in. The file names say nothing, there is no code to copy and nowhere else to look. What remains is what each file means. We change that meaning and watch whether the function moves.

What we learned, from 320 trials with seven models:

- **Meaning pulls on its own.** A short description of a responsibility, with no code beside it, was enough to draw the function in. When the meaning fitted, the function went there in 128 of 128 trials. When it did not, it stayed out in 117 of 128, and all 11 exceptions came from DeepSeek's models.
- **Companions do not pull; their nature does.** Existing functions attracted a new one only when their meaning fitted. Working on the same data was not enough.
- **Meaning pulls exactly as it is worded.** One description, worded loosely enough to cover the wrong function too, drew it in from two DeepSeek models and left the other five unmoved.
- **Without meaning, the choice wavers.** With an empty file instead, most functions stayed where they were, and some models no longer gave a steady answer.

The world is tiny on purpose. In a large codebase, names, existing code and search habits all act at once, and nobody could say which of them moved the function. Here the meaning changed, and the function moved with it.

**[Read the report](REPORT.md)**

## Running it

Python 3.8+, standard library only. Each command makes one pass over the ten prompts and saves it in `runs/`.

```bash
python3 -m attractor.run --agent claude --model opus56 --effort medium
python3 -m attractor.run --agent claude --model sonnet56 --effort low
python3 -m attractor.run --agent deepseek --model deepseek-flash --effort low
python3 -m attractor.run --agent codex --model gpt-6.3-astra --effort medium
python3 -m attractor.run --agent agy --model neon --effort medium --allow-tool manage_task

python3 -m attractor.report                 # refresh the table of trials in REPORT.md
python3 -m unittest discover -s tests
```

Add `--reverse-files` to show the two files in the opposite order, or `--dry-run` to inspect what would be sent without calling a model.

The agents are meant to have no tools, only the prompt. So before each trial the runner checks what is about to be sent, and stops if it finds a tool in it. Neon is reached through the Antigravity command line, which always includes one, `manage_task`, for managing background tasks. It cannot be switched off, and it cannot read or search files. `--allow-tool manage_task` tells the runner to accept that one tool and still stop for any other.

Codex adds your global `AGENTS.md` to everything it sends, so the runner refuses to call it while that file exists in the Codex home.

## What is here

| | |
|---|---|
| `REPORT.md` | the idea, the experiment and the conclusions |
| `prompts/` | the ten prompts, exactly as sent |
| `runs/` | every request and reply; the `.txt` files are the readable ones |
| `attractor/`, `tests/` | the code that sends the prompts and checks the replies |
