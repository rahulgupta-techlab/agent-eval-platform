# Agent Eval Platform

A benchmark harness that tests whether tool-using AI agents work reliably, not just in a demo. Agents get a realistic environment and tasks with known correct answers, and the harness measures what they get right, what they get wrong and why.

> **The source code is private.** This page shows what the project does and how well it works.
> Code walkthroughs and a demo are available on request:
> [email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20agent-eval-platform) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## What it does

- **Realistic test environment:** a fictional online shop with a SQL database and policy documents, and 30 tasks with known correct tool calls and answers (database questions, document lookups, multi-step questions and requests the agent must refuse).
- **The benchmark checks itself:** every task is replayed before use to prove it can actually be answered, so wrong gold answers cannot produce wrong conclusions.
- **Metrics:** task success, tool-call precision, recall and F1, tool error rate, latency (p50/p95), tokens and cost per task.
- **Explains failures:** every failed task gets one failure class, such as wrong tool, bad arguments, loops, an answer not supported by the data, or a missing refusal.
- **Compares models and prompts:** flags regressions between runs. Works with any OpenAI-compatible endpoint (OpenAI, vLLM, Ollama). FastAPI service with HTML reports.

## Results

The pipeline is validated end to end with scripted test agents (not real models), including one that fails on purpose:

| run | task success | right tool and arguments | failures found |
| --- | --- | --- | --- |
| scripted agent, correct | 30/30 | 100% | none |
| scripted agent, gives up on some tasks | 24/30 | 83% | 5 unsupported answers, 1 missing refusal |

Every one of the 6 injected failures is detected and given a failure class.

**Quality:** automated tests and CI on Python 3.11 and 3.13, Docker build checked in CI.

## Tech stack

Python · FastAPI · SQLite · Docker Compose · GitHub Actions

## Status

Complete reference implementation. Next step: published comparisons of real models.

## Access to the code

The full source code is in a private repository. Access is given on request, read-only:
[email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20agent-eval-platform) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## License

Copyright (c) 2026 Rahul Gupta. All rights reserved. See [LICENSE](LICENSE).
