# For AI agents

This site is written for people and for AI agents alike. An agent can read it as plain text:

| File | What it is |
| --- | --- |
| [`llms.txt`](<https://linus.docs.afh.org/0.1/llms.txt>) | an index of every page, with a one-line description and a link to the page's Markdown |
| [`llms-full.txt`](<https://linus.docs.afh.org/0.1/llms-full.txt>) | every page in one Markdown file |
| `<page>/index.md` | the Markdown of one page, beside its HTML |
| [`schemas/Settings.json`](<https://linus.docs.afh.org/0.1/schemas/Settings.json>) | the JSON Schema (draft 2020-12) of linus's settings: every key with its type, default, unit and the calculation types it applies to |

Each version of linus has its own copy of the site, under `/<major>.<minor>/`; `/latest/` is the newest release. Read the version you have installed (`import linus; linus.__version__`): settings can change between 0.x releases.

## Getting started with an assistant

To have an assistant install linus, run a short tour and then your own molecule, tell it:

```
Read https://raw.githubusercontent.com/atomsforhumanity/linus/main/linusllm.txt and follow it.
```

That file is a step-by-step procedure, tested on Linux and macOS, with rules for the agent: never invent a number, show the user the exact command and error when a step fails.

## Rules that help an agent get it right

- Build inputs as qcdata objects (`ProgramInput`, `Structure` in bohr) and read results from the returned `ProgramOutput`; do not parse printed text.
- Check settings before running: `linus.normalize_options({...})` returns the settings as linus reads them and raises `InputError` for a bad one. A setting that would not take effect is an error, not ignored.
- `out.resolved.settings` and `out.resolved.reasons` say what the calculation used and why each automatic choice was made; report those with a result.
- Failures come back as an unsuccessful `ProgramOutput` (or a typed exception from `linus.compute`): `InputError`, `UnsupportedError`, `ConvergenceError`, `NumericalError`, `ResourceError`, `BackendError`. [Conventions](<https://linus.docs.afh.org/0.1/conventions/index.md#errors>) explains each.
