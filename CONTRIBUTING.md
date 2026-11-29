# Contributing to AME

## Development model

AME is developed on a private fork. Changes are squashed and pushed here every milestone, so the public history only shows releases. Individual commits stay private. Bug reports, feature requests and patches are welcome, and maintainers fold them into the private tree.

## Reporting bugs and requesting features

Open an issue and include:

- what you ran and what you expected to happen
- what happened instead, with the relevant log output
- your CPU, GPU, driver version and distribution
- the AME build you used (release name or commit)

Do not attach game files or anything you do not have the right to share. A short reproduction, a stack trace or a log is enough.

## Coding style

Match the surrounding code. The existing conventions are:

- four-space indentation, braces on their own line, lines kept near 120 columns
- types in PascalCase with acronyms written as words (`XmaDecoder`, `VkBackend`)
- functions and methods in camelCase, constants in `kName` form, private members with a trailing underscore
- namespaces under `ame`, matching the directory layout
- comments only where the reason for the code is not obvious

`.clang-tidy` enforces the naming rules. Do not reformat files you are not otherwise changing. Do not add a dependency or abstraction without a concrete need.

## Tests

Build and run the suite as described in the [README](README.md#validation). Many GPU tests skip with return code 77 on machines without the required device, and some also need title data (`AME_SHADERS_RPF`, `AME_XMA_SAMPLES`). A change that adds behavior needs a test that runs somewhere. A test that always skips does not count.

## Pull requests

Keep a PR to one logical change. Explain what it does and why, include the tests that cover it, and say which hardware or environment you tested on. Expect review, and stay available to fix problems after the merge.

Maintainers squash on integration, so a clean series of focused commits is enough. Do not mix unrelated cleanup into a fix.

## Licensing

Everything you submit must be authored by you. By submitting it you agree to release it under the project's terms in [LICENSE](LICENSE), summarized in the README's [License section](README.md#license). Do not submit code you do not have the right to release.

Code derived from another project under a permissive license, such as MIT, goes in `third_party/` with its license notice intact. Do not copy it into `src/`. GPL-licensed code is not allowed.

## AI-assisted contributions

The rule is simple. You are responsible for everything you submit. A throwaway account does not change that. If the code is wrong, sloppy or unmaintainable, that is your fault, and the embarrassment is yours to carry. AI does not take the blame for you. This project cares about quality more than development speed or results at any cost.

1. **Understand everything you submit.** You must be able to explain why each change is there and fix it when it breaks. If you cannot explain it, do not submit it. Open a feature request instead.
2. **You make the final call.** AI can suggest architecture, algorithms, code organization and even implementation, and some models are good at it. You still evaluate the suggestion, decide what goes in, and defend the result. Nothing is merged because a model said so.
3. **A human submits.** Do not let AI open PRs or push commits. Every submission must come from a person who has reviewed the change and is willing to stand behind it.
4. **Write your own words.** Do not use AI-generated text in comments, discussions, PR descriptions or replies to reviewers. If someone asks how a change was made, answer honestly.
5. **Keep it simple and tested.** Follow KISS, this project's coding style and its existing architecture. Do not add abstractions, dependencies or untested code you do not need.

LLM-generated code is allowed. It has to be sane, and you have to understand it and be able to fix it. Using AI to look up an error or explain an API is fine too.

Not fine: pasting model output you have not read, cannot explain or have not tested. That is AI slop. The PR gets closed without review, and the shame stays with you.
