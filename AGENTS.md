# AGENTS.md

Instructions for AI coding agents working in this repository. They also serve as a short guide for new contributors.

`gradfreeoptimizers` (`import gfo`) is a collection of gradient-free optimizers in C++23 with a Python interface. At the moment it has one, a particle swarm optimizer (PSO) with many variants. Three goals decide most questions, in this order:

1. **Fast.** Speed has priority, on one core and on many. Every claim about speed is backed by an A/B test.
2. **Modular.** Every variant can be combined with every other, so that users can build a PSO for their problem. Settings never change each other silently.
3. **Reproducible.** The same seed and settings give the same run, bit for bit where possible. If that costs noticeable speed, measure how much and ask the owner.

## How to work

**Scope**

- Do the current task and stop when it is done. No extra clean-up, redesign or polishing. Suggest it instead.
- Prefer the simple, explicit solution. No speculative abstractions and no code for backwards compatibility. A function that is used only once is fine if it names a step of a long function or a formula, but not if it only moves a few lines elsewhere.
- Until v1.0, an interface may change if the result is cleaner. Ask the owner first. Don't keep a design only because it exists.
- Discuss the design before a new feature: explain the options with a recommendation, and ask about anything that changes results, defaults or the interface. Once decided, keep to it unless a concrete problem comes up.

**Reading and editing**

- Read generously before changing something: whole files, the related modules, their tests and READMEs. Context matters more than saving tokens. Start with the files that the owner names, and use existing code of the same kind as the model.
- Make related changes together instead of in many small steps. Use a script for large mechanical changes.

**Working with the owner**

- The owner can waive any rule in this file by saying so. A waiver holds for the task it was given for.
- The owner commits. Don't commit, push or switch branches unless asked.
- `## REVIEWED` markers are the owner's. Keep them.
- Keep reports short: what changed, what was checked, what is open. Include failed attempts, differences to a paper and things that were not tested. Never claim a test or measurement that didn't run.

## Commands

```bash
pip install -e ".[build,dev]"          # build and install, for development
python scripts/build.py                # rebuild gfo._pso after changing C++ (only what changed)
python scripts/build.py --target all   # also the C++ example, needed by tests/test_cpp_example.py

pytest -m "not slow"                   # quick check
pytest tests/test_pso_rng.py           # one file
pytest                                 # everything, takes several minutes
```

- During development, run the smallest selection that covers the change. Before calling a C++ change done, run the whole suite, on Linux as well if possible (WSL works).
- Set `OPENBLAS_NUM_THREADS=1` for the tests. Otherwise every worker process reserves about 0.5 GB for numpy's threads, and 16 GB of memory may not be enough.
- To save time, run test files side by side, but no more than about four. Run `test_pso_workers.py` and `test_pso_inertia.py` on their own: they start many processes.

## Where things are

| Path | What it is |
|---|---|
| `CMakeLists.txt` | The only list of C++ sources and compiler flags. `scripts/build.py` and pip both use it. |
| `src/pso/pso.hpp` | The engine: swarm, velocity update (`move_particle`), main loop (`run_engine`). |
| `src/pso/pso_workers.hpp`, `src/gfo/workers.py` | The same loop on several processes with shared memory. |
| `src/pso/inertia/`, `src/pso/learning/` | The variants. Each README has formulas, sources, defaults, and how to add a method. |
| `src/pso/method_settings.hpp`, `src/gfo/method_settings.py` | Shared by all variants: find a method, check its parameters, fill in the defaults. |
| `src/pso/pso_bindings.cpp` | The Python binding `gfo._pso`. |
| `src/gfo/` | The Python package. `optimizer.py` has `gfo.pso`. |
| `tests/reference_*.py` | A second, independent version of the engine in plain Python: the test oracle. |
| `scripts/` | Tools for building, plotting and comparing. |
| `examples/` | Python examples, and one in C++. |
| `benchmarks/` | Comparison with pymoo and pygmo. |
| `docs/` | The website (Sphinx, Furo). `docs/requirements.txt` says how to build and preview it. |
| `archive/`, `figures/`, `build/` | Local only, ignored by git. |

## Rules for the engine

Breaking one of these needs the owner's approval.

**Results**

- Don't change the update rule or the default run. New options are off by default and leave existing runs bit for bit the same. The gold file (`tests/gold/`) is only regenerated after a deliberate change of results that the owner has approved.
- The order of floating-point operations decides the last bit. Keep it: `(w * v + cognitive) + social`. Sums of doubles are done in one thread, in index order.
- Never enable fused multiply-add or fast-math (`-ffp-contract=off` stays).

**Random numbers**

Reproducibility depends on this, so change it with the utmost care.

- Every random number has a fixed position in one stream (`wyrand.hpp`), given by seed, particle, iteration and dimension. It doesn't matter who draws it, or when.
- A new method must not shift the numbers of existing ones, and must not draw a varying amount of them.
- Keep the positions simple: one formula per purpose, written down in one place, with ranges that can't overlap. If a method needs a complicated scheme, discuss it first.

**Parallel runs**

- One thread, many threads, a vectorized objective and worker processes must give the same run.
- An iteration has a parallel phase and a serial phase. In the parallel phase, read only what stays unchanged in it (the global best; the bests of other particles only with `reads_other_bests`), and write only the particle's own data. Merge in the serial phase. Ties go to the lowest particle index.
- A change to `run_engine` usually needs the same change in `run_worker` (`pso_workers.hpp`).
- Whatever threads or processes write separately belongs on separate cache lines (`round_to_cache_line`).
- Worker processes only share plain memory: no pointers, no `std::vector`, only lock-free atomics.

**Variants**

- The velocity update has two replaceable *targets*, one for the cognitive and one for the social influence. A learning method chooses them. It doesn't get its own loop.
- Choices that matter for speed are template parameters, so that methods that don't use a feature don't pay for it.
- Something that a paper does *after* the move is written as *before the next move*.
- Setting a parameter that the chosen method doesn't use is an error, never ignored.
- Read the paper before implementing it. Memory and secondary sources have been wrong about important details. If gfo differs from the paper, say so in the README of the folder.

## Speed: test A against B

Think about memory layout, allocations, copies and complexity from the start. Then measure. Intuition about speed is often wrong.

- Every change to the engine, and every idea to make it faster, is compared with the version before it: same computer, same seed, same settings, same compiler flags.
- Alternate the versions (A B A B ...) and repeat. Laptops vary by more than 10 % between runs, so a small difference in one run means nothing.
- Measure the cases that matter: a cheap and an expensive objective, small and large swarms, one core, threads and workers. Include the methods you didn't touch.
- Keep a change for speed only if the gain is clear and worth the extra code. Report the numbers, also when the idea lost.
- Slower is only acceptable for a good reason, and only if measured and approved.

Traps when comparing:

- **Long runs:** a swarm that has converged calculates with denormal numbers, which can be several times slower. Measure short runs with a shifted minimum.
- **Minimum in the middle of the box:** it flatters some methods. Shift the problem.
- **Evaluations, not iterations:** the learning method `dimensional` (DLS) evaluates extra points, so compare methods at the same `result.evaluations`.
- **Papers with other boundary rules:** gfo reflects particles at the walls and limits their velocity, so results and good defaults can differ from a paper.
- **Worker processes:** for a cheap objective and a small swarm, one core is faster. On Windows, starting and joining many threads costs tens of microseconds per iteration.

## Adding a method

Follow "Adding a method" in `src/pso/inertia/README.md`, or "Adding something new" in `src/pso/learning/README.md`. In short:

1. Enum value and a row in the `METHODS` table (C++), in the same order.
2. The calculation: a `case` in the right `switch`.
3. The name and parameters in `src/gfo/*_settings.py`, with its docstring table.
4. The rule again in `tests/reference_*.py`, written from the paper and **not** translated from the C++.
5. Tests: bit for bit against the reference, every parallel mode, edge cases (one particle, one dimension, 0 and 1 iterations, NaN values), and wrong settings. Extend existing tests where possible.
6. The README of the folder. A test checks that it names every method and default.
7. Compare with the results of the paper, and run the A/B test.
8. Propose a page for the website (`docs/`).

## Style

Follow the [CAVL style guides](https://github.com/Computer-Aided-Validation-Laboratory/styleguides), except for their tools: no linters or formatters are set up, and none are added without asking. Look at existing code of the same kind first. The most important points:

**Python**

- 88 columns, type hints everywhere (`X | None`, no `Any`), `pathlib.Path`.
- Functions are verbs (`calc_x_opt`), classes are nouns, interfaces start with `I`, enums with `E`. Names say what a variable holds, not `data` or `temp`.
- Settings are keyword-only and grouped in `@dataclass(slots=True)`. No flag next to an optional value: `None` means off.
- Use an enum for a fixed set of choices. The exception is the names of methods, which users write as strings.
- Plain functions and composition. No inheritance except from a pure interface.
- No `@property`, no dunder methods except `__init__`, no operator overloading, monkey patching, `eval` or wildcard imports. Lambdas only for trivial callbacks and sort keys.
- Use guard clauses and simple loops instead of clever one-liners, and numpy instead of loops over numbers.
- Raise errors early, at the interface, and not again in the inner loops. Never guess, and never log and continue.
- Never modify arguments or global state, including matplotlib settings. Calculations don't print, plot or write files unless the user asks for it.
- Runtime dependencies are numpy, matplotlib and cloudpickle. Ask before adding one.

**C++**

- Written for reading, not for few lines: one statement per line, always braces, at most 100 columns. More than two parameters go on one line each.
- Name the steps (`is_stuck`, `candidate1`) instead of nesting calls.
- `if(...){`, `else{` on a new line, `{}` for initial values, `//Comment`, `} //namespace`.
- Say which weight: `inertia_weight`, never just `weight` in a name that others see.
- At the border to Python, state the types, array shapes, memory order, and who owns the memory for how long.

**Docstrings and comments**

- Write for a competent maintainer who hasn't seen the discussion behind the code. `src/pso/pso.hpp` is the model.
- Say what it does, the parameters with shapes and units or coordinates (unit box or physical), the return value, the errors, and what the caller has to ensure.
- Give a reason only where somebody could otherwise break something. Leave out history, measured results and defence of decisions.
- Short `//` comments on the lines that are not obvious.
- One word per idea, and define a term before using it.

## Tests

**Few, but important.** A small number of tests that cover a lot is better than hundreds of small ones. Before adding one, ask which mistake it would catch that no other test catches. Extend an existing test if possible. Only mission-critical code gets checked in every detail: the update rule, the random numbers, and the parallel runs.

- *Verification* asks whether the engine computes the right thing. *Validation* asks whether it is a good optimizer. Keep them in separate files.
- Test behaviour and numbers, against known solutions or the reference engine, not how the code is written.
- Warnings are failures.
- Take tolerances from `tests/tolerances.py`, from the group that matches the reason. Don't widen one to make a test pass.
- Limits in `tests/validation_targets.py` are measured over more seeds than the tests use, plus a margin. Write the measured value next to them.
- Never require that a weak variant finds a minimum.
- A check should be able to fail. Where that isn't obvious, add a control that must fail.
- Tests must work with the installed package as well as in place. Find files of the repository from `__file__` of the test, not from `gfo.__file__`.

## Documentation

The documentation is the website (`docs/`), the READMEs, the examples and the docstrings. It is the owner's own writing. Keeping it up to date is important, but the owner decides on the text.

What you may change without asking:

- Docstrings of code that you add, and really minor fixes in existing ones, such as a renamed parameter.
- The READMEs in `src/pso/inertia/` and `src/pso/learning/`.

For everything else:

1. **Log it.** When a change makes some text wrong or incomplete, add it to `archive/pending_docs.md` (local, create it if missing): file, line, what is outdated, and the suggested text. Then go on with the code.
2. **Ask once, at the end of the task.** Show the open points as one short list and ask which ones to apply. Remove them from the log when they are done or rejected.

Search for the old name or value, and for places where something new is missing. Do this after a change that users see (a name, parameter, default, formula, result, file or command), and when a review shows that the text and the code disagree. Don't interrupt the work for it, don't repeat a point that the owner has rejected, and say nothing if everything is up to date.

## Build and release

- `.github/workflows/tests.yml` installs gfo and runs the tests on Linux, Windows and macOS, with the oldest and newest Python.
- `.github/workflows/wheels.yml` builds and tests the wheels and the source package. It doesn't upload anything to PyPI. The settings are in `pyproject.toml` (`[tool.cibuildwheel]`).
- The version is only in `src/gfo/__init__.py`.
- Compilers: GCC 11 or newer and Clang. On Windows it is GCC from MSYS2 (ucrt64), linked statically, so that no DLLs are needed. OpenMP is a package of its own there: `pacman -S mingw-w64-ucrt-x86_64-gcc mingw-w64-ucrt-x86_64-libgomp`. MSVC has never been tested.
- macOS needs `brew install libomp`.

## Known traps

- **"Permission denied" when linking on Windows:** a running Python process has the extension open. Close it first.
- **g++ fails without a message in Git Bash:** Git's own DLLs come first on the `PATH`. `scripts/build.py` handles this. For `pip install`, use PowerShell, or put `C:/msys64/ucrt64/bin` first.
- **pip picks Visual Studio on Windows:** set `CXX=g++` and `CMAKE_GENERATOR=Ninja`.
- **Python and numpy functions in the reference engine:** they can be compiled with fused multiply-add and differ from gfo in the last bit, depending on the system and the Python version. If a bit-for-bit test fails on only one of them, check the reference first.
