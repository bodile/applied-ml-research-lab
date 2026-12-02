# Applied ML Research Lab

How do tabular classifiers respond when training samples are scarce, labels are noisy, or the test population shifts? This CPU-only study compares logistic regression, histogram gradient boosting and a PyTorch MLP on two original synthetic generators. Each seed supplies matched data and evaluation domains for every model.

## Quickstart

Use Python 3.12 and uv 0.9.26 on macOS ARM64 or Linux x86-64. Run from the repository root. [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)

```sh
uv sync --locked --no-editable
make demo
make check
```

The initial sync installs public dependencies. The Make targets use the installed environment offline. Demo covers two study seeds and the full clean pilot. It prints the absolute path to `artifacts/run-summary.json`, with fingerprints, the resolved configuration, coverage, measured metrics and timing. Primary intervals require 20 complete seed blocks. A failed or skipped condition makes the run visibly incomplete and returns a nonzero exit code.

## Run map

```mermaid
flowchart LR
    A["Clean pilot worlds"] --> B["Freeze model choices"]
    C["Independent study worlds"] --> D["Fit six training conditions"]
    B --> D
    D --> E["Score eight cells"]
    E --> F["Validate saved records"]
    F --> G["Paired effects, tables and figures"]
```

| Command | Output |
|---|---|
| `make check` | Lock verification, lint, formatting and scientific invariants |
| `make demo` | Smoke manifest at `artifacts/run-summary.json` |
| `make study` | 20-seed manifest at `artifacts/study/run-summary.json` |
| `make rebuild` | Full-study figures and tables at `artifacts/rebuilt-study/` |

The summary points to an individual run directory. Each run keeps its fit plan, dataset audit, pilot trials, frozen model choices, fit and evaluation records, provenance and report files. The top-level summary advances to the latest published run for that output directory. Set `--output` to give a repetition its own summary.

```sh
uv run --locked --offline --no-sync aml-lab validate artifacts/study
uv run --locked --offline --no-sync aml-lab run --config configs/study.yaml --output artifacts/study-repeat
uv run --locked --offline --no-sync aml-lab compare artifacts/study artifacts/study-repeat
```

## Results and limitations

The nonlinear study completed all 20 seed blocks. Boosting gained 0.0843 more AUROC than logistic regression from 250 to 4,000 rows and lost 0.0962 more AUROC under 30% label noise. Its AUROC rose by 0.0806 in the strongest shifted domain. The [study report](docs/report.md) gives pointwise intervals, exploratory scores and tail errors. The generators impose particular signal forms and a single feature shift. Conclusions apply to these synthetic distributions and the frozen model choices. [Protocol](docs/protocol.md) · [Data card](docs/data-card.md) · [Architecture](docs/architecture.md)

<!-- If the owner supplies a public contact URL, add it here. -->
