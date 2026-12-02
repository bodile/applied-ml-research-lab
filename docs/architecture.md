# Architecture

```mermaid
flowchart LR
    A["YAML + uv lock"] --> B["Plan and seed streams"]
    B --> C["Pilot validation"]
    B --> D["Study worlds and data hashes"]
    C --> E["Frozen choices"]
    E --> F["Study fits and scoring"]
    D --> F
    F --> G["Fit and evaluation JSONL"]
    G --> H["Coverage and linkage validation"]
    D --> H
    H --> I["Reports and run summary"]
    F -. "exception or budget" .-> G
```

`aml-lab run` creates a unique directory, writes the plan and links each record to its synthetic inputs. Pilot trials, study fits and evaluations have independent journals. Each study fit may supply several evaluations. A failure records the reason and any dependent evaluations are marked skipped. A valid partial journal can be rebuilt and any unwritten planned row appears as missing. Reruns create a new directory. The latest summary is replaced atomically once the reporting stage can finish.

`aml-lab validate` checks the saved plan against resolved settings and verifies record coverage and audit links. `aml-lab rebuild` reads those records, computes seed contrasts and cell means, and writes tables and charts. `aml-lab compare` checks both plans, fingerprints, model choices and metrics, using absolute tolerance for numerics and ignoring wall times. The results notebook reads only published tables.
