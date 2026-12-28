# Data pipeline

271,116 raw rows are cleaned, then turned into 27 features.

```mermaid
flowchart TD
    A[Athlete-event CSV] --> B[Remove exact duplicates]
    B --> C[Remove art competitions]
    C --> D[Add target: medal won<br/>and host country flag]
    D --> E[Athlete and body facts]
    D --> F[Event and team counts]
    D --> G[Medal history from earlier years<br/>athlete, country, sport, event]
    E --> H([27 features])
    F --> H
    G --> H
```

[Back to README](../README.md)
