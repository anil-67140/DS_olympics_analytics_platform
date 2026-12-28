# Time split and leakage

The model is trained on the past and tested on the newest Games.

```mermaid
flowchart LR
    A[Train<br/>1896 to 2008<br/>231,567 rows] --> B[Validation<br/>2010 to 2012<br/>17,322 rows]
    B --> C[Test<br/>2014 to 2016<br/>18,579 rows]
```

```mermaid
flowchart TD
    A[Original results] --> B[Build features]
    A --> C[Change results from<br/>a given year onwards]
    C --> D[Build features again]
    B --> E{Features up to that<br/>year unchanged?}
    D --> E
    E -->|Yes| F([No future results used])
    E -->|No| G([Leak found])
```

History features only use earlier years. Entry counts come from the recorded results and are assumed to match the start list. Imputation, encoding and scaling are fitted on training data only.

[Back to README](../README.md)
