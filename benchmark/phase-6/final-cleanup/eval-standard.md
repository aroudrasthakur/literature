# Dataset evaluation: standard

Result: passed in 3037.1 s

| Check                                | Status  | Mandatory   |
| ------------------------------------ | ------- | ----------- |
| Stream test vectors                  | passed  | yes         |
| Shuffle uniformity                   | passed  | yes         |
| Stream independence                  | passed  | yes         |
| Generation, replay and table rebuild | passed  | yes         |
| Truncation by policy                 | passed  | yes         |
| Phase and transition coverage        | passed  | yes         |
| Dispositions and expiry causes       | passed  | yes         |
| Same bytes with 1 and many workers   | passed  | yes         |
| Policy input isolation               | passed  | yes         |
| Schema validation and unknown fields | passed  | yes         |
| Actor loader isolation               | passed  | yes         |
| Planted leaks                        | passed  | yes         |
| Split isolation                      | passed  | yes         |
| Timing independence                  | passed  | yes         |
| Policy strength                      | passed  | yes         |
| Memory behaviour                     | passed  | yes         |
| Scenario reachability and estimates  | passed  | yes         |
| Extended tactical release workload   | not_run | later phase |
