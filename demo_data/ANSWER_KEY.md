# Demo data answer key

`demo_documents.json` contains 35 documents. Upload it in the web app tab **Audit uploaded documents**.
Documents are generated with the same seed (42) as the pipeline so vendor/payroll master data matches. Ground-truth `label` is included so the app can score itself.

| doc_id | date | type | amount | role | ground truth |
|---|---|---|---|---|---|
| D006927 | 2026-01-01 | T&E | $179.05 | HONEST-normal | honest |
| D009849 | 2026-01-01 | PO | $3,726.70 | FRAUD-F4 | FRAUD F4 |
| D009807 | 2026-01-03 | PO | $2,035.87 | FRAUD-F4 | FRAUD F4 |
| D008843 | 2026-01-17 | T&E | $350.25 | HONEST-hard (pre-approved rush/dinner/gift wording) | honest |
| D009422 | 2026-01-26 | Invoice | $4,786.85 | FRAUD-F1 | FRAUD F1 |
| D009421 | 2026-01-27 | PO | $4,436.82 | context (history for F1 detection) | FRAUD F1 |
| D009423 | 2026-01-28 | Invoice | $4,411.12 | context (history for F1 detection) | FRAUD F1 |
| D009681 | 2026-01-30 | Invoice | $418.40 | FRAUD-F3 | FRAUD F3 |
| D009901 | 2026-02-01 | T&E | $2,461.04 | FRAUD-F5 | FRAUD F5 |
| D001990 | 2026-02-14 | T&E | $7,884.80 | context (history for F1 detection) | honest |
| D009911 | 2026-02-23 | T&E | $321.48 | FRAUD-F5 | FRAUD F5 |
| D009997 | 2026-02-28 | PO | $4,500.00 | FRAUD-F6 | FRAUD F6 |
| D009499 | 2026-03-10 | T&E | $7,884.80 | FRAUD-F1 | FRAUD F1 |
| D009960 | 2026-03-17 | T&E | $9,183.73 | FRAUD-F6 | FRAUD F6 |
| D003912 | 2026-03-26 | Invoice | $244.19 | HONEST-hard (approved price change 8-14% over contract) | honest |
| D007853 | 2026-04-04 | Invoice | $1,466.78 | HONEST-normal | honest |
| D003424 | 2026-04-17 | Invoice | $514.78 | HONEST-hard (scanner font artefact) | honest |
| D009858 | 2026-05-21 | T&E | $421.76 | FRAUD-F4 | FRAUD F4 |
| D003410 | 2026-06-01 | PO | $285.24 | HONEST-normal | honest |
| D009573 | 2026-06-12 | Statement | $303.50 | FRAUD-F2 | FRAUD F2 |
| D006482 | 2026-06-13 | T&E | $252.94 | HONEST-normal | honest |
| D009993 | 2026-06-27 | Invoice | $9,377.21 | FRAUD-F6 | FRAUD F6 |
| D002542 | 2026-07-07 | T&E | $819.61 | HONEST-normal | honest |
| D004591 | 2026-07-10 | Invoice | $506.98 | HONEST-normal | honest |
| D004636 | 2026-07-12 | PO | $2,893.90 | context (history for F1 detection) | honest |
| D009464 | 2026-08-06 | PO | $2,893.90 | FRAUD-F1 | FRAUD F1 |
| D009765 | 2026-08-14 | T&E | $4,263.11 | FRAUD-F3 | FRAUD F3 |
| D009607 | 2026-09-19 | Invoice | $2,110.80 | FRAUD-F2 | FRAUD F2 |
| D001642 | 2026-10-14 | Invoice | $102.17 | HONEST-hard (approved price change 8-14% over contract) | honest |
| D001245 | 2026-10-21 | Invoice | $1,619.46 | HONEST-normal | honest |
| D009586 | 2026-10-22 | Invoice | $1,430.13 | FRAUD-F2 | FRAUD F2 |
| D008063 | 2026-11-08 | Invoice | $2,339.58 | HONEST-hard (pre-approved rush/dinner/gift wording) | honest |
| D009899 | 2026-11-22 | T&E | $2,451.33 | FRAUD-F5 | FRAUD F5 |
| D009693 | 2026-12-21 | Invoice | $865.60 | FRAUD-F3 | FRAUD F3 |
| D009188 | 2026-12-24 | T&E | $2,114.71 | HONEST-normal | honest |

Notes: 'context' rows are earlier honest/related invoices from the same vendor; they are needed so duplicate and split-invoice checks have history.
The model is statistical, so a hard-negative honest document may occasionally be held, and a subtle fraud may be missed. That is expected.