
# Provided dataset

Candidates receive a **filtered MIMIC-IV subset** with the task.

There are 1,000 unique admissions (`HADM_ID`s) and 995 associated patients (`SUBJECT_ID`s). `NOTEEVENTS.csv` and `DIAGNOSES_ICD_1000HADM_IDs.csv` cover the same admissions.

## Download

Get the cohort files from the **[FDE Task Google Drive folder](https://drive.google.com/drive/folders/1MFF-g3xISwpiJJWCEDOquKIgQjdTlQqG)** and place them in this `data/` directory:

| Google Drive file                | Local path                            |
| -------------------------------- | ------------------------------------- |
| `DIAGNOSES_ICD_1000HADM_IDs.csv` | `data/DIAGNOSES_ICD_1000HADM_IDs.csv` |
| `NOTEEVENTS.csv`                 | `data/NOTEEVENTS.csv`                 |

The smoking-focused MedCAT model pack (`smoking_findings_only_a7554ffe6df0f97f.zip`) is in the same folder — extract it locally (e.g. `models/`) and **do not commit** it to your repo.

## Files

| File                             | Description                                                  |
| -------------------------------- | ------------------------------------------------------------ |
| `DIAGNOSES_ICD_1000HADM_IDs.csv` | ICD-9 diagnosis rows for**1,000 hospital admissions**        |
| `NOTEEVENTS.csv`                 | Clinical note events (raw text) for admissions in the cohort |

### Schema (`DIAGNOSES_ICD_1000HADM_IDs.csv`)

| Column       | Description                                             |
| ------------ | ------------------------------------------------------- |
| `ROW_ID`     | Row identifier                                          |
| `SUBJECT_ID` | Patient identifier — use this as`patient_id` in outputs |
| `HADM_ID`    | Hospital admission identifier                           |
| `SEQ_NUM`    | Diagnosis sequence within the admission                 |
| `ICD9_CODE`  | ICD-9 diagnosis code                                    |

### Schema (`NOTEEVENTS.csv`)

| Column        | Description                                                  |
| ------------- | ------------------------------------------------------------ |
| `ROW_ID`      | Row identifier                                               |
| `SUBJECT_ID`  | Patient identifier — use this as`patient_id` in outputs      |
| `HADM_ID`     | Hospital admission identifier                                |
| `CHARTDATE`   | Date of the note                                             |
| `CHARTTIME`   | Time of the note (optional/nullable)                         |
| `STORETIME`   | Store time (optional/nullable)                               |
| `CATEGORY`    | Note category (e.g., Discharge summary, Echo, Nursing, etc.) |
| `DESCRIPTION` | Note description                                             |
| `CGID`        | Caregiver identifier (optional/nullable)                     |
| `ISERROR`     | Error flag (optional/nullable)                               |
| `TEXT`        | The full text of the clinical note                           |

## MedCAT model pack

Download **`smoking_findings_only_a7554ffe6df0f97f.zip`** from the [Google Drive folder](https://drive.google.com/drive/folders/1MFF-g3xISwpiJJWCEDOquKIgQjdTlQqG). The pack is filtered to SNOMED concepts under the tobacco/smoking hierarchy (root CUI `365980008`). Extract locally and run MedCAT over `NOTEEVENTS.csv` to extract smoking status per patient. **Do not commit the model pack to your submission repo.**
