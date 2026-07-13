# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo>=0.23.14",
#     "medcat[spacy]==2.8.6",
#     "numpy==2.5.1",
#     "pandas==2.3.3",
#     "spacy==3.8.13",
#     "tqdm==4.68.4",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")

with app.setup:
    from medcat.cat import CAT
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm.auto import tqdm
    import pickle


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    # setup and common paths
    root_path = Path(__file__).parent.parent
    data_path = root_path / "data"
    model_path = root_path / "models" / "smoking_findings_only_a7554ffe6df0f97f"
    output_path = root_path / "outputs"

    notes_df = pd.read_csv(data_path / "NOTEEVENTS.csv")
    diagnosis_df = pd.read_csv(data_path / "DIAGNOSES_ICD_1000HADM_IDs.csv")
    return diagnosis_df, model_path, notes_df, output_path


@app.cell
def _(diagnosis_df):
    diagnosis_df
    return


@app.cell
def _(notes_df):
    # quick data exploration

    # types of notes
    print("types of notes:", notes_df['CATEGORY'].unique())
    print("info:" , notes_df.info())

    notes_df
    return


@app.cell
def _(notes_df):
    # random sample for each category
    sampled_notes_df = notes_df.groupby('CATEGORY').apply(lambda x: x.sample(n=2, random_state=42)).reset_index(drop=True)
    sampled_notes_df
    return


@app.cell
def _(diagnosis_df, notes_df):
    # check for ID integrity
    print(set(notes_df.HADM_ID.unique()) == set(diagnosis_df.HADM_ID.unique()))

    # duplicates 
    print(notes_df.duplicated().sum())
    print(diagnosis_df.duplicated().sum())

    # documents per patient
    print(diagnosis_df.groupby("SUBJECT_ID").size().describe())

    # note lenght
    notes_df["text_length"] = notes_df["TEXT"].str.len()
    notes_df.groupby("CATEGORY").text_length.describe()
    return


@app.cell
def _(diagnosis_df):
    # diagnosis exploration
    diagnosis_df.ICD9_CODE.value_counts().head(20)
    return


@app.cell
def _(notes_df):
    # keywords exploratory analysis
    pattern = (
        r"smok|tob|cig|nicotine|pack[- ]?year|"
        r"former smoker|ex-smoker|never smoker|quit smoking"
    )

    # notes containing at least one smoking-related keyword
    smoking_notes = notes_df.loc[
        notes_df["TEXT"].str.contains(
            pattern,
            case=False,
            regex=True,
            na=False,
        )
    ].copy()

    # summary by note category
    category_summary = (
        smoking_notes
        .groupby("CATEGORY")
        .agg(
            smoking_notes=("ROW_ID", "count"),
            patients=("SUBJECT_ID", "nunique"),
        )
        .merge(
            notes_df.groupby("CATEGORY")
            .size()
            .rename("total_notes"),
            left_index=True,
            right_index=True,
        )
        .assign(
            percentage=lambda df: (
                100 * df["smoking_notes"] / df["total_notes"]
            ).round(2)
        )
        .sort_values(
            "smoking_notes",
            ascending=False,
        )
    )

    print(category_summary)

    print(f"Smoking-related notes: {len(smoking_notes):,}")
    print(f"Unique patients: {smoking_notes['SUBJECT_ID'].nunique():,}")
    print(f"Unique admissions: {smoking_notes['HADM_ID'].nunique():,}")

    # sample inspection
    print(
        smoking_notes[
            [
                "CATEGORY",
                "DESCRIPTION",
                "TEXT",
            ]
        ].sample(
            10,
            random_state=42,
        )
    )
    return (smoking_notes,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Model implementation
    """)
    return


@app.cell
def _(model_path):
    # load 
    cat = CAT.load_model_pack(str(model_path))
    return (cat,)


@app.cell
def _(cat):
    # model overview

    model_summary = pd.DataFrame(
        {
            "Property": [
                "MedCAT version",
                "Description",
                "Ontology",
                "Tokenizer",
                "spaCy model",
                "Spell checking",
                "Concepts available",
                "Workers",
                "ICD-10 mapping",
                "OPCS-4 mapping",
            ],
            "Value": [
                cat.config.meta.medcat_version,
                cat.config.meta.description,
                ", ".join(cat.config.meta.ontology),
                cat.config.general.nlp.provider,
                Path(cat.config.general.nlp.modelname).name,
                cat.config.general.spell_check,
                len(cat.cdb.cui2info),
                cat.config.general.workers,
                "Yes" if "icd10" in cat.config.general.map_to_other_ontologies else "No",
                "Yes" if "opcs4" in cat.config.general.map_to_other_ontologies else "No",
            ],
        }
    )

    model_summary
    return


@app.cell
def _(cat):
    model_configuration = pd.DataFrame(
        {
            "Setting": [
                "NER component",
                "Linking component",
                "Context similarity threshold",
                "Similarity threshold",
                "Max document length",
            ],
            "Value": [
                cat.config.components.ner.comp_name,
                cat.config.components.linking.comp_name,
                cat.config.components.linking.always_calculate_similarity,
                cat.config.components.linking.similarity_threshold,
                f"{cat.config.preprocessing.max_document_length:,}",
            ],
        }
    )

    model_configuration
    return


@app.cell
def _(cat):
    # concepts loaded in model's cbd
    concepts = []

    for cui, info in cat.cdb.cui2info.items():
        concepts.append(
            {
                "cui": cui,
                **info,
            }
        )
    
    concepts_df = pd.DataFrame(concepts)
    concepts_df.head()
    return


@app.cell
def _(cat, smoking_notes):
    # inspect row and context in few samples

    inspection_rows = []

    CONTEXT = 60

    sample = (
        smoking_notes
        .query("CATEGORY == 'Discharge summary'")
        .sample(10, random_state=42)
    )

    for _, row in sample.iterrows():

        entities = cat.get_entities(row["TEXT"])

        for entity in entities["entities"].values():

            start = entity["start"]
            end = entity["end"]

            left = max(0, start - CONTEXT)
            right = min(len(row["TEXT"]), end + CONTEXT)

            context = (
                row["TEXT"][left:right]
                .replace("\n", " ")
                .strip()
            )

            inspection_rows.append(
                {
                    "subject_id": row["SUBJECT_ID"],
                    "hadm_id": row["HADM_ID"],
                    "category": row["CATEGORY"],
                    "matched_text": entity["source_value"],
                    "concept": entity["pretty_name"],
                    "cui": entity["cui"],
                    "confidence": round(entity["acc"], 3),
                    "context": context,
                }
            )

    inspection_df = (
        pd.DataFrame(inspection_rows)
        .sort_values(
            ["subject_id", "hadm_id", "confidence"],
            ascending=[True, True, False],
        )
        .reset_index(drop=True)
    )

    inspection_df
    return


@app.function
# extraction function definition
def extract_entities(note_row, cat, context_window=60):
    """
    Extract all MedCAT entities from a single clinical note.

    Parameters
    ----------
    note_row : pandas.Series
        One row from NOTEEVENTS.
    cat : medcat.CAT
        Loaded MedCAT model.
    context_window : int
        Number of characters shown before and after the detected entity.

    Returns
    -------
    list[dict]
        One dictionary per detected entity.
    """

    entities = cat.get_entities(note_row["TEXT"])

    rows = []

    for entity in entities["entities"].values():

        start = entity["start"]
        end = entity["end"]

        left = max(0, start - context_window)
        right = min(len(note_row["TEXT"]), end + context_window)

        context = (
            note_row["TEXT"][left:start]
            + "[["
            + note_row["TEXT"][start:end]
            + "]]"
            + note_row["TEXT"][end:right]
        )

        context = (
            context
            .replace("\n", " ")
            .replace("\r", " ")
            .strip()
        )

        rows.append(
            {
                "subject_id": note_row["SUBJECT_ID"],
                "hadm_id": note_row["HADM_ID"],
                "row_id": note_row["ROW_ID"],
                "chartdate": note_row.get("CHARTDATE"),
                "category": note_row["CATEGORY"],
                "description": note_row["DESCRIPTION"],
                "matched_text": entity["source_value"],
                "concept": entity["pretty_name"],
                "cui": entity["cui"],
                "confidence": round(entity["acc"], 3),
                "start": start,
                "end": end,
                "context": context,
            }
        )

    return rows


@app.cell
def _(cat, notes_df, output_path):
    cache_entities = output_path / "all_entities.pkl"
    cache_evidence = output_path / "evidence_df.parquet"


    # load or create raw entities


    if cache_entities.exists():

        print("Loading cached entities...")

        with open(cache_entities, "rb") as f:
            all_entities = pickle.load(f)

    else:

        print("Running extraction...")

        all_entities = []

        for _, note in tqdm(
            notes_df.iterrows(),
            total=len(notes_df),
            desc="Processing notes",
        ):

            all_entities.extend(
                extract_entities(
                    note_row=note,
                    cat=cat,
                    context_window=60,
                )
            )

        with open(cache_entities, "wb") as f:
            pickle.dump(all_entities, f)

        print(f"Saved: {cache_entities}")



    # load or create evidence dataframe


    if cache_evidence.exists():

        print("Loading cached evidence dataframe...")

        evidence_df = pd.read_parquet(cache_evidence)

    else:

        print("Building evidence dataframe...")

        evidence_df = (
            pd.DataFrame(all_entities)
            .sort_values(
                [
                    "subject_id",
                    "hadm_id",
                    "row_id",
                    "start",
                ]
            )
            .reset_index(drop=True)
        )

        evidence_df.to_parquet(
            cache_evidence,
            index=False,
        )

        print(f"Saved: {cache_evidence}")


    print(f"\nEntities: {len(all_entities):,}")
    print(f"Evidence rows: {len(evidence_df):,}")

    evidence_df.head(20)
    return all_entities, evidence_df


@app.cell
def _(cat):
    import inspect

    methods = [
        name
        for name in dir(cat)
        if any(
            keyword in name.lower()
            for keyword in [
                "multi",
                "batch",
                "pipe",
                "text",
                "entity",
            ]
        )
    ]

    methods
    return


@app.cell
def _(all_entities, output_path):
    cache_file = output_path / "all_entities.pkl"

    with open(cache_file, "wb") as f:
        pickle.dump(all_entities, f)

    return


@app.cell
def _(evidence_df, notes_df):
    summary = pd.DataFrame(
        {
            "Metric": [
                "Clinical notes processed",
                "Notes with ≥1 entity",
                "Entities extracted",
                "Unique patients",
                "Unique admissions",
                "Unique concepts",
                "Unique CUIs",
            ],
            "Value": [
                len(notes_df),
                evidence_df["row_id"].nunique(),
                len(evidence_df),
                evidence_df["subject_id"].nunique(),
                evidence_df["hadm_id"].nunique(),
                evidence_df["concept"].nunique(),
                evidence_df["cui"].nunique(),
            ],
        }
    )

    summary
    return


if __name__ == "__main__":
    app.run()
