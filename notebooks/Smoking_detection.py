# /// script
# requires-python = ">=3.14"
# dependencies = [
#     "marimo>=0.23.14",
#     "matplotlib==3.11.0",
#     "medcat[spacy]==2.8.6",
#     "numpy==2.5.1",
#     "pandas==2.3.3",
#     "pyarrow==25.0.0",
#     "seaborn==0.13.2",
#     "spacy==3.8.13",
#     "tqdm==4.68.4",
# ]
# ///

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")

with app.setup:
    import pickle
    import pandas as pd
    import seaborn as sns
    import matplotlib.pyplot as plt
    from pathlib import Path
    from tqdm.auto import tqdm
    from medcat.cat import CAT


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
    figures_path = output_path / "figures"

    notes_df = pd.read_csv(data_path / "NOTEEVENTS.csv")
    diagnosis_df = pd.read_csv(data_path / "DIAGNOSES_ICD_1000HADM_IDs.csv")
    return diagnosis_df, figures_path, model_path, notes_df, output_path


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


@app.function
def extract_entities_batch(
    notes_df,
    cat,
    cache_file,
    context_window=60,
    save_every=500,
):
    """
    Extract MedCAT entities from all clinical notes with persistent caching.

    Parameters
    ----------
    notes_df : pandas.DataFrame
        Clinical notes to process.
    cat : medcat.CAT
        Loaded MedCAT model.
    cache_file : pathlib.Path
        Location of the entity cache.
    context_window : int
        Number of surrounding characters included in the context.
    save_every : int
        Save intermediate results every N processed notes.

    Returns
    -------
    list[dict]
        One dictionary per extracted entity.
    """

    if cache_file.exists():

        print("Loading cached entities...")

        with open(cache_file, "rb") as f:
            return pickle.load(f)

    all_entities = []

    for i, (_, note) in enumerate(
        tqdm(
            notes_df.iterrows(),
            total=len(notes_df),
            desc="Processing notes",
        ),
        start=1,
    ):

        all_entities.extend(
            extract_entities(
                note_row=note,
                cat=cat,
                context_window=context_window,
            )
        )

        if i % save_every == 0:

            with open(cache_file, "wb") as f:
                pickle.dump(all_entities, f)

    with open(cache_file, "wb") as f:
        pickle.dump(all_entities, f)

    return all_entities


@app.cell
def _(cat, notes_df, output_path):
    cache_entities = output_path / "entities.pkl"

    all_entities = extract_entities_batch(
        notes_df=notes_df,
        cat=cat,
        cache_file=cache_entities,
        context_window=60,
        save_every=500,
    )
    return (all_entities,)


@app.cell
def _(all_entities, output_path):
    cache_evidence = output_path / "evidence_df.pkl"

    if cache_evidence.exists():
        evidence_df = pd.read_pickle(cache_evidence)
    else:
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

        evidence_df.to_pickle(cache_evidence)
    return (evidence_df,)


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


@app.cell
def _(evidence_df):
    # summary of extracted entities
    (
        evidence_df
        .groupby(
            ["cui", "concept"],
            as_index=False,
        )
        .agg(
            n_mentions=("cui", "size"),
            n_patients=("subject_id", "nunique"),
        )
        .sort_values(
            "n_mentions",
            ascending=False,
        )
    )
    return


@app.cell
def _():
    # Mapping of MedCAT CUIs to smoking status categories

    MEDCAT_MAPPING = {

        # Current smoker 

        "77176002": {
            "status": "current",
            "group": "smoking_status",
            "priority": 3,
        },

        "110483000": {
            "status": "current",
            "group": "smoking_status",
            "priority": 3,
        },

        "65568007": {
            "status": "current",
            "group": "smoking_status",
            "priority": 3,
        },

        "59978006": {
            "status": "current",
            "group": "smoking_status",
            "priority": 3,
        },

        "428041000124106": {
            "status": "current",
            "group": "smoking_status",
            "priority": 2,
        },

        "43381005": {
            "status": "passive",
            "group": "smoking_exposure",
            "priority": 2,
        },

        # Former smoker 

        "8517006": {
            "status": "former",
            "group": "smoking_status",
            "priority": 3,
        },

        "160617001": {
            "status": "former",
            "group": "smoking_status",
            "priority": 3,
        },

        "702975009": {
            "status": "former",
            "group": "smoking_status",
            "priority": 3,
        },

        # Never smoker 

        "8392000": {
            "status": "never",
            "group": "smoking_status",
            "priority": 3,
        },

        "266919005": {
            "status": "never",
            "group": "smoking_status",
            "priority": 3,
        },

        # Supporting evidence 

        "365981007": {
            "status": None,
            "group": "supporting",
            "priority": 1,
        },

        "266929003": {
            "status": None,
            "group": "supporting",
            "priority": 1,
        },

        # Ignore 

        "53103008": {
            "status": None,
            "group": "ignore",
            "priority": 0,
        },

        "69620002": {
            "status": None,
            "group": "ignore",
            "priority": 0,
        },

        "64197008": {
            "status": None,
            "group": "review",
            "priority": 0,
        },
    }
    return (MEDCAT_MAPPING,)


@app.cell
def _(MEDCAT_MAPPING, evidence_df):
    # setting status, group, and priority columns in evidence_df based on MEDCAT_MAPPING

    evidence_df["status"] = (
        evidence_df["cui"]
        .astype(str)
        .map(lambda x: MEDCAT_MAPPING.get(x, {}).get("status"))
    )

    evidence_df["group"] = (
        evidence_df["cui"]
        .astype(str)
        .map(lambda x: MEDCAT_MAPPING.get(x, {}).get("group"))
    )

    evidence_df["priority"] = (
        evidence_df["cui"]
        .astype(str)
        .map(lambda x: MEDCAT_MAPPING.get(x, {}).get("priority"))
    )
    return


@app.cell
def _(evidence_df):
    # Summary of extracted entities by smoking status and group
    (
        evidence_df
        .groupby(
            ["status", "group"],
            dropna=False,
        )
        .size()
        .sort_values(ascending=False)
    )
    return


@app.cell
def _(diagnosis_df):
    # ICD-9 codes related to tobacco use
    tobacco_icd9 = [
        "3051",    # Tobacco use disorder
        "V1582",   # Personal history of tobacco use
        "98984",   # Toxic effect of tobacco
        "6490",    # Tobacco use disorder complicating pregnancy/childbirth
        "V4984"    # Bedridden? (remove if not needed; see note below)
    ]

    # Filter diagnosis table
    tobacco_diagnosis_df = (
        diagnosis_df.loc[
            diagnosis_df["ICD9_CODE"].isin(tobacco_icd9)
        ]
        .copy()
    )

    # Summarize counts by ICD-9 code
    tobacco_summary = (
        tobacco_diagnosis_df
        .groupby("ICD9_CODE")
        .agg(
            n_diagnoses=("ICD9_CODE", "size"),
            n_patients=("SUBJECT_ID", "nunique"),
            n_admissions=("HADM_ID", "nunique"),
        )
        .sort_values("n_diagnoses", ascending=False)
        .reset_index()
    )

    tobacco_summary
    return


@app.cell
def _(diagnosis_df):
    # ICD-9 mapping for smoking-related diagnoses
    ICD9_MAPPING = {
        "3051": {
            "status": "current",
            "group": "smoking_status",
            "description": "Tobacco use disorder",
            "confidence": 1.0,
        },
        "V1582": {
            "status": "former",
            "group": "smoking_status",
            "description": "History of tobacco use",
            "confidence": 1.0,
        },
        "98984": {
            "status": None,
            "group": "tobacco_related",
            "description": "Toxic effect of tobacco",
            "confidence": 0.8,
        },
    }

    # extract smoking-related ICD-9 diagnoses
    smoking_icd_df = (
        diagnosis_df
        .assign(
            ICD9_CODE=lambda x: (
                x["ICD9_CODE"]
                .astype(str)
                .str.upper()
                .str.strip()
            )
        )
        .loc[
            lambda x: x["ICD9_CODE"].isin(ICD9_MAPPING)
        ]
        .copy()
    )

    # add normalized smoking information
    smoking_icd_df = smoking_icd_df.assign(
        status=lambda x: x["ICD9_CODE"].map(
            lambda code: ICD9_MAPPING[code]["status"]
        ),
        group=lambda x: x["ICD9_CODE"].map(
            lambda code: ICD9_MAPPING[code]["group"]
        ),
        description=lambda x: x["ICD9_CODE"].map(
            lambda code: ICD9_MAPPING[code]["description"]
        ),
        confidence=lambda x: x["ICD9_CODE"].map(
            lambda code: ICD9_MAPPING[code]["confidence"]
        ),
    )

    smoking_icd_df.head()
    return (smoking_icd_df,)


@app.cell
def _(MEDCAT_MAPPING, evidence_df, smoking_icd_df):
    # normalise evidence_df with status, group, and priority columns based on MEDCAT_MAPPING

    norm_evidence_df = (
        evidence_df
        .assign(
            source="MedCAT",
        )
        .assign(
            status=lambda x: (
                x["cui"]
                .astype(str)
                .map(lambda c: MEDCAT_MAPPING.get(c, {}).get("status"))
            ),
            group=lambda x: (
                x["cui"]
                .astype(str)
                .map(lambda c: MEDCAT_MAPPING.get(c, {}).get("group"))
            ),
            priority=lambda x: (
                x["cui"]
                .astype(str)
                .map(lambda c: MEDCAT_MAPPING.get(c, {}).get("priority"))
            ),
        )
    )

    # normalize smoking-related ICD-9 diagnoses into a similar structure as evidence_df
    icd_evidence_df = (
        smoking_icd_df
        .rename(
            columns={
                "SUBJECT_ID": "subject_id",
                "HADM_ID": "hadm_id",
            }
        )
        .assign(
            source="ICD9",
            matched_text=lambda x: x["ICD9_CODE"],
            concept=lambda x: x["description"],
            cui=lambda x: x["ICD9_CODE"],
            category="Diagnosis",
            row_id=pd.NA,
            chartdate=pd.NaT,
            start=pd.NA,
            end=pd.NA,
            context=pd.NA,
            description="ICD9 diagnosis",
            priority=3,
        )
    )

    selected_columns = [
        "subject_id",
        "hadm_id",
        "row_id",
        "chartdate",
        "source",
        "category",
        "description",
        "matched_text",
        "concept",
        "cui",
        "status",
        "group",
        "priority",
        "confidence",
        "start",
        "end",
        "context",
    ]

    normalized_evidence_df = (
        pd.concat(
            [
                norm_evidence_df[selected_columns],
                icd_evidence_df[selected_columns],
            ],
            ignore_index=True,
        )
        .sort_values(
            [
                "subject_id",
                "hadm_id",
                "priority",
                "confidence",
            ],
            ascending=[
                True,
                True,
                False,
                False,
            ],
        )
        .reset_index(drop=True)
    )

    normalized_evidence_df.head(20)
    return (normalized_evidence_df,)


@app.cell
def _():
    # smoking status resolution priority
    STATUS_PRIORITY = {
        "current": 3,
        "former": 2,
        "never": 1,
    }

    #resolve one smoking status per patient
    def resolve_patient_status(patient_df):
        """
        Resolve a single smoking status for one patient using all available evidence.
        """

        patient_df = patient_df.copy()

        patient_df["status_priority"] = (
            patient_df["status"]
            .map(STATUS_PRIORITY)
            .fillna(0)
        )

        best = (
            patient_df
            .sort_values(
                [
                    "status_priority",
                    "confidence",
                ],
                ascending=False,
            )
            .iloc[0]
        )

        return pd.Series(
            {
                "smoking_status": best["status"],
                "confidence": round(best["confidence"], 3),
                "source_doc_count": (
                    patient_df["source"] == "MedCAT"
                ).sum(),
                "notes": (
                    "Conflicting evidence"
                    if patient_df["status"].nunique() > 1
                    else "Consistent evidence"
                ),
            }
        )

    return (resolve_patient_status,)


@app.cell
def _(normalized_evidence_df, resolve_patient_status):
    # patient-level smoking status
    resolved_patient_status_df = (
        normalized_evidence_df
        .dropna(subset=["status"])
        .groupby("subject_id")
        .apply(
            resolve_patient_status,
            include_groups=False,
        )
        .reset_index()
        .rename(
            columns={
                "subject_id": "patient_id",
            }
        )
    )
    return (resolved_patient_status_df,)


@app.cell
def _(diagnosis_df, notes_df, resolved_patient_status_df):
    # include patients without smoking evidence
    all_patients_df = (
        pd.concat(
            [
                notes_df["SUBJECT_ID"],
                diagnosis_df["SUBJECT_ID"],
            ]
        )
        .drop_duplicates()
        .rename("patient_id")
        .to_frame()
    )

    # merge resolved smoking status with all patients
    patient_smoking_status_df = (
        all_patients_df
        .merge(
            resolved_patient_status_df,
            on="patient_id",
            how="left",
        )
        .assign(
            smoking_status=lambda x: (
                x["smoking_status"]
                .fillna("unknown")
            ),
            confidence=lambda x: (
                x["confidence"]
                .fillna(0)
            ),
            source_doc_count=lambda x: (
                x["source_doc_count"]
                .fillna(0)
                .astype(int)
            ),
            notes=lambda x: (
                x["notes"]
                .fillna("No smoking evidence found")
            ),
        )
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    return (patient_smoking_status_df,)


@app.cell
def _(output_path, patient_smoking_status_df):
    # save patient smoking status to CSV
    patient_smoking_status_df.to_csv(
        output_path / "patient_smoking_status.csv",
        index=False,
    )

    patient_smoking_status_df.head(20)
    return


@app.cell
def _(figures_path, patient_smoking_status_df):
    status_counts = (
        patient_smoking_status_df["smoking_status"]
        .value_counts()
        .rename_axis("status")
        .reset_index(name="patients")
    )

    fig, ax = plt.subplots(figsize=(6, 4))

    bars = ax.bar(
        status_counts["status"],
        status_counts["patients"],
    )

    ax.set_title(
        "Patient smoking status",
        fontsize=15,
        weight="bold",
    )

    ax.set_xlabel("")
    ax.set_ylabel("Patients")

    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(bar.get_height())}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    plt.tight_layout()

    plt.savefig(
        figures_path / "01_patient_smoking_status.png",
        dpi=300,
    )

    plt.show()
    return


@app.cell
def _(figures_path, normalized_evidence_df):
    def _():
        medcat_patients = set(
            normalized_evidence_df
            .query("source == 'MedCAT'")
            ["subject_id"]
        )

        icd_patients = set(
            normalized_evidence_df
            .query("source == 'ICD9'")
            ["subject_id"]
        )

        evidence_summary = pd.DataFrame(
            {
                "Source": [
                    "MedCAT only",
                    "ICD-9 only",
                    "Both",
                ],
                "Patients": [
                    len(medcat_patients - icd_patients),
                    len(icd_patients - medcat_patients),
                    len(medcat_patients & icd_patients),
                ],
            }
        )

        fig, ax = plt.subplots(figsize=(6,4))

        bars = ax.bar(
            evidence_summary["Source"],
            evidence_summary["Patients"],
        )

        ax.set_title(
            "Evidence sources",
            fontsize=15,
            weight="bold",
        )

        ax.set_ylabel("Patients")

        for bar in bars:
            ax.text(
                bar.get_x()+bar.get_width()/2,
                bar.get_height(),
                int(bar.get_height()),
                ha="center",
                va="bottom",
            )

        plt.tight_layout()

        plt.savefig(
            figures_path / "02_evidence_sources.png",
            dpi=300,
        )
        return plt.show()


    _()
    return


@app.cell
def _(figures_path, normalized_evidence_df):
    def _():
        concept_summary = (
            normalized_evidence_df
            .query("source == 'MedCAT'")
            .groupby("concept")
            .agg(
                mentions=("concept", "size"),
            )
            .sort_values(
                "mentions",
                ascending=False,
            )
            .head(8)
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(7,4))

        bars = ax.barh(
            concept_summary["concept"],
            concept_summary["mentions"],
        )

        ax.invert_yaxis()

        ax.set_title(
            "Most frequent smoking concepts",
            fontsize=15,
            weight="bold",
        )

        ax.set_xlabel("Mentions")

        for bar in bars:
            ax.text(
                bar.get_width(),
                bar.get_y()+bar.get_height()/2,
                f"{int(bar.get_width())}",
                va="center",
            )

        plt.tight_layout()

        plt.savefig(
            figures_path / "03_top_concepts.png",
            dpi=300,
        )
        return plt.show()


    _()
    return


@app.cell
def _(figures_path, normalized_evidence_df):
    def _():
        conflicts = (
            normalized_evidence_df
            .dropna(subset=["status"])
            .groupby("subject_id")
            .agg(
                n_status=("status", "nunique"),
            )
        )

        conflict_summary = pd.DataFrame(
            {
                "Category": [
                    "Consistent",
                    "Conflicting",
                ],
                "Patients": [
                    (conflicts["n_status"] == 1).sum(),
                    (conflicts["n_status"] > 1).sum(),
                ],
            }
        )

        fig, ax = plt.subplots(figsize=(5,4))

        bars = ax.bar(
            conflict_summary["Category"],
            conflict_summary["Patients"],
        )

        ax.set_title(
            "Evidence consistency",
            fontsize=15,
            weight="bold",
        )

        ax.set_ylabel("Patients")

        for bar in bars:
            ax.text(
                bar.get_x()+bar.get_width()/2,
                bar.get_height(),
                int(bar.get_height()),
                ha="center",
                va="bottom",
            )

        plt.tight_layout()

        plt.savefig(
            figures_path / "04_evidence_consistency.png",
            dpi=300,
        )
        return plt.show()


    _()
    return


@app.cell
def _(figures_path, normalized_evidence_df):
    def _():
        note_summary = (
            normalized_evidence_df
            .query("source == 'MedCAT'")
            .groupby("category")
            .agg(
                patients=("subject_id", "nunique"),
            )
            .sort_values(
                "patients",
                ascending=False,
            )
            .head(8)
            .reset_index()
        )

        fig, ax = plt.subplots(figsize=(8,4))

        bars = ax.barh(
            note_summary["category"],
            note_summary["patients"],
        )

        ax.invert_yaxis()

        ax.set_title(
            "Patients identified by note type",
            fontsize=15,
            weight="bold",
        )

        ax.set_xlabel("Patients")

        for bar in bars:
            ax.text(
                bar.get_width(),
                bar.get_y()+bar.get_height()/2,
                int(bar.get_width()),
                va="center",
            )

        plt.tight_layout()

        plt.savefig(
            figures_path / "05_note_categories.png",
            dpi=300,
        )
        return plt.show()


    _()
    return


if __name__ == "__main__":
    app.run()
