"""Column definitions for training scripts."""

ID_COLUMNS = ["subject_id", "hadm_id", "note_id"]

LABEL_COLUMNS = ["readmit_30d", "readmit_30d_unplanned"]

LEAKAGE_COLUMNS = [
    "next_hadm_id",
    "next_admittime",
    "next_admission_type",
    "days_to_next_admit",
]

TIME_COLUMNS = ["charttime", "storetime", "admittime", "dischtime"]

NUMERIC_FEATURES = [
    "los_days",
    "age_at_admit",
    "text_char_len",
    "text_word_len",
]

CATEGORICAL_FEATURES = [
    "admission_type",
    "admission_location",
    "discharge_location",
    "insurance",
    "language",
    "marital_status",
    "race",
    "gender",
]

STRUCTURED_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

