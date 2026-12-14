from typing import Tuple, List
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder

# ---------------------------------------------------------
# 1. Feature & Target Schema (Single Source of Truth)
# ---------------------------------------------------------
STRICT_NUM_COLS: List[str] = [
    "Pre_Semester_GPA",
    "Weekly_GenAI_Hours",
    "Tool_Diversity",
    "Traditional_Study_Hours",
]

PSYCH_NUM_COLS: List[str] = [
    "Perceived_AI_Dependency",
    "Anxiety_Level_During_Exams",
]

BINARY_COLS: List[str] = ["Paid_Subscription"]

ORDINAL_COLS: List[str] = [
    "Year_of_Study",
    "Prompt_Engineering_Skill",
]

ORDINAL_CATEGORIES: List[List[str]] = [
    ["Freshman", "Sophomore", "Junior", "Senior", "Graduate"],
    ["Beginner", "Intermediate", "Advanced"],
]

NOMINAL_COLS: List[str] = [
    "Major_Category",
    "Primary_Use_Case",
    "Institutional_Policy",
]

BURNOUT_MAP = {"Low": 0, "Medium": 1, "High": 2}


# ---------------------------------------------------------
# 2. Target Engineering & Leakage-Safe Data Preparation
# ---------------------------------------------------------
def prepare_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Create research targets without modifying the original DataFrame."""
    data = df.copy()
    data["GPA_Delta"] = data["Post_Semester_GPA"] - data["Pre_Semester_GPA"]
    data["High_Burnout"] = (data["Burnout_Risk_Level"] == "High").astype(int)
    data["Burnout_Encoded"] = data["Burnout_Risk_Level"].map(BURNOUT_MAP)
    data["Paid_Subscription"] = data["Paid_Subscription"].astype(int)

    if data["Burnout_Encoded"].isnull().any():
        raise ValueError("Unexpected category found in Burnout_Risk_Level!")

    return data


def create_stratified_split(
    df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a single canonical 80/20 stratified split by Burnout_Risk_Level."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df["Burnout_Risk_Level"],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def get_feature_columns(include_psych: bool = False) -> List[str]:
    """Return the exact input feature list (strictly excluding ID & all targets)."""
    num_cols = STRICT_NUM_COLS + (PSYCH_NUM_COLS if include_psych else [])
    return num_cols + BINARY_COLS + ORDINAL_COLS + NOMINAL_COLS


# ---------------------------------------------------------
# 3. Leakage-Free Preprocessing Pipeline Factory
# ---------------------------------------------------------
def build_preprocessor(
    include_psych: bool = False, scale_features: bool = True
) -> ColumnTransformer:
    """
    Build a ColumnTransformer that fits ONLY inside training folds.
    - scale_features=True  -> for LogisticRegression, Ridge, MLP (distance/gradient models)
    - scale_features=False -> for Tree/Boosting models (RF, XGBoost, LightGBM)
    """
    num_cols = STRICT_NUM_COLS + (PSYCH_NUM_COLS if include_psych else [])

    num_transformer = StandardScaler() if scale_features else "passthrough"

    if scale_features:
        ord_transformer = Pipeline(
            steps=[
                ("ord", OrdinalEncoder(categories=ORDINAL_CATEGORIES)),
                ("scaler", StandardScaler()),
            ]
        )
    else:
        ord_transformer = OrdinalEncoder(categories=ORDINAL_CATEGORIES)

    nom_transformer = OneHotEncoder(
        drop="first",
        sparse_output=False,
        handle_unknown="ignore",
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("bin", "passthrough", BINARY_COLS),
            ("ord", ord_transformer, ORDINAL_COLS),
            ("nom", nom_transformer, NOMINAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor