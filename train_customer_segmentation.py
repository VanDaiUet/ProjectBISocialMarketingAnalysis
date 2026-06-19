import argparse
import glob
import os
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", palette="Set2")

RANDOM_STATE = 42

EVENT_FEATURE_COLUMNS = [
    "impressions_count",
    "clicks_count",
    "likes_count",
    "comments_count",
    "shares_count",
    "purchases_count",
    "total_events",
    "engagement_count",
    "ctr",
    "conversion_rate",
    "engagement_rate",
    "purchase_rate",
]

EXPOSURE_NUMERIC_DEFAULTS = {
    "unique_ads_seen": 0,
    "unique_campaigns_seen": 0,
    "unique_platforms_seen": 0,
    "unique_ad_types_seen": 0,
    "avg_campaign_duration": 0,
    "total_budget_exposed": 0,
    "avg_budget_exposed": 0,
}

EXPOSURE_CATEGORICAL_DEFAULTS = {
    "most_common_platform": "unknown",
    "most_common_ad_type": "unknown",
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train KMeans customer segmentation model for Social Media Advertisement Performance data."
    )
    parser.add_argument(
        "--input-dir",
        default=".",
        help="Directory containing users.csv, ad_events.csv, ads.csv, campaigns.csv. Default: current directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory for user_segments.csv, cluster_profile.csv, and plots. Default: outputs.",
    )
    parser.add_argument(
        "--manual-best-k",
        type=int,
        default=None,
        help="Optional manual number of clusters. If omitted, script picks k by silhouette with marketing-friendly preference.",
    )
    parser.add_argument(
        "--max-category-cardinality",
        type=int,
        default=50,
        help="Maximum distinct values kept per categorical feature before grouping rare values into __other__.",
    )
    return parser.parse_args()


def normalize_column_names(df):
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
        .str.replace(r"[^0-9a-zA-Z_]+", "_", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    return df


def normalize_text_series(series):
    normalized = series.astype("string").str.strip().str.lower()
    normalized = normalized.mask(normalized.isin(["", "nan", "none", "null", "<na>"]))
    return normalized


def standardize_key_series(series):
    normalized = series.astype("string").str.strip().str.lower()
    normalized = normalized.mask(normalized.isin(["", "nan", "none", "null", "<na>"]))
    return normalized


def find_column(df, exact_candidates=None, contains_candidates=None):
    if df is None:
        return None

    exact_candidates = exact_candidates or []
    contains_candidates = contains_candidates or []
    columns = list(df.columns)

    for candidate in exact_candidates:
        if candidate in columns:
            return candidate

    for candidate in contains_candidates:
        for column in columns:
            if candidate in column:
                return column
    return None


def rename_first_existing(df, candidates, canonical_name):
    if df is None:
        return None

    found = find_column(df, exact_candidates=candidates)
    if found is not None and found != canonical_name:
        df = df.rename(columns={found: canonical_name})
    return df


def find_csv_file(role, files):
    specs = {
        "users": [
            (["users"], []),
            (["user"], []),
        ],
        "ad_events": [
            (["ad_events"], []),
            (["events"], []),
            (["event"], []),
        ],
        "ads": [
            (["ads"], ["event", "events", "campaign", "campaigns"]),
            (["ad"], ["event", "events", "campaign", "campaigns"]),
        ],
        "campaigns": [
            (["campaigns"], []),
            (["campaign"], []),
        ],
    }

    for keywords, exclusions in specs[role]:
        matches = []
        for file_path in files:
            name = os.path.basename(file_path).lower()
            if all(keyword in name for keyword in keywords) and not any(exclusion in name for exclusion in exclusions):
                matches.append(file_path)
        if matches:
            return sorted(matches)[0]
    return None


def load_tables(input_dir):
    csv_files = sorted(glob.glob(os.path.join(input_dir, "**", "*.csv"), recursive=True))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in input dir: {input_dir}")

    file_paths = {
        "users": find_csv_file("users", csv_files),
        "ad_events": find_csv_file("ad_events", csv_files),
        "ads": find_csv_file("ads", csv_files),
        "campaigns": find_csv_file("campaigns", csv_files),
    }

    print("Selected files:")
    for table_name, file_path in file_paths.items():
        print(f"  {table_name:12s}: {file_path}")

    tables = {}
    for table_name, file_path in file_paths.items():
        if file_path is not None:
            tables[table_name] = pd.read_csv(file_path)

    if "users" not in tables:
        raise ValueError("Users table was not found. users.csv is required for customer-level clustering.")

    return tables


def clean_basic_table(df):
    if df is None:
        return None

    key_columns = {"user_id", "ad_id", "campaign_id", "event_id"}
    text_hints = (
        "gender",
        "country",
        "location",
        "interest",
        "event_type",
        "platform",
        "ad_type",
        "age_group",
        "day_of_week",
        "time_of_day",
        "name",
    )

    df = normalize_column_names(df)

    for column in df.columns:
        if column in key_columns or column.endswith("_id") or column.endswith("_key"):
            df[column] = standardize_key_series(df[column])
        elif any(hint in column for hint in text_hints):
            df[column] = normalize_text_series(df[column])

    for column in df.columns:
        if column in key_columns or column.endswith("_id") or column.endswith("_key"):
            continue

        if pd.api.types.is_numeric_dtype(df[column]):
            median_value = df[column].median()
            if pd.isna(median_value):
                median_value = 0
            df[column] = df[column].fillna(median_value)
        elif any(hint in column for hint in text_hints):
            df[column] = df[column].fillna("unknown")

    return df


def clean_tables(tables):
    users = clean_basic_table(tables.get("users"))
    ad_events = clean_basic_table(tables.get("ad_events"))
    ads = clean_basic_table(tables.get("ads"))
    campaigns = clean_basic_table(tables.get("campaigns"))

    users = rename_first_existing(users, ["user_id", "userid", "user_key", "userkey"], "user_id")
    users = rename_first_existing(users, ["user_age", "age"], "user_age")
    users = rename_first_existing(users, ["user_gender", "gender"], "user_gender")

    if "user_id" not in users.columns:
        raise ValueError("The users table does not contain user_id or an equivalent column.")

    if ad_events is not None:
        ad_events = rename_first_existing(ad_events, ["user_id", "userid", "user_key", "userkey"], "user_id")
        ad_events = rename_first_existing(ad_events, ["ad_id", "adid", "ad_key", "adkey"], "ad_id")
        ad_events = rename_first_existing(ad_events, ["event_type", "event", "action", "activity_type"], "event_type")

    if ads is not None:
        ads = rename_first_existing(ads, ["ad_id", "adid", "ad_key", "adkey"], "ad_id")
        ads = rename_first_existing(ads, ["campaign_id", "campaignid", "campaign_key", "campaignkey"], "campaign_id")
        ads = rename_first_existing(ads, ["ad_platform", "platform", "channel"], "ad_platform")
        ads = rename_first_existing(ads, ["ad_type", "type", "format", "ad_format"], "ad_type")

    if campaigns is not None:
        campaigns = rename_first_existing(campaigns, ["campaign_id", "campaignid", "campaign_key", "campaignkey"], "campaign_id")

    users = users.dropna(subset=["user_id"]).drop_duplicates(subset=["user_id"], keep="first").reset_index(drop=True)

    if "user_age" in users.columns:
        users["user_age"] = pd.to_numeric(users["user_age"], errors="coerce")
        age_median = users["user_age"].median()
        users["user_age"] = users["user_age"].fillna(0 if pd.isna(age_median) else age_median)

    if ad_events is not None and "user_id" in ad_events.columns:
        valid_user_ids = set(users["user_id"])
        ad_events = ad_events.dropna(subset=["user_id"])
        ad_events = ad_events[ad_events["user_id"].isin(valid_user_ids)].copy()

    print(f"users shape     : {users.shape}")
    if ad_events is not None:
        print(f"ad_events shape : {ad_events.shape}")
    if ads is not None:
        print(f"ads shape       : {ads.shape}")
    if campaigns is not None:
        print(f"campaigns shape : {campaigns.shape}")

    return users, ad_events, ads, campaigns


def build_event_features(users_df, events_df):
    base = users_df[["user_id"]].copy()

    if events_df is None or "user_id" not in events_df.columns:
        event_features = base.copy()
        for column in EVENT_FEATURE_COLUMNS:
            event_features[column] = 0.0
        return event_features

    events_work = events_df[events_df["user_id"].isin(base["user_id"])].copy()

    if events_work.empty:
        event_features = base.copy()
        for column in EVENT_FEATURE_COLUMNS:
            event_features[column] = 0.0
        return event_features

    if "event_type" in events_work.columns:
        events_work["event_type_clean"] = normalize_text_series(events_work["event_type"]).fillna("unknown")
        event_counts = events_work.groupby(["user_id", "event_type_clean"]).size().unstack(fill_value=0)

        event_patterns = {
            "impressions_count": ["impression", "view", "shown", "display"],
            "clicks_count": ["click"],
            "likes_count": ["like", "reaction"],
            "comments_count": ["comment"],
            "shares_count": ["share"],
            "purchases_count": ["purchase", "conversion", "order", "buy"],
        }

        features_by_user = pd.DataFrame(index=event_counts.index)
        for output_column, patterns in event_patterns.items():
            matched_columns = [
                column for column in event_counts.columns if any(pattern in str(column) for pattern in patterns)
            ]
            features_by_user[output_column] = event_counts[matched_columns].sum(axis=1) if matched_columns else 0
    else:
        features_by_user = pd.DataFrame(index=events_work["user_id"].dropna().unique())
        for column in [
            "impressions_count",
            "clicks_count",
            "likes_count",
            "comments_count",
            "shares_count",
            "purchases_count",
        ]:
            features_by_user[column] = 0

    features_by_user["total_events"] = events_work.groupby("user_id").size()
    features_by_user["engagement_count"] = (
        features_by_user["clicks_count"]
        + features_by_user["likes_count"]
        + features_by_user["comments_count"]
        + features_by_user["shares_count"]
    )

    features_by_user = features_by_user.reset_index().rename(columns={"index": "user_id"})
    event_features = base.merge(features_by_user, on="user_id", how="left")

    count_columns = [
        "impressions_count",
        "clicks_count",
        "likes_count",
        "comments_count",
        "shares_count",
        "purchases_count",
        "total_events",
        "engagement_count",
    ]
    for column in count_columns:
        if column not in event_features.columns:
            event_features[column] = 0
        event_features[column] = pd.to_numeric(event_features[column], errors="coerce").fillna(0)

    impressions = event_features["impressions_count"]
    clicks = event_features["clicks_count"]
    event_features["ctr"] = np.where(impressions > 0, event_features["clicks_count"] / impressions, 0)
    event_features["conversion_rate"] = np.where(clicks > 0, event_features["purchases_count"] / clicks, 0)
    event_features["engagement_rate"] = np.where(impressions > 0, event_features["engagement_count"] / impressions, 0)
    event_features["purchase_rate"] = np.where(impressions > 0, event_features["purchases_count"] / impressions, 0)

    rate_columns = ["ctr", "conversion_rate", "engagement_rate", "purchase_rate"]
    event_features[rate_columns] = event_features[rate_columns].replace([np.inf, -np.inf], 0).fillna(0)

    return event_features


def mode_or_unknown(series):
    cleaned = series.dropna().astype(str)
    cleaned = cleaned[~cleaned.isin(["", "nan", "none", "null", "<na>"])]
    if cleaned.empty:
        return "unknown"
    return cleaned.mode().iloc[0]


def prepare_campaign_table(campaigns_df):
    if campaigns_df is None or "campaign_id" not in campaigns_df.columns:
        return None

    campaign_work = campaigns_df.copy()

    duration_col = find_column(
        campaign_work,
        exact_candidates=["campaign_duration_days", "duration_days", "campaign_duration", "duration"],
        contains_candidates=["duration"],
    )
    if duration_col is not None:
        campaign_work["campaign_duration_days"] = pd.to_numeric(campaign_work[duration_col], errors="coerce")
    else:
        start_col = find_column(campaign_work, exact_candidates=["start_date", "campaign_start_date"], contains_candidates=["start"])
        end_col = find_column(campaign_work, exact_candidates=["end_date", "campaign_end_date"], contains_candidates=["end"])
        if start_col is not None and end_col is not None:
            start_date = pd.to_datetime(campaign_work[start_col], errors="coerce")
            end_date = pd.to_datetime(campaign_work[end_col], errors="coerce")
            campaign_work["campaign_duration_days"] = (end_date - start_date).dt.days

    budget_col = find_column(
        campaign_work,
        exact_candidates=["campaign_budget", "total_budget", "budget", "daily_budget"],
        contains_candidates=["budget"],
    )
    if budget_col is not None:
        campaign_work["campaign_budget"] = pd.to_numeric(campaign_work[budget_col], errors="coerce")

    keep_columns = ["campaign_id"]
    for column in ["campaign_duration_days", "campaign_budget"]:
        if column in campaign_work.columns:
            keep_columns.append(column)

    return campaign_work[keep_columns].drop_duplicates(subset=["campaign_id"], keep="first")


def build_exposure_features(users_df, events_df, ads_df=None, campaigns_df=None):
    base = users_df[["user_id"]].copy()
    result = base.copy()

    if events_df is None or "user_id" not in events_df.columns:
        for column, default_value in EXPOSURE_NUMERIC_DEFAULTS.items():
            result[column] = default_value
        for column, default_value in EXPOSURE_CATEGORICAL_DEFAULTS.items():
            result[column] = default_value
        return result

    exposure = events_df[events_df["user_id"].isin(base["user_id"])].copy()

    if ads_df is not None and "ad_id" in exposure.columns and "ad_id" in ads_df.columns:
        ads_keep_columns = ["ad_id"]
        for column in ["campaign_id", "ad_platform", "ad_type"]:
            if column in ads_df.columns and column not in ads_keep_columns:
                ads_keep_columns.append(column)
        exposure = exposure.merge(
            ads_df[ads_keep_columns].drop_duplicates(subset=["ad_id"], keep="first"),
            on="ad_id",
            how="left",
            suffixes=("", "_ad"),
        )
        if "campaign_id" not in exposure.columns and "campaign_id_ad" in exposure.columns:
            exposure["campaign_id"] = exposure["campaign_id_ad"]
        elif "campaign_id" in exposure.columns and "campaign_id_ad" in exposure.columns:
            exposure["campaign_id"] = exposure["campaign_id"].fillna(exposure["campaign_id_ad"])

    campaign_prepared = prepare_campaign_table(campaigns_df)
    if campaign_prepared is not None and "campaign_id" in exposure.columns:
        exposure = exposure.merge(campaign_prepared, on="campaign_id", how="left")

    if exposure.empty:
        for column, default_value in EXPOSURE_NUMERIC_DEFAULTS.items():
            result[column] = default_value
        for column, default_value in EXPOSURE_CATEGORICAL_DEFAULTS.items():
            result[column] = default_value
        return result

    grouped = exposure.groupby("user_id")
    features_by_user = pd.DataFrame(index=grouped.size().index)

    if "ad_id" in exposure.columns:
        features_by_user["unique_ads_seen"] = grouped["ad_id"].nunique()
    if "campaign_id" in exposure.columns:
        features_by_user["unique_campaigns_seen"] = grouped["campaign_id"].nunique()

    platform_col = find_column(exposure, exact_candidates=["ad_platform", "platform"], contains_candidates=["platform"])
    if platform_col is not None:
        features_by_user["unique_platforms_seen"] = grouped[platform_col].nunique()
        features_by_user["most_common_platform"] = grouped[platform_col].agg(mode_or_unknown)

    ad_type_col = find_column(exposure, exact_candidates=["ad_type", "type", "format", "ad_format"], contains_candidates=["type", "format"])
    if ad_type_col is not None:
        features_by_user["unique_ad_types_seen"] = grouped[ad_type_col].nunique()
        features_by_user["most_common_ad_type"] = grouped[ad_type_col].agg(mode_or_unknown)

    if "campaign_duration_days" in exposure.columns:
        features_by_user["avg_campaign_duration"] = grouped["campaign_duration_days"].mean()

    if "campaign_budget" in exposure.columns:
        features_by_user["total_budget_exposed"] = grouped["campaign_budget"].sum()
        features_by_user["avg_budget_exposed"] = grouped["campaign_budget"].mean()

    features_by_user = features_by_user.reset_index().rename(columns={"index": "user_id"})
    result = base.merge(features_by_user, on="user_id", how="left")

    for column, default_value in EXPOSURE_NUMERIC_DEFAULTS.items():
        if column not in result.columns:
            result[column] = default_value
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(default_value)

    for column, default_value in EXPOSURE_CATEGORICAL_DEFAULTS.items():
        if column not in result.columns:
            result[column] = default_value
        result[column] = result[column].fillna(default_value).astype(str)

    return result


def build_user_features(users, ad_events, ads, campaigns):
    event_features = build_event_features(users, ad_events)
    exposure_features = build_exposure_features(users, ad_events, ads, campaigns)

    user_features = users.merge(event_features, on="user_id", how="left")
    user_features = user_features.merge(exposure_features, on="user_id", how="left")

    for column in EVENT_FEATURE_COLUMNS:
        if column in user_features.columns:
            user_features[column] = pd.to_numeric(user_features[column], errors="coerce").fillna(0)

    for column, default_value in EXPOSURE_NUMERIC_DEFAULTS.items():
        if column in user_features.columns:
            user_features[column] = pd.to_numeric(user_features[column], errors="coerce").fillna(default_value)

    for column, default_value in EXPOSURE_CATEGORICAL_DEFAULTS.items():
        if column in user_features.columns:
            user_features[column] = user_features[column].fillna(default_value).astype(str)

    return user_features


def choose_features(user_features):
    numeric_candidate_features = [
        "user_age",
        "impressions_count",
        "clicks_count",
        "likes_count",
        "comments_count",
        "shares_count",
        "purchases_count",
        "total_events",
        "engagement_count",
        "ctr",
        "conversion_rate",
        "engagement_rate",
        "purchase_rate",
        "unique_ads_seen",
        "unique_campaigns_seen",
        "unique_platforms_seen",
        "unique_ad_types_seen",
        "avg_campaign_duration",
        "total_budget_exposed",
        "avg_budget_exposed",
    ]

    categorical_candidate_features = [
        "user_gender",
        "age_group",
        "country",
        "location",
        "interests",
        "most_common_platform",
        "most_common_ad_type",
    ]

    numeric_features = [column for column in numeric_candidate_features if column in user_features.columns]
    categorical_features = [column for column in categorical_candidate_features if column in user_features.columns]

    for column in numeric_features:
        user_features[column] = (
            pd.to_numeric(user_features[column], errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )

    for column in categorical_features:
        user_features[column] = user_features[column].astype("string").fillna("unknown").astype(str)

    clustering_features = numeric_features + categorical_features
    if not clustering_features:
        raise ValueError("No valid features were found for clustering.")

    return numeric_features, categorical_features, clustering_features


def preprocess_features(user_features, numeric_features, categorical_features, max_category_cardinality):
    clustering_features = numeric_features + categorical_features
    model_input = user_features[clustering_features].copy()

    cardinality_rows = []
    for column in categorical_features:
        model_input[column] = model_input[column].astype("string").fillna("unknown").astype(str)
        n_unique_before = model_input[column].nunique(dropna=False)

        if n_unique_before > max_category_cardinality:
            top_values = model_input[column].value_counts(dropna=False).head(max_category_cardinality).index
            model_input[column] = np.where(model_input[column].isin(top_values), model_input[column], "__other__")
            action = f"kept top {max_category_cardinality}, grouped rare values"
        else:
            action = "kept all values"

        cardinality_rows.append(
            {
                "feature": column,
                "unique_before": n_unique_before,
                "unique_after": model_input[column].nunique(dropna=False),
                "action": action,
            }
        )

    if cardinality_rows:
        print("\nCategorical cardinality used for model:")
        print(pd.DataFrame(cardinality_rows).to_string(index=False))

    transformers = []
    if numeric_features:
        transformers.append(("numeric", StandardScaler(), numeric_features))

    if categorical_features:
        try:
            one_hot_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            one_hot_encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)
        transformers.append(("categorical", one_hot_encoder, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop", sparse_threshold=0)
    preprocessing_pipeline = Pipeline(steps=[("preprocessor", preprocessor)])
    x_processed = preprocessing_pipeline.fit_transform(model_input)

    if hasattr(x_processed, "toarray"):
        x_processed = x_processed.toarray()

    return np.asarray(x_processed, dtype=float), preprocessing_pipeline


def choose_best_k(x_processed, output_dir, manual_best_k=None):
    n_samples = x_processed.shape[0]
    if n_samples < 3:
        raise ValueError("At least 3 users are required to run KMeans and compute silhouette score.")

    max_k = min(10, n_samples - 1)
    if manual_best_k is not None:
        if manual_best_k < 2 or manual_best_k > max_k:
            raise ValueError(f"--manual-best-k must be between 2 and {max_k}.")
        return manual_best_k, pd.DataFrame()

    k_values = list(range(2, max_k + 1))
    sample_size = min(5000, n_samples)
    k_results = []

    for k in k_values:
        print(f"Training candidate KMeans k={k}...")
        kmeans_candidate = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        labels = kmeans_candidate.fit_predict(x_processed)
        silhouette = silhouette_score(
            x_processed,
            labels,
            sample_size=sample_size if n_samples > sample_size else None,
            random_state=RANDOM_STATE,
        )
        k_results.append(
            {
                "k": k,
                "inertia": kmeans_candidate.inertia_,
                "silhouette_score": silhouette,
            }
        )

    k_results_df = pd.DataFrame(k_results)
    k_results_path = output_dir / "k_selection_results.csv"
    k_results_df.to_csv(k_results_path, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.lineplot(data=k_results_df, x="k", y="inertia", marker="o", ax=axes[0])
    axes[0].set_title("Elbow Method - Inertia")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Inertia")
    axes[0].set_xticks(k_values)

    sns.lineplot(data=k_results_df, x="k", y="silhouette_score", marker="o", ax=axes[1])
    axes[1].set_title("Silhouette Score")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_xticks(k_values)

    plt.tight_layout()
    plt.savefig(output_dir / "k_selection.png", dpi=160)
    plt.close()

    best_by_silhouette = int(k_results_df.sort_values("silhouette_score", ascending=False).iloc[0]["k"])
    max_silhouette = k_results_df["silhouette_score"].max()
    preferred_candidates = k_results_df[
        (k_results_df["k"].between(3, 5)) & (k_results_df["silhouette_score"] >= max_silhouette - 0.03)
    ].copy()

    if not preferred_candidates.empty:
        best_k = int(
            preferred_candidates.sort_values(["silhouette_score", "k"], ascending=[False, True]).iloc[0]["k"]
        )
    else:
        best_k = best_by_silhouette

    print("\nK selection results:")
    print(k_results_df.to_string(index=False))
    print(f"\nBest k selected: {best_k}")
    return best_k, k_results_df


def build_cluster_profile(user_features):
    grouped = user_features.groupby("cluster")
    cluster_profile = grouped.agg(users_count=("user_id", "count")).reset_index()

    metric_map = {
        "avg_age": "user_age",
        "avg_impressions": "impressions_count",
        "avg_clicks": "clicks_count",
        "avg_purchases": "purchases_count",
        "avg_ctr": "ctr",
        "avg_conversion_rate": "conversion_rate",
        "avg_engagement_rate": "engagement_rate",
        "avg_purchase_rate": "purchase_rate",
        "avg_unique_ads_seen": "unique_ads_seen",
        "avg_unique_campaigns_seen": "unique_campaigns_seen",
    }

    for output_column, source_column in metric_map.items():
        if source_column in user_features.columns:
            metric_df = grouped[source_column].mean().reset_index(name=output_column)
            cluster_profile = cluster_profile.merge(metric_df, on="cluster", how="left")

    numeric_cols = cluster_profile.select_dtypes(include=[np.number]).columns
    cluster_profile[numeric_cols] = cluster_profile[numeric_cols].round(4)
    return cluster_profile.sort_values("cluster").reset_index(drop=True)


def minmax_scale_series(series):
    series = pd.to_numeric(series, errors="coerce").fillna(0)
    min_value = series.min()
    max_value = series.max()
    if max_value == min_value:
        return pd.Series(0.5, index=series.index)
    return (series - min_value) / (max_value - min_value)


def metric_or_zero(profile_indexed, column):
    if column in profile_indexed.columns:
        return pd.to_numeric(profile_indexed[column], errors="coerce").fillna(0)
    return pd.Series(0, index=profile_indexed.index, dtype=float)


def assign_best_segment(mapping, assigned, clusters, score, label, ascending=False):
    candidates = [cluster for cluster in clusters if cluster not in assigned]
    if not candidates:
        return
    selected_cluster = score.loc[candidates].sort_values(ascending=ascending).index[0]
    mapping[selected_cluster] = label
    assigned.add(selected_cluster)


def build_segment_mapping(profile_df):
    profile = profile_df.set_index("cluster").copy()
    clusters = list(profile.index)
    mapping = {}
    assigned = set()

    purchase_score = minmax_scale_series(metric_or_zero(profile, "avg_purchases"))
    purchase_rate_score = minmax_scale_series(metric_or_zero(profile, "avg_purchase_rate"))
    conversion_score = minmax_scale_series(metric_or_zero(profile, "avg_conversion_rate"))
    click_score = minmax_scale_series(metric_or_zero(profile, "avg_clicks"))
    ctr_score = minmax_scale_series(metric_or_zero(profile, "avg_ctr"))
    engagement_score = minmax_scale_series(metric_or_zero(profile, "avg_engagement_rate"))

    value_score = purchase_score + purchase_rate_score + conversion_score
    active_engagement_score = click_score + ctr_score + engagement_score
    interested_not_converted_score = active_engagement_score - conversion_score - purchase_rate_score

    assign_best_segment(mapping, assigned, clusters, value_score, "High Value Customers", ascending=False)
    assign_best_segment(mapping, assigned, clusters, interested_not_converted_score, "Interested But Not Converted", ascending=False)

    if len(clusters) <= 3:
        assign_best_segment(mapping, assigned, clusters, active_engagement_score, "Low Engagement Viewers", ascending=True)
    else:
        assign_best_segment(mapping, assigned, clusters, active_engagement_score, "Active Engagers", ascending=False)
        assign_best_segment(mapping, assigned, clusters, active_engagement_score, "Low Engagement Viewers", ascending=True)

    for cluster in clusters:
        if cluster not in mapping:
            mapping[cluster] = f"General Audience - Cluster {cluster}"

    return mapping


def add_pca(user_features, x_processed):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    pca_components = pca.fit_transform(x_processed)
    user_features["pca_1"] = pca_components[:, 0]
    user_features["pca_2"] = pca_components[:, 1]
    print(
        "PCA explained variance ratio:",
        f"PC1={pca.explained_variance_ratio_[0]:.4f}, PC2={pca.explained_variance_ratio_[1]:.4f}",
    )
    return user_features


def save_plots(user_features, output_dir):
    plt.figure(figsize=(10, 7))
    sns.scatterplot(
        data=user_features,
        x="pca_1",
        y="pca_2",
        hue="customer_segment",
        style="cluster",
        alpha=0.75,
        s=45,
    )
    plt.title("Customer Segments - PCA 2D Visualization")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend(title="Customer Segment", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(output_dir / "pca_segments.png", dpi=160)
    plt.close()

    count_plot_df = (
        user_features.groupby(["cluster", "customer_segment"]).size().reset_index(name="users_count").sort_values("cluster")
    )
    plt.figure(figsize=(10, 5))
    sns.barplot(data=count_plot_df, x="customer_segment", y="users_count", hue="cluster")
    plt.title("Users count by cluster")
    plt.xlabel("Customer segment")
    plt.ylabel("Users count")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "users_by_cluster.png", dpi=160)
    plt.close()

    for metric, title, ylabel in [
        ("ctr", "Mean CTR by cluster", "Mean CTR"),
        ("conversion_rate", "Mean conversion rate by cluster", "Mean conversion rate"),
        ("purchase_rate", "Mean purchase rate by cluster", "Mean purchase rate"),
        ("engagement_rate", "Mean engagement rate by cluster", "Mean engagement rate"),
        ("purchases_count", "Mean purchases by cluster", "Mean purchases"),
    ]:
        if metric not in user_features.columns:
            continue

        plot_df = (
            user_features.groupby(["cluster", "customer_segment"])[metric]
            .mean()
            .reset_index(name=metric)
            .sort_values("cluster")
        )
        plt.figure(figsize=(10, 5))
        sns.barplot(data=plot_df, x="customer_segment", y=metric, hue="cluster")
        plt.title(title)
        plt.xlabel("Customer segment")
        plt.ylabel(ylabel)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(output_dir / f"{metric}_by_cluster.png", dpi=160)
        plt.close()


def export_results(user_features, cluster_profile, output_dir):
    required_export_columns = [
        "user_id",
        "cluster",
        "customer_segment",
        "pca_1",
        "pca_2",
        "impressions_count",
        "clicks_count",
        "purchases_count",
        "ctr",
        "conversion_rate",
        "engagement_rate",
        "purchase_rate",
    ]
    optional_export_columns = [
        "user_age",
        "age_group",
        "user_gender",
        "country",
        "location",
        "interests",
        "unique_ads_seen",
        "unique_campaigns_seen",
        "unique_platforms_seen",
        "unique_ad_types_seen",
        "most_common_platform",
        "most_common_ad_type",
        "avg_campaign_duration",
        "total_budget_exposed",
        "avg_budget_exposed",
    ]

    export_columns = [
        column
        for column in dict.fromkeys(required_export_columns + optional_export_columns)
        if column in user_features.columns
    ]

    user_segments = user_features[export_columns].copy()
    user_segments_path = output_dir / "user_segments.csv"
    cluster_profile_path = output_dir / "cluster_profile.csv"

    user_segments.to_csv(user_segments_path, index=False)
    cluster_profile.to_csv(cluster_profile_path, index=False)

    print("\nExported files:")
    print(f"  {user_segments_path.resolve()}")
    print(f"  {cluster_profile_path.resolve()}")
    print("\nCluster profile:")
    print(cluster_profile.to_string(index=False))


def main():
    args = parse_args()
    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Input dir : {input_dir}")
    print(f"Output dir: {output_dir}")

    tables = load_tables(str(input_dir))
    users, ad_events, ads, campaigns = clean_tables(tables)

    print("\nBuilding user-level features...")
    user_features = build_user_features(users, ad_events, ads, campaigns)
    print(f"user_features shape: {user_features.shape}")

    numeric_features, categorical_features, _ = choose_features(user_features)
    print("\nNumeric features:")
    print(numeric_features)
    print("\nCategorical features:")
    print(categorical_features)

    x_processed, _ = preprocess_features(
        user_features,
        numeric_features,
        categorical_features,
        args.max_category_cardinality,
    )
    print(f"\nX_processed shape: {x_processed.shape}")

    best_k, _ = choose_best_k(x_processed, output_dir, manual_best_k=args.manual_best_k)

    print(f"\nTraining final KMeans with k={best_k}...")
    final_kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init=10)
    user_features["cluster"] = final_kmeans.fit_predict(x_processed).astype(int)

    cluster_profile = build_cluster_profile(user_features)
    segment_mapping = build_segment_mapping(cluster_profile)
    user_features["customer_segment"] = user_features["cluster"].map(segment_mapping)
    cluster_profile.insert(1, "customer_segment", cluster_profile["cluster"].map(segment_mapping))

    print("\nSegment mapping:")
    for cluster, segment in sorted(segment_mapping.items()):
        print(f"  cluster {cluster}: {segment}")

    user_features = add_pca(user_features, x_processed)
    save_plots(user_features, output_dir)
    export_results(user_features, cluster_profile, output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
