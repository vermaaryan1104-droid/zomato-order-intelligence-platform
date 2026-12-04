
import pandas as pd


def clean_orders(df):
    df = df.copy()
    audit = []

    def log_status(step):
        audit.append({
            "step": step,
            "rows": len(df),
            "missing_cells": int(
    df[["distance_km", "prep_time_min", "rider_load", "weather"]]
    .isna().sum().sum()
),
            "missing_by_column": df[
    ["distance_km", "prep_time_min", "rider_load", "weather"]
].isna().sum().to_dict()
        })

        print("\n" + step)
        print("Rows:", len(df))
        print(
    "Missing cells:",
    int(
        df[["distance_km", "prep_time_min", "rider_load", "weather"]]
        .isna().sum().sum()
    )
)

    print("RAW DATA ROWS:", len(df))

    # STEP 1: Remove duplicates
    df = df.drop_duplicates().copy()
    log_status("STEP 1: Duplicate removal")

    # STEP 2: Standardise text
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()

    if "city" in df.columns:
        df["city"] = df["city"].str.title()
        df["city"] = df["city"].replace({
            "Bangalore": "Bengaluru"
        })

    if "weather" in df.columns:
        df["weather"] = df["weather"].replace({
            "NA": pd.NA,
            "N/A": pd.NA
        })

    log_status("STEP 2: String standardisation")

    
    # STEP 3: Correct data types
    if "order_value_inr" in df.columns:
        values = (
            df["order_value_inr"]
            .astype("string")
            .str.replace(",", "", regex=False)
            .str.replace("INR", "", regex=False)
            .str.strip()
        )
        df["order_value_inr"] = pd.to_numeric(
            values, errors="coerce"
        )

    if "items" in df.columns:
        df["items"] = pd.to_numeric(
            df["items"], errors="coerce"
        )

    if "distance_km" in df.columns:
        df["distance_km"] = pd.to_numeric(
            df["distance_km"], errors="coerce"
        )

    # Parse order_ts using explicit date formats
    if "order_ts" in df.columns:
        raw_dates = df["order_ts"].astype("string").str.strip()
        slash_dates = raw_dates.str.contains("/", na=False)

        parsed_dates = pd.Series(
            pd.NaT, index=df.index, dtype="datetime64[ns]"
        )

        parsed_dates.loc[~slash_dates] = pd.to_datetime(
            raw_dates.loc[~slash_dates],
            format="%Y-%m-%d %H:%M",
            errors="coerce"
        )

        parsed_dates.loc[slash_dates] = pd.to_datetime(
            raw_dates.loc[slash_dates],
            format="%d/%m/%Y %H:%M",
            errors="coerce"
        )

        df["order_ts"] = parsed_dates

    log_status("STEP 3: Data type correction")


    

    # STEP 4: Remove impossible values
    if "items" in df.columns:
        df = df[
            df["items"].isna() | (df["items"] >= 1)
        ].copy()

    if "distance_km" in df.columns:
        df = df[
            df["distance_km"].isna()
            | (df["distance_km"] > 0)
        ].copy()

    log_status("STEP 4: Impossible value removal")

    df = df.reset_index(drop=True)

    print("\nDATA CLEANING COMPLETED")
    print("Final rows:", len(df))
    print("Final columns:", len(df.columns))

    return df, audit
