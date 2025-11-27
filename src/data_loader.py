import pandas as pd

def load_transactions(path):
    trx_raw = pd.read_excel(path, engine="openpyxl")
    trx_split = trx_raw.iloc[:, 0].astype(str).str.split(";", expand=True)
    trx_split.columns = trx_split.iloc[0]
    trx = trx_split[1:].reset_index(drop=True)

    trx["transdate"] = trx["transdate"].str.replace("'", "", regex=False)
    trx["cst_dim_id"] = trx["cst_dim_id"].astype(str)
    trx["amount"] = trx["amount"].astype(float)
    trx["target"] = trx["target"].astype(int)

    return trx


def load_patterns(path):
    pat = pd.read_csv(
        path, encoding="windows-1251",
        sep=";", engine="python", on_bad_lines="skip"
    )

    pat = pat.rename(columns={
        "Дата совершенной транзакции": "transdate",
        "Уникальный идентификатор клиента": "cst_dim_id"
    })

    pat["transdate"] = pat["transdate"].astype(str).str.replace("'", "", regex=False)
    pat["cst_dim_id"] = pat["cst_dim_id"].astype(str)

    return pat


def merge_data(trx, patterns):
    df = trx.merge(patterns, on=["cst_dim_id", "transdate"], how="left")
    return df
