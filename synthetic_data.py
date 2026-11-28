"""Synthetic Ames-like data used ONLY to test the code path end to end.

It has the same 81 columns/dtypes (incl. NaN-means-absent columns) as the real
Ames ``train.csv`` but the values are random.  Models trained on it are
meaningless and must never be shipped; real artifacts come from
``python train_model.py --data train.csv``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Q = ["Po", "Fa", "TA", "Gd", "Ex"]
HOODS = ["NAmes", "CollgCr", "OldTown", "Edwards", "Somerst", "NridgHt", "Sawyer", "NoRidge"]


def make_synthetic_ames(n: int = 600, seed: int = 0) -> pd.DataFrame:
    r = np.random.default_rng(seed)

    def cat(levels, p=None, na=0.0):
        v = r.choice(levels, size=n, p=p).astype(object)
        if na:
            v[r.random(n) < na] = np.nan
        return v

    qual = r.integers(3, 10, n)
    year = r.integers(1900, 2008, n)
    bsmt = r.choice([0, 0, 600, 800, 1000, 1400], n).astype(float)
    f1 = r.integers(600, 2200, n)
    f2 = np.where(r.random(n) < 0.4, r.integers(300, 1000, n), 0)
    has_gar = r.random(n) > 0.06
    has_fp = r.random(n) > 0.5
    has_bsmt = bsmt > 0
    area = f1 + f2

    df = pd.DataFrame({
        "Id": np.arange(1, n + 1),
        "MSSubClass": r.choice([20, 30, 50, 60, 70, 120, 160], n),
        "MSZoning": cat(["RL", "RM", "FV", "RH"], [.7, .2, .07, .03]),
        "LotFrontage": np.where(r.random(n) < 0.17, np.nan, r.integers(30, 120, n)).astype(float),
        "LotArea": r.integers(3000, 20000, n),
        "Street": cat(["Pave"]),
        "Alley": cat(["Grvl", "Pave"], na=0.94),
        "LotShape": cat(["Reg", "IR1", "IR2", "IR3"], [.6, .33, .05, .02]),
        "LandContour": cat(["Lvl", "Bnk", "HLS"], [.9, .06, .04]),
        "Utilities": cat(["AllPub"]),
        "LotConfig": cat(["Inside", "Corner", "CulDSac", "FR2"], [.7, .17, .08, .05]),
        "LandSlope": cat(["Gtl", "Mod"], [.95, .05]),
        "Neighborhood": cat(HOODS),
        "Condition1": cat(["Norm", "Feedr", "Artery"], [.85, .1, .05]),
        "Condition2": cat(["Norm"]),
        "BldgType": cat(["1Fam", "TwnhsE", "Duplex"], [.85, .1, .05]),
        "HouseStyle": cat(["1Story", "2Story", "1.5Fin", "SLvl"], [.5, .3, .15, .05]),
        "OverallQual": qual,
        "OverallCond": r.integers(3, 9, n),
        "YearBuilt": year,
        "YearRemodAdd": np.minimum(year + r.integers(0, 30, n), 2010),
        "RoofStyle": cat(["Gable", "Hip"], [.8, .2]),
        "RoofMatl": cat(["CompShg"]),
        "Exterior1st": cat(["VinylSd", "HdBoard", "MetalSd", "Wd Sdng"]),
        "Exterior2nd": cat(["VinylSd", "HdBoard", "MetalSd", "Wd Sdng"]),
        "MasVnrType": cat(["None", "BrkFace", "Stone"], [.6, .3, .1], na=0.005),
        "MasVnrArea": np.where(r.random(n) < 0.6, 0.0, r.integers(20, 400, n)),
        "ExterQual": cat(Q[1:], [.03, .62, .3, .05]),
        "ExterCond": cat(Q[1:], [.01, .9, .08, .01]),
        "Foundation": cat(["PConc", "CBlock", "BrkTil"], [.45, .45, .1]),
        "BsmtQual": np.where(has_bsmt, cat(["TA", "Gd", "Ex", "Fa"], [.45, .4, .1, .05]), np.nan),
        "BsmtCond": np.where(has_bsmt, cat(["TA", "Gd", "Fa"], [.9, .05, .05]), np.nan),
        "BsmtExposure": np.where(has_bsmt, cat(["No", "Av", "Gd", "Mn"], [.65, .15, .1, .1]), np.nan),
        "BsmtFinType1": np.where(has_bsmt, cat(["GLQ", "Unf", "ALQ", "Rec"]), np.nan),
        "BsmtFinSF1": np.where(has_bsmt, bsmt * 0.6, 0.0),
        "BsmtFinType2": np.where(has_bsmt, cat(["Unf", "Rec"], [.9, .1]), np.nan),
        "BsmtFinSF2": np.zeros(n),
        "BsmtUnfSF": np.where(has_bsmt, bsmt * 0.4, 0.0),
        "TotalBsmtSF": bsmt,
        "Heating": cat(["GasA", "GasW"], [.97, .03]),
        "HeatingQC": cat(Q, [.03, .03, .3, .15, .49]),
        "CentralAir": cat(["Y", "N"], [.93, .07]),
        "Electrical": cat(["SBrkr", "FuseA", "FuseF"], [.91, .07, .02], na=0.002),
        "1stFlrSF": f1,
        "2ndFlrSF": f2,
        "LowQualFinSF": np.zeros(n, dtype=int),
        "GrLivArea": area,
        "BsmtFullBath": r.integers(0, 2, n),
        "BsmtHalfBath": r.choice([0, 0, 0, 1], n),
        "FullBath": r.integers(1, 3, n),
        "HalfBath": r.integers(0, 2, n),
        "BedroomAbvGr": r.integers(2, 5, n),
        "KitchenAbvGr": np.ones(n, dtype=int),
        "KitchenQual": cat(Q[1:], [.03, .5, .4, .07]),
        "TotRmsAbvGrd": r.integers(5, 10, n),
        "Functional": cat(["Typ", "Min1", "Mod"], [.93, .05, .02]),
        "Fireplaces": np.where(has_fp, r.integers(1, 3, n), 0),
        "FireplaceQu": np.where(has_fp, cat(["TA", "Gd", "Fa"], [.5, .45, .05]), np.nan),
        "GarageType": np.where(has_gar, cat(["Attchd", "Detchd", "BuiltIn"], [.6, .3, .1]), np.nan),
        "GarageYrBlt": np.where(has_gar, year.astype(float), np.nan),
        "GarageFinish": np.where(has_gar, cat(["Unf", "RFn", "Fin"]), np.nan),
        "GarageCars": np.where(has_gar, r.integers(1, 4, n), 0),
        "GarageArea": np.where(has_gar, r.integers(200, 800, n), 0),
        "GarageQual": np.where(has_gar, cat(["TA", "Fa", "Gd"], [.9, .07, .03]), np.nan),
        "GarageCond": np.where(has_gar, cat(["TA", "Fa", "Gd"], [.9, .07, .03]), np.nan),
        "PavedDrive": cat(["Y", "P", "N"], [.92, .03, .05]),
        "WoodDeckSF": np.where(r.random(n) < 0.5, 0, r.integers(30, 400, n)),
        "OpenPorchSF": np.where(r.random(n) < 0.5, 0, r.integers(10, 200, n)),
        "EnclosedPorch": np.where(r.random(n) < 0.85, 0, r.integers(10, 200, n)),
        "3SsnPorch": np.zeros(n, dtype=int),
        "ScreenPorch": np.where(r.random(n) < 0.9, 0, r.integers(30, 200, n)),
        "PoolArea": np.zeros(n, dtype=int),
        "PoolQC": cat(["Gd", "Ex", "Fa"], na=0.99),
        "Fence": cat(["MnPrv", "GdPrv", "GdWo"], na=0.8),
        "MiscFeature": cat(["Shed", "Gar2"], na=0.96),
        "MiscVal": np.zeros(n, dtype=int),
        "MoSold": r.integers(1, 13, n),
        "YrSold": r.integers(2006, 2011, n),
        "SaleType": cat(["WD", "New", "COD"], [.86, .08, .06]),
        "SaleCondition": cat(["Normal", "Partial", "Abnorml"], [.82, .09, .09]),
    })
    # random (meaningless) price with right-skew, driven by a few features
    log_price = (
        10.2 + 0.11 * qual + 0.00035 * area + 0.0001 * bsmt
        + 0.002 * (year - 1950) + r.normal(0, 0.12, n)
    )
    df["SalePrice"] = np.round(np.exp(log_price), -2).astype(int)
    return df
