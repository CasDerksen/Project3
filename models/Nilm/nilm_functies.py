"""Gedeelde functies voor de NILM-notebooks.

- 20_Nilm_transferlearning: trainen
- 22_Nilm_evaluatie: evalueren

Zo gebruiken beide notebooks precies dezelfde data, dezelfde invoervensters en
hetzelfde model. De instellingen staan in 21_Nilm_Variables.py.

Gebruik in een notebook:

    import nilm_functies as nf
    data, df = nf.laad_data()
"""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import torch
import torch.nn as nn

#Projectmap zoeken, werkt vanuit elke submap
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "prepared_data").exists())

for map_ in [ROOT, ROOT / "models", ROOT / "models" / "Nilm"]:
    if str(map_) not in sys.path:
        sys.path.append(str(map_))

#Gedeelde vensters en functies voor alle modellen
import evaluatie as ev

#Variabelen van de NILM-notebooks
nv = importlib.import_module("21_Nilm_Variables")

DATA_DIR = ROOT / "locatie_data"

RESULTS_DIR = ROOT / "models" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = ROOT / "models" / "saved_models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

#Gebruik de GPU als die er is, anders de CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- data

def laad_apparaat(huis, ename):
    """Vermogen (W) van één meter per tijdstip. Lege POW wordt aangevuld met ENE x 12."""
    #Alleen de rijen van de meter zelf, de rijen met kosten hebben geen POW en geen ENE
    deel = huis[(huis["ENAME"] == ename) & (huis["POW"].notna() | huis["ENE"].notna())]

    #Eén waarde per tijdstip
    per_tijd = deel.groupby("timestamp")[["POW", "ENE"]].mean()

    #Lege POW aanvullen met ENE x 12, alleen bij laag vermogen
    reserve = per_tijd["ENE"] * nv.PUNTEN_PER_UUR
    reserve = reserve.where(reserve.between(0, nv.ENE_RESERVE_MAX_W))

    return per_tijd["POW"].fillna(reserve)


def laad_data(extra_meters=()):
    """Totaalverbruik en apparaten op één 5-minutenraster.

    data: de reeks uit ev.laad_reeks (zelfde als SARIMAX in 10c)
    df:   timestamp, pow_w, pow_imputed, set, venster, een kolom per apparaat en `invoer`
    """
    data = ev.laad_reeks(nv.LOCATION, nv.TARGET_TYPE)
    tijd = pd.DatetimeIndex(data["timestamp"])

    huis = pd.read_parquet(DATA_DIR / nv.HUIS_BESTAND, columns=["timestamp", "ENAME", "POW", "ENE"])

    df = data[["timestamp", "pow_w", "pow_imputed", "set", "venster"]].copy()

    for naam, p in nv.APPARATEN.items():
        reeks = laad_apparaat(huis, p["ename"])
        reeks.index = reeks.index.tz_convert(tijd.tz)

        #Op het raster van het totaal zetten en afkappen op wat het apparaat maximaal kan
        df[naam] = reeks.reindex(tijd).clip(lower=0, upper=p["max_on_power"]).to_numpy()

    #Andere meters, niet afgekapt
    for ename in extra_meters:
        reeks = laad_apparaat(huis, ename)
        reeks.index = reeks.index.tz_convert(tijd.tz)
        df[ename] = reeks.reindex(tijd).to_numpy()

    #Invoer voor het model: geen lege punten, gaten gevuld met alleen data van eerder
    df["invoer"] = ev.vul_input(df["pow_imputed"])

    return data, df


# ---------------------------------------------------------------- invoervensters

def maak_vensters(df, apparaat, set_naam, invoer="invoer"):
    """Invoervensters van het totaal (X), het apparaat op het middelste tijdstip (y) en de rij van dat tijdstip."""
    lengte = nv.INVOER_LENGTE
    half = lengte // 2
    p = nv.APPARATEN[apparaat]

    x = df[invoer].to_numpy(dtype=np.float32)
    y = df[apparaat].to_numpy(dtype=float)
    in_set = (df["set"] == set_naam).to_numpy()
    gemeten = df["pow_w"].notna().to_numpy()

    #Eerste en middelste rij van elk invoervenster
    start = np.arange(0, len(df) - lengte + 1)
    midden = start + half

    #Aantal punten per invoervenster dat in de set ligt en dat echt gemeten is
    opgeteld_set = np.concatenate([[0], np.cumsum(in_set)])
    opgeteld_gemeten = np.concatenate([[0], np.cumsum(gemeten)])
    n_set = opgeteld_set[start + lengte] - opgeteld_set[start]
    n_gemeten = opgeteld_gemeten[start + lengte] - opgeteld_gemeten[start]

    goed = gemeten[midden] & ~np.isnan(y[midden]) & (n_gemeten >= nv.MIN_DEKKING * lengte)

    if set_naam == "train":
        #Het hele invoervenster in train: geen enkel punt uit validatie of test, ook niet als invoer
        goed = goed & (n_set == lengte)

        #Train-data alleen tot een bepaalde datum
        if nv.TRAIN_TOT is not None:
            voor = (df["timestamp"] < pd.Timestamp(nv.TRAIN_TOT, tz=df["timestamp"].dt.tz)).to_numpy()
            goed = goed & voor[midden]
    else:
        goed = goed & in_set[midden]

    X = np.lib.stride_tricks.sliding_window_view(x, lengte)[start[goed]]
    midden = midden[goed]

    #Invoervensters met een leeg punt vallen af (alleen mogelijk bij een andere invoer dan "invoer")
    vol = ~np.isnan(X).any(axis=1)
    X, midden = X[vol], midden[vol]

    #Normaliseren zoals in de repo
    X = (X - nv.TOTAAL_MEAN) / nv.TOTAAL_STD
    y_norm = (y[midden] - p["mean"]) / p["std"]

    return X.astype(np.float32), y_norm.astype(np.float32), midden


# ---------------------------------------------------------------- model

class Seq2Point(nn.Module):
    """Seq2point uit cnnModel.py van de repo transferNILM, in PyTorch."""

    def __init__(self, invoer_lengte, n_dense=1):
        super().__init__()

        #Convolutielagen: leren de vorm van een apparaat in het totaalverbruik
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 30, kernel_size=10, padding="same"), nn.ReLU(),
            nn.Conv1d(30, 30, kernel_size=8, padding="same"), nn.ReLU(),
            nn.Conv1d(30, 40, kernel_size=6, padding="same"), nn.ReLU(),
            nn.Conv1d(40, 50, kernel_size=5, padding="same"), nn.ReLU(),
            nn.Conv1d(50, 50, kernel_size=5, padding="same"), nn.ReLU())

        #Dense lagen: maken van die vormen het vermogen van één apparaat
        lagen = [nn.Flatten(), nn.Linear(50 * invoer_lengte, 1024), nn.ReLU()]

        for _ in range(n_dense - 1):
            lagen += [nn.Linear(1024, 1024), nn.ReLU()]

        lagen += [nn.Linear(1024, 1)]
        self.dense = nn.Sequential(*lagen)

    def forward(self, x):
        #x: (batch, invoer_lengte) -> (batch, 1, invoer_lengte)
        return self.dense(self.cnn(x.unsqueeze(1))).squeeze(1)


def aantal_parameters(model, alleen_trainbaar=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not alleen_trainbaar)


def voorspel(model, X, blok=4096):
    """Genormaliseerde voorspelling per invoervenster."""
    model.eval()
    delen = []

    with torch.no_grad():
        for i in range(0, len(X), blok):
            delen.append(model(torch.from_numpy(X[i:i + blok]).to(DEVICE)).cpu().numpy())

    return np.concatenate(delen) if delen else np.empty(0, dtype=np.float32)


def naar_watt(voorspelling, apparaat):
    """Van genormaliseerd terug naar W, afgekapt tussen 0 en het maximum van het apparaat."""
    p = nv.APPARATEN[apparaat]
    return np.clip(voorspelling * p["std"] + p["mean"], 0, p["max_on_power"])


def voorspel_reeks(model, df, apparaat, set_naam, invoer="invoer"):
    """Voorspelling in W voor alle bruikbare tijdstippen van een set, met het rijnummer als index."""
    X, y, midden = maak_vensters(df, apparaat, set_naam, invoer)
    return pd.Series(naar_watt(voorspel(model, X), apparaat), index=midden)


# ---------------------------------------------------------------- opslaan en laden

def model_pad(apparaat, variant=None):
    naam = f"{nv.MODEL_NAAM}_{apparaat}" + (f"_{variant}" if variant else "")
    return MODEL_DIR / f"{naam}.pt"


def sla_model_op(model, apparaat, variant=None):
    """Gewichten plus de instellingen die nodig zijn om het model terug te bouwen."""
    pad = model_pad(apparaat, variant)

    torch.save({
        "state_dict": {naam: waarde.cpu() for naam, waarde in model.state_dict().items()},
        "invoer_lengte": nv.INVOER_LENGTE,
        "n_dense": nv.N_DENSE,
        "totaal_mean": nv.TOTAAL_MEAN,
        "totaal_std": nv.TOTAAL_STD,
        "apparaat": nv.APPARATEN[apparaat]}, pad)

    return pad


def laad_model(apparaat, variant=None):
    """Bouwt het model terug uit het bestand dat notebook 20 heeft opgeslagen."""
    pad = model_pad(apparaat, variant)

    if not pad.exists():
        raise FileNotFoundError(f"{pad.name} bestaat niet, draai eerst 20_Nilm_transferlearning")

    opslag = torch.load(pad, map_location=DEVICE)

    if opslag["invoer_lengte"] != nv.INVOER_LENGTE:
        raise ValueError(f"{pad.name} is getraind met INVOER_LENGTE {opslag['invoer_lengte']}, in 21_Nilm_Variables staat {nv.INVOER_LENGTE}")

    model = Seq2Point(opslag["invoer_lengte"], opslag["n_dense"])
    model.load_state_dict(opslag["state_dict"])
    model.to(DEVICE)
    model.eval()

    return model


# ---------------------------------------------------------------- scoren

def scores(echt, voorspeld, drempel):
    """MAE, SAE en precision, recall en F1 op aan/uit."""
    echt = np.asarray(echt, dtype=float)
    voorspeld = np.asarray(voorspeld, dtype=float)

    if len(echt) == 0:
        return {"punten": 0}

    aan_echt = echt > drempel
    aan_voorspeld = voorspeld > drempel
    goed_aan = (aan_echt & aan_voorspeld).sum()

    precision = goed_aan / aan_voorspeld.sum() if aan_voorspeld.sum() else np.nan
    recall = goed_aan / aan_echt.sum() if aan_echt.sum() else np.nan
    f1 = 2 * precision * recall / (precision + recall) if goed_aan else 0.0

    #Van W per 5 minuten naar kWh
    naar_kwh = nv.STAP_MINUTEN / 60 / 1000

    return {
        "punten": len(echt),
        "MAE (W)": np.abs(voorspeld - echt).mean(),
        "MAE altijd 0 W": np.abs(echt).mean(),
        "SAE": abs(voorspeld.sum() - echt.sum()) / echt.sum() if echt.sum() else np.nan,
        "precision": precision,
        "recall": recall,
        "F1": f1,
        "kWh echt": echt.sum() * naar_kwh,
        "kWh voorspeld": voorspeld.sum() * naar_kwh}
