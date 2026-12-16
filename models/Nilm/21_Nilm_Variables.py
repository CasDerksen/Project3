"""Variabelen voor de NILM-notebooks (20_Nilm_transferlearning en 22_Nilm_evaluatie).

Zelfde opzet als de `params_appliance` uit de repo transferNILM (Arguments.py):
per apparaat de drempel, het maximale vermogen en het gemiddelde en de
standaardafwijking voor het normaliseren.

Gebruik in een notebook (de naam begint met een cijfer, dus via importlib):

    import importlib
    nv = importlib.import_module("21_Nilm_Variables")

De gemiddelden en standaardafwijkingen zijn berekend op de train-data
(vensters uit 06_Dataprep_v3). Notebook 20 rekent ze in stap 5 opnieuw uit en
laat het verschil zien, zodat te controleren is of ze nog kloppen.

De gedeelde functies (data laden, invoervensters, model, scores) staan in
nilm_functies.py.
"""

#Locatie en reeks: dezelfde als SARIMAX in notebook 10c
LOCATION = "huis"
TARGET_TYPE = "consumption"

#Bronbestand met alle meters van het huis (uit 01_DataVoorbereiden)
HUIS_BESTAND = "huis788.parquet"

#Eén meting per 5 minuten
STAP_MINUTEN = 5
PUNTEN_PER_UUR = 60 // STAP_MINUTEN
PUNTEN_PER_DAG = 24 * PUNTEN_PER_UUR

#Lengte van het invoervenster van het totaalverbruik, oneven zodat er een midden is
#49 x 5 minuten = ruim 4 uur. In de repo is dit 599 x 8 seconden = 80 minuten
INVOER_LENGTE = 49

#Deel van het invoervenster dat echt gemeten moet zijn, anders valt het venster af
MIN_DEKKING = 0.9

#Train-data alleen tot deze datum gebruiken, bijvoorbeeld "2026-03-15". None = alle train-data
#Vanaf half maart 2026 reageert het totaalverbruik niet meer op de apparaten (zie 22_Nilm_evaluatie, stap 6.3)
TRAIN_TOT = None

#Normalisatie van het totaalverbruik (train, pow_imputed), in W
#In de repo: aggregate_mean = 522 en aggregate_std = 814
TOTAAL_MEAN = 661.7
TOTAAL_STD = 744.3

#Per apparaat, zoals params_appliance in de repo
#ename               naam van de meter in de brondata
#bekend              True = eigen meter, False = gedeelde groep
#on_power_threshold  vanaf dit vermogen (W) telt het apparaat als "aan"
#max_on_power        hoger kan het apparaat niet (W), metingen en voorspellingen worden hierop afgekapt
#mean, std           normalisatie van het apparaat (train), in W
#samenvoegen_minuten momenten "aan" die minder dan dit uit elkaar liggen horen bij dezelfde beurt
#                    (een vaatwasser verwarmt twee keer, met ongeveer een uur ertussen)
#beurt_min_piek      een beurt telt pas als het apparaat minstens één keer boven dit vermogen (W) komt,
#                    dat is de verwarmfase. Losse pieken van het draaien of centrifugeren zijn geen beurt
APPARATEN = {
    "wasmachine": {
        "ename": "wasmachine-16eda211b788",
        "label": "Wasmachine",
        "bekend": True,
        "on_power_threshold": 200,
        "max_on_power": 2000,
        "mean": 31.6,
        "std": 135.2,
        "samenvoegen_minuten": 30,
        "beurt_min_piek": 800},
    "vaatwasser": {
        "ename": "wcdskeukeneilandenvaatwasser-16eda211b788",
        "label": "Vaatwasser (keukengroep)",
        "bekend": False,
        "on_power_threshold": 500,
        "max_on_power": 2300,
        "mean": 65.2,
        "std": 250.0,
        "samenvoegen_minuten": 90,
        "beurt_min_piek": 800}}

#De andere groepen in het huis. Samen met de apparaten hierboven vormen ze het totaalverbruik
OVERIGE_GROEPEN = ["boiler-16eda211b788", "overig-16eda211b788"]

#Het bekende apparaat (bron) en het apparaat waar de kennis naartoe gaat (doel)
BRON_APPARAAT = "wasmachine"
DOEL_APPARAAT = "vaatwasser"

#POW ontbreekt vaak als een apparaat (bijna) niets verbruikt, ENE (Wh per 5 minuten) is er dan wel
#Tot dit vermogen (W) wordt een lege POW aangevuld met ENE x 12
ENE_RESERVE_MAX_W = 60

#Training, standaardwaarden uit de repo (seq2point_train.py)
BATCH_SIZE = 1000
EPOCHS = 50
MIN_EPOCHS = 5
PATIENCE = 5
LEARNING_RATE = 0.001
N_DENSE = 1
SEED = 42

#Aantal dagen gelabelde train-data voor het doelapparaat bij transfer learning
#None = alle train-data. Met bijvoorbeeld 30 is te zien wat transfer learning oplevert bij weinig data
DOEL_TRAIN_DAGEN = None

#Evaluatie (notebook 22)
#Welk vaatwassermodel in de grafieken staat: "transfer" of "nul" (vanaf nul getraind)
DOEL_VARIANT = "transfer"
#Een beurt telt als gevonden als het model binnen deze marge voor of na de beurt ook "aan" zegt
BEURT_MARGE_MINUTEN = 15

#SARIMAX-model van het totaalverbruik (opgeslagen door notebook 10c)
SARIMAX_MODEL = "10c_sarimax_huis_consumption_v2.pkl"
#Eén forecast per dag om middernacht, zoveel uur vooruit
SARIMAX_HORIZON_UREN = 24
#Een week vooruit: één forecast aan het begin van elk testvenster
SARIMAX_WEEK_UREN = 7 * 24
#Minder bekende uren dan dit in de historie: geen forecast (zelfde als 10c)
SARIMAX_MIN_BEKEND_UREN = 48

#Namen voor het opslaan
NUMMER = "20"
MODEL_NAAM = "20_nilm_seq2point"
