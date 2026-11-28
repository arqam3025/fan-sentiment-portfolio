"""Paths, seeds and the two sport 'domains' used by the simulator.

Everything about the club is fictional. "Northbridge Athletic" is not a real
club, and no real players, staff, or supporters are represented.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SYN = DATA / "synthetic"
KAGGLE = DATA / "kaggle"
PROC = DATA / "processed"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
for _p in (DATA, SYN, KAGGLE, PROC, RESULTS, FIG):
    _p.mkdir(parents=True, exist_ok=True)

SEED = 7

# Hugging Face models (all public, downloaded on first use)
SENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
EMO_MODEL = "j-hartmann/emotion-english-distilroberta-base"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

SENTIMENTS = ["negative", "neutral", "positive"]
EMOTIONS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]
TOPICS = ["match", "pricing", "manager", "transfers", "matchday", "shop", "ownership", "spam"]

FOOTBALL = dict(
    sport="football",
    club="Northbridge Athletic",
    short="Northbridge",
    nick="the Bridge",
    tag="#NBAFC",
    venue="the Ironworks",
    capacity=32000,
    rivals=["Saltholme Rovers", "Wearmouth City"],
    opponents=[
        "Ashby Town", "Brackenford United", "Carrow Vale", "Dunmere City", "Eastholt Albion",
        "Fenwick Rangers", "Greystone FC", "Harlow Bridge", "Ivelford Town", "Kingsmoor United",
        "Larchfield Athletic", "Marlow Heath", "Netherby Wanderers", "Oakhurst City", "Penmore Town",
        "Queensbury Rovers", "Redcastle United", "Stanmoor Albion", "Thornbury FC", "Upwell City",
        "Westcombe United",
    ],
    players=["Okafor", "Lindqvist", "McAllister", "Haddad", "Brennan", "Sato", "Mensah", "Kowalski",
             "Dunne", "Ferreira", "Walsh", "Achebe", "Novak", "Pryce"],
    signings=["Delacroix", "Abernethy", "Yilmaz", "Osei", "Varga", "Rourke"],
    managers=["Hollins", "Marchetti", "Doyle", "Strand"],
    w=dict(game="match", score_unit="goal", ref="the ref", var="VAR", scorer="striker",
           keeper="keeper", pen="pen", table="relegation scrap", clean="clean sheet", shirt="shirt"),
)

# Second domain, used only for the transferability test (scripts/07_transfer.py)
RUGBY = dict(
    sport="rugby league",
    club="Hartmoor Hawks",
    short="Hartmoor",
    nick="the Hawks",
    tag="#HawksRL",
    venue="Moorside Park",
    capacity=12000,
    rivals=["Castleford Ironsides", "Wakebridge Wolves"],
    opponents=["Ashworth Bulls", "Brigton Saints", "Cragdale Rhinos", "Denby Tigers", "Elmsley Giants",
               "Farsley Knights", "Garforth Eagles", "Hollin Raiders", "Ingleby Centurions", "Jarrow Dragons"],
    players=["Tuilagi", "Hardaker", "Peacock", "Fifita", "Burgess", "Lomax", "Taufa", "Ward"],
    signings=["Moa", "Pickersgill", "Sironen"],
    managers=["Radcliffe", "Iro"],
    w=dict(game="game", score_unit="try", ref="the video ref", var="the video ref", scorer="winger",
           keeper="full-back", pen="penalty try", table="bottom four", clean="nilled them", shirt="jersey"),
)
