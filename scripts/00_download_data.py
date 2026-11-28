"""Step 0: download the two public Kaggle datasets used to check the models on real text.

1. Twitter US Airline Sentiment (crowdflower/twitter-airline-sentiment)
   About 14.6k real tweets about six US airlines, with sentiment labelled by
   human annotators (Figure Eight / CrowdFlower). License CC BY-NC-SA 4.0. This
   is the gold standard for checking sentiment models on real customer
   language: complaints about prices, delays and service, which are close in
   kind to complaints about ticketing and matchday experience.

2. FIFA World Cup 2022 Tweets (tirendazacademy/fifa-world-cup-2022-tweets)
   About 22.5k real tweets from the tournament's opening day, with a
   "Sentiment" column. The dataset card does not say how those labels were
   made, so they are treated as unverified, and scripts/02 checks whether they
   look machine-generated.

Kaggle needs an API token. Create one at kaggle.com -> Settings -> API ->
"Create New Token" and save it as %USERPROFILE%\\.kaggle\\kaggle.json, or set
KAGGLE_USERNAME / KAGGLE_KEY. If the download fails, put the CSVs in
data/kaggle/ by hand (Download button on each dataset page).
"""
import shutil
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from fansent.config import KAGGLE

DATASETS = {
    "crowdflower/twitter-airline-sentiment": ("Tweets.csv", "airline_tweets.csv"),
    "tirendazacademy/fifa-world-cup-2022-tweets": ("fifa_world_cup_2022_tweets.csv", "fifa_wc2022_tweets.csv"),
}

missing = []
for slug, (src, dst) in DATASETS.items():
    target = KAGGLE / dst
    if target.exists():
        print(f"already have {target.name}")
        continue
    try:
        import kagglehub
        path = pathlib.Path(kagglehub.dataset_download(slug))
        cand = list(path.rglob(src)) or list(path.rglob("*.csv"))
        shutil.copy(cand[0], target)
        print(f"downloaded {slug} -> data/kaggle/{dst}")
    except Exception as e:  # noqa: BLE001
        print(f"could not download {slug}: {type(e).__name__}: {e}")
        missing.append(slug)

if missing:
    print("\nDownload these by hand from kaggle.com/datasets/<slug> and save the CSV into data/kaggle/:")
    for s in missing:
        print("  ", s, "->", DATASETS[s][1])
    sys.exit(1)
