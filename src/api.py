import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI(title="Job Success Predictor")

# load model + feature columns once at startup
with open("data/model.pkl", "rb") as f:
    model = pickle.load(f)

df_ref = pd.read_csv("data/processed.csv")
ALL_COLUMNS = list(df_ref.drop(columns=["got_offer"]).columns)


class Profile(BaseModel):
    work_exp: float
    num_skills: int
    education: str    # bachelor | master | phd | no degree | other
    country: str      # e.g. "Ukraine", "Germany", "United States of America"
    remote_work: str  # remote | hybrid | in_person | flexible | unknown
    org_size: str     # small | medium | large | unknown


def encode(profile: Profile) -> pd.DataFrame:
    row = {col: 0 for col in ALL_COLUMNS}

    row["WorkExp"] = profile.work_exp
    row["num_skills"] = profile.num_skills

    ed_col = f"EdLevel_{profile.education}"
    if ed_col in row:
        row[ed_col] = 1

    country_col = f"Country_{profile.country}"
    if country_col in row:
        row[country_col] = 1
    else:
        row["Country_unknown"] = 1  # unseen country → unknown

    remote_col = f"RemoteWork_{profile.remote_work}"
    if remote_col in row:
        row[remote_col] = 1

    org_col = f"OrgSize_{profile.org_size}"
    if org_col in row:
        row[org_col] = 1

    return pd.DataFrame([row])


@app.post("/predict")
def predict(profile: Profile):
    X = encode(profile)
    prediction = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    confidence = float(max(proba))
    label = "employed" if prediction == 1 else "not employed"
    return {"prediction": label, "confidence": round(confidence, 3)}


@app.get("/")
def root():
    return {"status": "ok", "endpoint": "POST /predict"}
