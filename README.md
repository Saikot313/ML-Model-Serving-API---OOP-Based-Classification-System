<<<<<<< HEAD
# ML Model Serving API

An OOP-designed, tested, containerized REST API that serves a scikit-learn
classifier — built to demonstrate software engineering fundamentals (OOP,
REST API design, unit testing, HTML/CSS/JS) on top of an ML model.

## Project Structure

```
ml-model-api/
├── app/
│   ├── model.py       # OOP class: BreastCancerRiskModel (train/predict/evaluate/save/load)
│   ├── database.py    # SQLite logging layer (separation of concerns)
│   └── main.py        # FastAPI REST API
├── static/
│   └── index.html      # Tailwind CSS + vanilla JS frontend
├── tests/
│   ├── test_model.py   # Unit tests for the OOP model class
│   └── test_api.py     # Integration tests for the API endpoints
├── models/              # Saved model artifacts go here (created after training)
├── requirements.txt
├── Dockerfile
└── README.md
```

## Option A — Run Locally (Python)

**1. Create a virtual environment and install dependencies:**
```bash
cd ml-model-api
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**2. Run the tests (proves the code works):**
```bash
pytest tests/ -v
```
You should see 15 tests pass.

**3. Start the API server:**
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**4. Open the app:**
- Frontend: http://localhost:8000
- Interactive API docs (Swagger UI): http://localhost:8000/docs

**5. Use it:**
- Click **"Train Model"** on the webpage (or `POST /train`) — this trains a
  RandomForest classifier on the built-in breast cancer diagnostic dataset.
- Click **"Predict Sample"** to send a request to `/predict` and see the result.
- Scroll down to see the prediction history, pulled from the SQLite log.

## Option B — Run with Docker

```bash
cd ml-model-api
docker build -t ml-model-api .
docker run -p 8000:8000 ml-model-api
```
Then open http://localhost:8000

## API Endpoints

| Method | Endpoint     | Description                              |
|--------|-------------|-------------------------------------------|
| GET    | `/health`    | Liveness check + whether model is trained |
| POST   | `/train`     | Trains the model, returns metrics         |
| GET    | `/metadata`  | Returns feature schema + last metrics     |
| POST   | `/predict`   | Runs a prediction on given features       |
| GET    | `/history`   | Returns recent prediction log             |

## What This Project Demonstrates (for your CV / interview)

- **OOP design**: `BreastCancerRiskModel` encapsulates all model state and
  behavior behind clean public methods; input validation raises a custom
  exception (`InvalidInputError`) instead of failing silently.
- **REST API design**: FastAPI with Pydantic request/response schemas,
  proper HTTP status codes (400/422), and CORS handling.
- **Testable code**: 15 pytest unit + integration tests covering training,
  prediction, validation errors, and save/load round-trips.
- **Persistence**: model artifacts saved/loaded with `joblib`; predictions
  logged to SQLite (separate `database.py` module — separation of concerns).
- **Frontend basics**: HTML + Tailwind CSS + vanilla JavaScript calling the
  API with `fetch()`.
- **Containerization**: Dockerfile for one-command deployment.

## Notes

- The model trains on scikit-learn's built-in **Breast Cancer Wisconsin**
  dataset (569 samples, 30 features) — no external data files needed, so the
  project runs immediately on any machine.
- On first run, click "Train Model" once. The model is saved to `models/`
  and auto-loaded on the next server restart.
=======
# ML-Model-Serving-API---OOP-Based-Classification-System
OOP-based ML model serving API with FastAPI, pytest test suite, SQLite logging, and a real-time HTML/CSS/JS dashboard. Dockerized for deployment.
>>>>>>> afdecf988f40d85587119539059a158b42e43efb
