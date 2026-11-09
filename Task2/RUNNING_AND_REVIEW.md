# Task2: running the app and PDF requirements review

Verified on 1 November 2026 against repository commit
`18d766b02c696041fb8469319d068fb9a5152af5` and the supplied
`2.Create an Interactive Iris Prediction App.pdf` (especially pages 9-10).

Run commands from the repository's `Task2` folder.

## Delivery 3 Docker checkpoint

Start Docker Desktop, then run these commands from the repository root.

```powershell
cd Task2
docker --version
docker info
docker build -t iris-streamlit .
docker run -p 8501:8501 iris-streamlit
```

Open http://localhost:8501 and click **Predict**. The default measurements
return Setosa. Try changing the four measurements to `6.0, 2.9, 4.5, 1.5`
and click **Predict** again to get Versicolor. Press Ctrl+C in the Docker
terminal to stop the container. If the Compose app is already running,
use `docker compose stop` first to free port 8501.

For the class demonstration, show `Dockerfile`, `.dockerignore`, and the
pinned `requirements.txt`, then build the image, run the container, and
make a prediction in the browser. The final `.` in `docker build` selects
the current directory as the build context. The image packages the app,
dependencies, and saved model. A container runs that image, and
`-p 8501:8501` forwards host port 8501 to the container's Streamlit port.

## Docker Compose

Docker Desktop must be running. In PowerShell, from the repository root:

```powershell
cd Task2
docker compose up -d --build
```

Open http://localhost:8501 and click **Predict**. The Docker Desktop
Containers view lists the project as **suml1-task2**.

```powershell
docker compose ps       # Show status (healthy when ready)
docker compose stop    # Stop the app
docker compose start   # Start the existing container again
```

The web port is published only on this PC (`127.0.0.1:8501`). The image
installs Streamlit 1.66.1 and the repository's dependencies. It loads the
existing model and does not run the training script. Rebuild after editing
the app; the image contains a copy of the source files.

## Native Python (Delivery 2 launch command)

Tested with Python 3.12.10 and Streamlit 1.66.1 in Task2's `.venv`.
Create the environment using the installation commands below if needed.
Stop the Docker app first to free port 8501. In PowerShell, from the
repository root:

```powershell
cd Task2
docker compose stop
$env:Path = "$PWD\.venv\Scripts;$env:Path"
streamlit run app/app.py
```

This puts the installed Streamlit command on PATH for this terminal only
and avoids changing PowerShell's execution policy. Alternatively,
double-click `run-local.cmd` in this folder. Press Ctrl+C in its terminal
to stop the native server. Use one launch option at a time on port 8501.

To create or reinstall the environment, run these commands from `Task2`
with Python 3.12 available as `python`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Delivery 2 requirements review

Result: the existing Task2 application meets the PDF's functional checkpoint.
No application or model changes were needed.

| PDF requirement | Evidence | Result |
| --- | --- | --- |
| Required project structure | `train_model.py`, `model.joblib`, `app/predict.py`, `app/app.py` exist | Pass |
| Reuse Delivery 1's saved model | Task1 and Task2 model files are byte-for-byte identical | Pass |
| Locate and load model | `predict.py` resolves the model relative to its own file and uses `joblib.load` | Pass |
| Separate `predict(features)` | Function exists in `app/predict.py` and returns a species name | Pass |
| Correct feature order and single-sample shape | Sepal length, sepal width, petal length, petal width; `_model.predict([features])` | Pass |
| Explain the app | Page title and instructions describe Iris prediction and centimeters | Pass |
| Four numeric inputs with units | Four `st.number_input` widgets, each labeled in cm | Pass |
| Predict button calls the function | `predict(features)` is inside the button condition | Pass |
| Clearly display species name | `st.success` shows Setosa, Versicolor, or Virginica | Pass |
| Start from Task2 root and demonstrate | Native server health returned HTTP 200; Docker browser Predict click displayed Setosa | Pass |

Native Streamlit AppTest checked four input labels/order, no result before
clicking, button clicks, and changing all four inputs repeatedly. Both
native prediction code and the Docker container returned:

| Measurements (cm, training order) | Predicted species |
| --- | --- |
| 5.1, 3.5, 1.4, 0.2 | Setosa |
| 6.0, 2.9, 4.5, 1.5 | Versicolor |
| 6.5, 3.0, 5.8, 2.2 | Virginica |

`pip check` found no broken dependencies. Docker reported healthy, and a
real browser click on Predict displayed `Predicted species: Setosa`.
These checks establish the app's required behavior, not model accuracy
for every possible measurement.

## Class presentation notes

Show `app/predict.py`, `app/app.py`, `model.joblib`, and a prediction after
clicking Predict. The PDF says there is no file submission for this delivery.

- Feature order matters because the model associates each column position
  with a particular training measurement.
- `[[5.1, 3.5, 1.4, 0.2]]` has an outer collection of samples and an inner
  list of the four features for one sample.
- No retraining is needed: `model.joblib` already contains the fitted model.

Only setup/documentation files were added. The app source and saved models
remain unchanged from the reviewed commit.
