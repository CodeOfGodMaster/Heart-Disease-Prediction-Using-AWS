# Heart disease prediction with AWS and Python

How does a classifier respond when just one measurement changes? Our team explored this question with a Random Forest model and 13 clinical features. The original notebook reads data from Amazon S3. The companion Streamlit demo runs locally with the CSV in this repository.

**[Run the demo](#run-the-demo)** · **[Inspect the notebook](Randomforest.ipynb)** · **[Review the evaluation](#model-evaluation)**

> **Educational use only.** Use fictional examples. The output describes a dataset label and cannot diagnose heart disease or estimate a person’s medical risk.

## Two ways to explore the project

![The original notebook loads data from Amazon S3. The local workflow removes a duplicate before training and evaluation.](heart-flow.svg)

| Path | What to explore |
| --- | --- |
| [Original notebook](Randomforest.ipynb) | Follow the S3 download, feature preparation and classifier training. Running it requires access to the configured S3 object. |
| [Local demo](demo.py) | Change the example inputs and compare the model’s scores. This version trains directly from the CSV and needs no cloud credentials or saved model. |

## Run the demo

Use Python 3.12. From a terminal on macOS or Linux, run the following commands.

```bash
git clone https://github.com/CodeOfGodMaster/Heart-Disease-Prediction-Using-AWS.git
cd Heart-Disease-Prediction-Using-AWS
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run demo.py
```

Open the local address printed in the terminal. Press **Control + C** to stop the server.

**Try one change.** Leave all other inputs at their defaults and move maximum heart rate from 150 to 100 bpm. In the tested environment, the class 1 score changed from 80% to 69% while the predicted label stayed at 1. This shows how the model’s score can move without crossing its classification threshold.

## Model evaluation

The [local CSV](heart%20%281%29.csv) contains 303 rows. Removing one exact duplicate leaves 302 examples. The evaluation compares a 100-tree Random Forest with a baseline that always predicts the most common training label.

| Model | Correct predictions | Accuracy |
| --- | ---: | ---: |
| Majority class | 164 / 302 | 54.3% |
| Random Forest | 246 / 302 | 81.5% |

To reproduce the results, run this command in the same environment.

```bash
python demo.py --evaluate
```

The evaluation uses five stratified folds with a fixed seed of 42. Each row receives one prediction from a model trained on the other four folds. Of the 56 errors, 33 were label 0 classified as 1 and 23 were label 1 classified as 0.

**How to interpret the results.** These are internal cross-validation results on a small dataset. The interactive model uses all 302 rows, so its displayed scores serve a different purpose. External validation and a verified clinical definition of the target would be necessary before considering medical use.

<details>
<summary>Original experiment and project materials</summary>

The original notebook compares random seeds on the same test split. That selection can inflate the reported score. The table above uses a separate fixed-seed evaluation. The [original app](app.py) expects a machine-specific model path, so use [demo.py](demo.py) for the local walkthrough.

[Architecture diagram](architecture_diagram.jpg) · [Project report](ADP%20final12000233.pdf) · [Presentation](Project%20final_presentation.pptx)

</details>

## Project team

Akshay Ladha, Akshay Kumar and Ritesh Kumar Verma  
SRM Institute of Science and Technology · Guided by Dr. S. Prabakeran
