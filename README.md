# Bank Customer Models

[Open the hosted Streamlit app](https://bank-customer-models.streamlit.app/)

Train two small neural networks using the same bank customer profile. One estimates whether a customer will leave. The other estimates the dataset's salary field. The Streamlit app shows both outputs and compares each model with a simple baseline.

## Run in VS Code

Open this folder in VS Code. Use Python 3.11 and open the integrated terminal.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m streamlit run app.py
```

If VS Code asks for an interpreter, select `.venv/bin/python`. Open the local URL Streamlit prints. Try the default profile and then change an input to see what happens.

## Read the code in this order

1. **`data/Churn_Modelling.csv`** contains the 10,000 rows from the supplied `annclassification` project. Customer IDs, surnames, and the row-number column were removed.
2. **`preprocess.py`** selects the shared inputs, scales numeric columns, and one-hot encodes country and gender.
3. **`train.py`** splits the data 60/20/20, fits preprocessing on the training set, and uses the validation set for early stopping. The final test set is used to compare churn with logistic regression and salary with a constant median prediction.
4. **`models/`** is created by training. It contains the fitted preprocessor, both Keras models, and the test metrics. The demo ships with pretrained artifacts so a host can start the app immediately. Run training again to regenerate them.
5. **`app.py`** loads the saved files, transforms new inputs the same way, and makes predictions. Open the Test results tab for the comparison charts.

Both models use the same nine profile fields. Neither the churn label nor the salary target is passed in as an input, so both estimates can be generated from a single form. The churn score uses a 0.5 demo threshold. The salary figure uses the dataset's units, and the test error shows how much confidence to put in it. This is a learning project based on the supplied dataset.

## Deploy

For Streamlit Community Cloud, use the `main` branch, `app.py` as the entry point, and Python 3.11. Both trained models are included, so startup only loads the saved files.
